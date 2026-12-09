"""Unified host credential storage (session memory, encrypted disk, and environment)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import threading
from typing import Literal

from cryptography.fernet import Fernet, InvalidToken

from agent.core.io_atomic import atomic_write_bytes, fsync_dir_fd, open_private_dir, read_private_bytes
from agent.core.path_rules import valid_env_name
from agent.redaction import SecretRef

SecretScope = Literal["host", "sandbox"]
SecretStorage = Literal["session", "persistent", "environment"]
ManagedStorage = Literal["session", "persistent"]

SECRET_SCOPES: tuple[SecretScope, ...] = ("host", "sandbox")
MANAGED_STORAGES: tuple[ManagedStorage, ...] = ("session", "persistent")
RESERVED_SECRET_NAMES: frozenset[str] = frozenset({
    "PATH", "HOME", "PWD", "TMPDIR", "USER", "LOGNAME", "SHELL", "TERM",
    "LANG", "LC_ALL", "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT",
    "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "NODE_OPTIONS",
    "BASH_ENV", "ENV", "IFS", "DEEP_AGENT_CONFIG", "DEEP_AGENT_EXECUTION_OWNER",
})
_FERNET_CACHE_LOCK = threading.Lock()
_FERNET_CACHE: dict[Path, tuple[tuple[int, int, int], Fernet]] = {}


class SecretExistsError(ValueError):
    def __init__(self, names: Sequence[str]) -> None:
        super().__init__(f"Credential already exists and requires overwrite confirmation: {', '.join(names)}")
        self.names = tuple(names)


class SecretAccessError(PermissionError):
    """Raised when a managed secret's scope or authorized consumers reject a caller."""


class SecretRollbackError(OSError):
    """Raised when rolling back a failed multi-credential persistent write fails.

    Single-file writes use temp + fsync + os.replace + dir fsync; multi-entry
    batches are NOT cross-file crash-atomic transactions and rely on best-effort
    rollback under the store file lock. When rollback itself fails, this error
    surfaces both the original failure and the unrestored credential names so
    partial disk state is never silently hidden.
    """

    def __init__(
        self,
        cause: BaseException,
        rollback_errors: Mapping[str, str],
    ) -> None:
        self.cause = cause
        self.rollback_errors = dict(rollback_errors)
        self.unrestored_names = tuple(sorted(rollback_errors))
        details = "; ".join(f"{k}: {v}" for k, v in sorted(rollback_errors.items()))
        super().__init__(
            f"Secret batch failed ({cause}) and rollback failed for {', '.join(self.unrestored_names)} ({details}); "
            "encrypted disk state may be partially updated"
        )


def valid_secret_name(name: object) -> bool:
    return isinstance(name, str) and valid_env_name(name) and name not in RESERVED_SECRET_NAMES and not name.startswith("LC_")


def validate_secret_name(name: object) -> str:
    text = str(name or "").strip()
    if not text or not valid_env_name(text):
        raise ValueError(f"Invalid credential reference name {name!r}: must match [A-Za-z_][A-Za-z0-9_]*")
    if text in RESERVED_SECRET_NAMES or text.startswith("LC_"):
        raise ValueError(f"Credential reference name {text!r} is reserved and cannot be used")
    return text


def validate_secret_scope(scope: object) -> SecretScope:
    text = str(scope or "").strip().lower()
    if text in ("host", "sandbox"):
        return text  # type: ignore[return-value]
    raise ValueError(f"Invalid secret_scope {scope!r}: must be 'host' or 'sandbox'")


def load_or_create_fernet(directory: Path) -> Fernet:
    target_dir = directory.expanduser()
    key_path = target_dir / "key"
    try:
        st = os.lstat(key_path)
        if not os.path.islink(key_path):
            stat_key = (st.st_ino, st.st_mtime_ns, st.st_size)
            with _FERNET_CACHE_LOCK:
                if (cached := _FERNET_CACHE.get(target_dir)) is not None and cached[0] == stat_key:
                    return cached[1]
    except OSError:
        pass
    dir_fd = open_private_dir(target_dir, mode=0o700, create=True)
    try:
        fd = os.open("key", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0), 0o600, dir_fd=dir_fd)
        with os.fdopen(fd, "r+b") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            os.fchmod(stream.fileno(), 0o600)
            if not (key := stream.read().strip()):
                key = Fernet.generate_key()
                stream.seek(0)
                stream.truncate()
                stream.write(key)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                cipher = Fernet(key)
            except ValueError as exc:
                raise OSError(f"Corrupted secret key file in {target_dir}") from exc
            st = os.fstat(stream.fileno())
            with _FERNET_CACHE_LOCK:
                _FERNET_CACHE[target_dir] = ((st.st_ino, st.st_mtime_ns, st.st_size), cipher)
            return cipher
    finally:
        os.close(dir_fd)


@dataclass(frozen=True)
class SecretSubmission:
    value: str = field(repr=False)
    storage: ManagedStorage = "session"
    overwrite: bool = False
    consumers: tuple[str, ...] = ()


@dataclass(frozen=True)
class SecretMetadata:
    name: str
    scope: SecretScope
    storage: ManagedStorage
    session_id: str | None = None
    consumers: tuple[str, ...] = ()
    updated_at: str = ""


@dataclass(frozen=True)
class ResolvedSecret:
    name: str
    value: str = field(repr=False)
    scope: SecretScope = "host"
    storage: SecretStorage = "session"
    consumers: tuple[str, ...] = ()


@dataclass
class _SecretRecord:
    name: str
    value: str = field(repr=False)
    scope: SecretScope = "host"
    storage: ManagedStorage = "session"
    session_id: str | None = None
    consumers: tuple[str, ...] = ()
    updated_at: str = ""

    def metadata(self) -> SecretMetadata:
        return SecretMetadata(self.name, self.scope, self.storage, self.session_id, self.consumers, self.updated_at)


def _consumer_matches(authorized: Iterable[str], requested: str | None, scope: SecretScope) -> bool:
    if requested is None:
        return True
    allowed = set(authorized)
    return (requested == "sandbox" and ("sandbox" in allowed or "*" in allowed)) if scope == "sandbox" else (requested in allowed or "host:*" in allowed)


class SecretStore:
    def __init__(self, config_dir: Path | None = None, *, environ: Mapping[str, str] | None = None) -> None:
        self.directory = (config_dir or (Path.home() / ".deep-agent")).expanduser() / "secrets"
        self.entries_dir = self.directory / "entries"
        self._environ = os.environ if environ is None else environ
        self._lock = threading.RLock()
        self._session_entries: dict[str, dict[str, _SecretRecord]] = {}
        self._persistent_cache: dict[str, tuple[tuple[int, int, int], _SecretRecord]] = {}
        self._persistent_loaded, self._entries_dir_mtime_ns = False, -1
        self._retired_refs: dict[tuple[str, str], SecretRef] = {}
        self._redaction_holds = 0

    def _file_lock(self):
        dir_fd = open_private_dir(self.directory, mode=0o700, create=True)
        try:
            os.close(open_private_dir(self.entries_dir, mode=0o700, create=True))
            fd = os.open(".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0), 0o600, dir_fd=dir_fd)
        finally:
            os.close(dir_fd)
        stream = os.fdopen(fd, "r+b")
        try:
            fcntl.flock(stream, fcntl.LOCK_EX)
            os.fchmod(stream.fileno(), 0o600)
            return stream
        except BaseException:
            stream.close()
            raise

    def _entry_path(self, name: str) -> Path:
        return self.entries_dir / f"{validate_secret_name(name)}.enc"

    def _record_entries_mtime_locked(self) -> None:
        try:
            self._entries_dir_mtime_ns = os.lstat(self.entries_dir).st_mtime_ns
        except OSError:
            pass

    def _read_persistent_locked(self, name: str, fernet: Fernet | None = None) -> _SecretRecord | None:
        path = self._entry_path(name)
        if not path.exists():
            return None
        if path.is_symlink():
            raise OSError(f"Refusing symlinked secret entry: {path}")
        cipher = fernet or load_or_create_fernet(self.directory)
        token = read_private_bytes(path)
        try:
            raw = json.loads(cipher.decrypt(token).decode("utf-8"))
        except (InvalidToken, UnicodeError, ValueError):
            raise OSError(f"Corrupted encrypted credential {name}") from None
        if not isinstance(raw, dict) or raw.get("name") != name:
            raise OSError(f"Invalid credential record for {name}")
        scope, value = validate_secret_scope(raw.get("scope")), raw.get("value")
        if not isinstance(value, str) or value == "":
            raise OSError(f"Invalid credential value for {name}")
        craw = raw.get("consumers")
        consumers = tuple(dict.fromkeys(str(i) for i in craw if i)) if isinstance(craw, list) else ()
        return _SecretRecord(name, value, scope, "persistent", None, consumers, str(raw.get("updated_at") or ""))

    def _encrypt_record(self, rec: _SecretRecord, fernet: Fernet) -> bytes:
        payload = json.dumps(
            {"name": rec.name, "scope": rec.scope, "value": rec.value, "consumers": list(rec.consumers), "updated_at": rec.updated_at},
            ensure_ascii=False,
        ).encode("utf-8")
        return fernet.encrypt(payload)

    def _write_persistent_locked(self, rec: _SecretRecord, fernet: Fernet | None = None) -> None:
        cipher = fernet or load_or_create_fernet(self.directory)
        encrypted = self._encrypt_record(rec, cipher)
        target = self._entry_path(rec.name)
        atomic_write_bytes(target, encrypted, mode=0o600, dir_mode=0o700)
        st = os.lstat(target)
        self._persistent_cache[rec.name] = ((st.st_ino, st.st_mtime_ns, st.st_size), rec)
        self._persistent_loaded = True
        self._record_entries_mtime_locked()

    def _retire_locked(self, name: str, value: str) -> None:
        if value:
            self._retired_refs[(name, value)] = SecretRef(name=name, value=value, raw=False)

    def _refresh_persistent_cache_locked(self, *, strict: bool = False) -> dict[str, _SecretRecord]:
        if not self.entries_dir.is_dir():
            self._persistent_cache.clear()
            self._persistent_loaded = True
            return {}
        failed: set[str] = set()
        try:
            with self._file_lock():
                fernet, seen = None, set()
                for path in sorted(self.entries_dir.glob("*.enc")):
                    if not valid_secret_name(name := path.stem):
                        continue
                    seen.add(name)
                    try:
                        st = os.lstat(path)
                    except OSError:
                        failed.add(name)
                        continue
                    if path.is_symlink():
                        failed.add(name)
                        continue
                    skey = (st.st_ino, st.st_mtime_ns, st.st_size)
                    cached = self._persistent_cache.get(name)
                    if cached is not None and cached[0] == skey:
                        continue
                    try:
                        fernet = fernet or load_or_create_fernet(self.directory)
                        if (rec := self._read_persistent_locked(name, fernet)) is not None:
                            if cached is not None and cached[1].value != rec.value:
                                self._retire_locked(cached[1].name, cached[1].value)
                            self._persistent_cache[name] = (skey, rec)
                    except (OSError, ValueError):
                        failed.add(name)
                for stale in [k for k in self._persistent_cache if k not in seen]:
                    old = self._persistent_cache.pop(stale)[1]
                    self._retire_locked(old.name, old.value)
                self._persistent_loaded = True
                self._record_entries_mtime_locked()
        except (OSError, ValueError):
            if strict:
                return {}
        return {n: e[1] for n, e in self._persistent_cache.items() if not (strict and n in failed)}

    def acquire_redaction_hold(self) -> None:
        with self._lock:
            self._redaction_holds += 1

    def release_redaction_hold(self) -> int:
        with self._lock:
            if self._redaction_holds > 0:
                self._redaction_holds -= 1
            if self._redaction_holds == 0 and self._retired_refs:
                n = len(self._retired_refs)
                self._retired_refs.clear()
                return n
            return 0

    def prune_retired(self, *, force: bool = False) -> int:
        with self._lock:
            if not force and self._redaction_holds > 0:
                return 0
            n = len(self._retired_refs)
            self._retired_refs.clear()
            return n

    @property
    def retired_count(self) -> int:
        with self._lock:
            return len(self._retired_refs)

    def has_session_secret(self, name: str) -> bool:
        try:
            v = validate_secret_name(name)
        except ValueError:
            return False
        with self._lock:
            return any(v in b for b in self._session_entries.values())

    def get_metadata(self, name: str, *, session_id: str | None = None, storage: ManagedStorage | None = None) -> SecretMetadata | None:
        v = validate_secret_name(name)
        with self._lock:
            if storage in (None, "session") and session_id:
                if (rec := self._session_entries.get(session_id, {}).get(v)) is not None:
                    return rec.metadata()
                if storage == "session":
                    return None
            if storage in (None, "persistent") and self.entries_dir.is_dir():
                with self._file_lock():
                    if (rec := self._read_persistent_locked(v)) is not None:
                        return rec.metadata()
        return None

    def find_conflicts(self, items: Sequence[tuple[str, ManagedStorage]], *, session_id: str | None = None) -> list[SecretMetadata]:
        out: list[SecretMetadata] = []
        with self._lock:
            for name, storage in items:
                v = validate_secret_name(name)
                other: ManagedStorage = "persistent" if storage == "session" else "session"
                if (ex := self.get_metadata(v, session_id=session_id, storage=storage) or self.get_metadata(v, session_id=session_id, storage=other)) is not None:
                    out.append(ex)
        return out

    def set_secret(
        self, name: str, value: str, *, scope: SecretScope, storage: ManagedStorage = "session",
        session_id: str | None = None, consumers: Iterable[str] = (), overwrite: bool = False,
        preserve_consumers: bool = False,
    ) -> SecretMetadata:
        return self.set_secrets_atomic(
            [(name, value, scope, storage, tuple(consumers))],
            session_id=session_id,
            overwrite=overwrite,
            preserve_consumers=preserve_consumers,
        )[0]

    def rotate_secret(
        self,
        name: str,
        value: str,
        *,
        storage: ManagedStorage | None = None,
        session_id: str | None = None,
    ) -> SecretMetadata:
        """Rotate the value of an existing credential while preserving its scope, storage, and consumers."""
        v = validate_secret_name(name)
        if not isinstance(value, str) or value == "":
            raise ValueError(f"Credential {v} must not be empty")
        if storage is not None and storage not in MANAGED_STORAGES:
            raise ValueError(f"Unsupported credential storage {storage!r}")
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            if storage in (None, "session") and session_id:
                bucket = self._session_entries.get(session_id, {})
                if (old := bucket.get(v)) is not None:
                    rec = _SecretRecord(v, value, old.scope, "session", session_id, old.consumers, now)
                    bucket[v] = rec
                    if old.value != value:
                        self._retire_locked(v, old.value)
                    return rec.metadata()
                if storage == "session":
                    raise KeyError(f"Session credential {v!r} does not exist to rotate")
            if storage in (None, "persistent") and self.entries_dir.is_dir():
                with self._file_lock():
                    fernet = load_or_create_fernet(self.directory)
                    old = self._read_persistent_locked(v, fernet)
                    if old is not None:
                        rec = _SecretRecord(v, value, old.scope, "persistent", None, old.consumers, now)
                        self._write_persistent_locked(rec, fernet)
                        if old.value != value:
                            self._retire_locked(v, old.value)
                        return rec.metadata()
        raise KeyError(f"Credential {v!r} does not exist to rotate")

    def set_secrets_atomic(
        self, entries: Sequence[tuple[str, str, SecretScope, ManagedStorage, Sequence[str]]],
        *, session_id: str | None = None, overwrite: bool = False, preserve_consumers: bool = False,
    ) -> list[SecretMetadata]:
        if not entries:
            return []
        normalized: list[tuple[str, str, SecretScope, ManagedStorage, tuple[str, ...]]] = []
        seen: set[str] = set()
        for raw_name, raw_val, raw_scope, raw_storage, raw_cons in entries:
            name = validate_secret_name(raw_name)
            if name in seen:
                raise ValueError(f"Duplicate credential name in batch: {name}")
            seen.add(name)
            scope = validate_secret_scope(raw_scope)
            if raw_storage not in MANAGED_STORAGES:
                raise ValueError(f"Unsupported credential storage {raw_storage!r}")
            if raw_storage == "session" and not session_id:
                raise ValueError("Session-scoped credentials require an active session_id")
            if not isinstance(raw_val, str) or raw_val == "":
                raise ValueError(f"Credential {name} must not be empty")
            merged = tuple(dict.fromkeys([*(("sandbox",) if scope == "sandbox" else ()), *(str(c) for c in raw_cons if c)]))
            normalized.append((name, raw_val, scope, raw_storage, merged))
        now = datetime.now(timezone.utc).isoformat()
        has_pers = any(s == "persistent" for _, _, _, s, _ in normalized)
        with self._lock:
            lock_ctx = self._file_lock() if (has_pers or self.entries_dir.is_dir()) else None
            try:
                fernet = load_or_create_fernet(self.directory) if has_pers else None
                if not overwrite:
                    conflicts = [
                        n for n, _, _, _, _ in normalized
                        if (session_id and n in self._session_entries.get(session_id, {}))
                        or (self.entries_dir.is_dir() and self._read_persistent_locked(n, fernet) is not None)
                    ]
                    if conflicts:
                        raise SecretExistsError(conflicts)
                prev_pers: dict[str, bytes | None] = {}
                planned_pers: list[tuple[_SecretRecord, bytes, _SecretRecord | None]] = []
                planned_sess: list[tuple[_SecretRecord, _SecretRecord | None]] = []
                order: list[str] = []

                # Phase 1: Read prior state and prepare/encrypt every record BEFORE mutating disk or memory.
                for name, val, scope, storage, cons in normalized:
                    order.append(name)
                    if storage == "session":
                        assert session_id is not None
                        old = self._session_entries.get(session_id, {}).get(name)
                        merged = (
                            tuple(dict.fromkeys([*old.consumers, *cons]))
                            if (preserve_consumers and old is not None and old.scope == scope)
                            else cons
                        )
                        rec = _SecretRecord(name, val, scope, "session", session_id, merged, now)
                        planned_sess.append((rec, old))
                    else:
                        assert fernet is not None
                        p = self._entry_path(name)
                        if p.is_symlink():
                            raise OSError(f"Refusing symlinked secret entry: {p}")
                        prev_pers[name] = read_private_bytes(p) if p.exists() else None
                        try:
                            old = self._read_persistent_locked(name, fernet)
                        except (OSError, ValueError):
                            if not overwrite:
                                raise
                            old = None
                        merged = (
                            tuple(dict.fromkeys([*old.consumers, *cons]))
                            if (preserve_consumers and old is not None and old.scope == scope)
                            else cons
                        )
                        rec = _SecretRecord(name, val, scope, "persistent", None, merged, now)
                        encrypted = self._encrypt_record(rec, fernet)
                        planned_pers.append((rec, encrypted, old))

                # Phase 2: Write all persistent entries first (each single file atomically replaced);
                # only commit in-memory session entries after all persistent disk writes succeed.
                w_pers: list[str] = []
                meta_by_name: dict[str, SecretMetadata] = {}
                pending_retires: list[tuple[str, str]] = []
                try:
                    for rec, _encrypted, old in planned_pers:
                        self._write_persistent_locked(rec, fernet)
                        w_pers.append(rec.name)
                        if old is not None and old.value != rec.value:
                            pending_retires.append((rec.name, old.value))
                        meta_by_name[rec.name] = rec.metadata()
                    if planned_sess:
                        assert session_id is not None
                        bucket = self._session_entries.setdefault(session_id, {})
                        for rec, old in planned_sess:
                            bucket[rec.name] = rec
                            if old is not None and old.value != rec.value:
                                pending_retires.append((rec.name, old.value))
                            meta_by_name[rec.name] = rec.metadata()
                except BaseException as exc:
                    rollback_errors: dict[str, str] = {}
                    for name in reversed(w_pers):
                        p, pb = self._entry_path(name), prev_pers.get(name)
                        self._persistent_cache.pop(name, None)
                        try:
                            if pb is None:
                                p.unlink(missing_ok=True)
                                dir_fd = open_private_dir(self.entries_dir, mode=0o700, create=False)
                                try:
                                    fsync_dir_fd(dir_fd)
                                finally:
                                    os.close(dir_fd)
                            else:
                                atomic_write_bytes(p, pb, mode=0o600, dir_mode=0o700)
                        except OSError as rb_exc:
                            rollback_errors[name] = str(rb_exc)
                    if w_pers:
                        self._persistent_loaded = False
                        self._record_entries_mtime_locked()
                    if rollback_errors:
                        raise SecretRollbackError(exc, rollback_errors) from exc
                    raise

                for r_name, r_val in pending_retires:
                    self._retire_locked(r_name, r_val)
                return [meta_by_name[n] for n in order]
            finally:
                if lock_ctx is not None:
                    lock_ctx.close()

    def _mutate_record_consumers(self, name: str, *, session_id: str | None, updater: Callable[[_SecretRecord], bool]) -> bool:
        v, changed = validate_secret_name(name), False
        with self._lock:
            if session_id and (rec := self._session_entries.get(session_id, {}).get(v)) is not None and updater(rec):
                changed = True
            if self.entries_dir.is_dir():
                with self._file_lock():
                    fernet = load_or_create_fernet(self.directory)
                    if (rec := self._read_persistent_locked(v, fernet)) is not None and updater(rec):
                        self._write_persistent_locked(rec, fernet)
                        changed = True
        return changed

    def authorize_consumer(self, name: str, consumer: str, *, expected_scope: SecretScope = "host", session_id: str | None = None) -> bool:
        if not consumer or (consumer in ("*", "host:*") and expected_scope == "sandbox"):
            return False

        def _grant(rec: _SecretRecord) -> bool:
            if rec.scope != expected_scope:
                raise SecretAccessError(f"Credential {rec.name} has scope '{rec.scope}', cannot authorize for '{expected_scope}'")
            if consumer not in rec.consumers:
                rec.consumers = (*rec.consumers, consumer)
            return True

        return self._mutate_record_consumers(name, session_id=session_id, updater=_grant)

    def revoke_consumer(self, name: str, consumer: str, *, session_id: str | None = None) -> bool:
        if not consumer:
            return False

        def _revoke(rec: _SecretRecord) -> bool:
            if consumer not in rec.consumers:
                return False
            rec.consumers = tuple(c for c in rec.consumers if c != consumer)
            return True

        return self._mutate_record_consumers(name, session_id=session_id, updater=_revoke)

    def _resolve_record_locked(self, rec: _SecretRecord, *, target_scope: SecretScope, consumer: str | None, allow_session: bool) -> ResolvedSecret:
        if rec.storage == "session" and not allow_session:
            raise SecretAccessError(f"Session credential {rec.name} cannot be used by a persistent global consumer")
        if rec.scope != target_scope:
            raise SecretAccessError(f"Credential {rec.name} has scope '{rec.scope}' and cannot be used in '{target_scope}'")
        if not _consumer_matches(rec.consumers, consumer, target_scope):
            raise SecretAccessError(f"Credential {rec.name} is not authorized for consumer {consumer!r}")
        return ResolvedSecret(rec.name, rec.value, rec.scope, rec.storage, rec.consumers)

    def resolve_secret(
        self, name: str, *, scope: SecretScope, session_id: str | None = None,
        consumer: str | None = None, allow_session: bool = True, allow_env: bool = False,
    ) -> ResolvedSecret | None:
        v, target_scope = validate_secret_name(name), validate_secret_scope(scope)
        with self._lock:
            if session_id and (rec := self._session_entries.get(session_id, {}).get(v)) is not None:
                return self._resolve_record_locked(rec, target_scope=target_scope, consumer=consumer, allow_session=allow_session)
            if self.entries_dir.is_dir():
                with self._file_lock():
                    pers = self._read_persistent_locked(v)
                if pers is not None:
                    return self._resolve_record_locked(pers, target_scope=target_scope, consumer=consumer, allow_session=True)
            if allow_env and (env_val := self._environ.get(v)):
                return ResolvedSecret(v, env_val, target_scope, "environment")
        return None

    def resolve_sandbox_secrets(
        self, names: Sequence[str], *, session_id: str | None = None,
    ) -> dict[str, str]:
        """Resolve only the explicitly requested sandbox-scoped credentials (least-privilege, fail-closed)."""
        if not names:
            return {}
        requested: list[str] = []
        seen: set[str] = set()
        for raw in names:
            if not isinstance(raw, str):
                raise SecretAccessError(f"Invalid credential reference name: {raw!r}")
            try:
                name = validate_secret_name(raw)
            except ValueError as exc:
                raise SecretAccessError(str(exc)) from exc
            if name not in seen:
                seen.add(name)
                requested.append(name)
        resolved: dict[str, str] = {}
        with self._lock:
            sess_bucket = self._session_entries.get(session_id, {}) if session_id else {}
            need_disk = [n for n in requested if n not in sess_bucket]
            disk_records: dict[str, _SecretRecord | None] = {}
            if need_disk and self.entries_dir.is_dir():
                with self._file_lock():
                    fernet = load_or_create_fernet(self.directory)
                    for name in need_disk:
                        try:
                            disk_records[name] = self._read_persistent_locked(name, fernet)
                        except (OSError, ValueError) as exc:
                            raise SecretAccessError(
                                f"Sandbox credential {name!r} could not be verified from encrypted store: {exc}"
                            ) from exc
            for name in requested:
                rec = sess_bucket.get(name) if name in sess_bucket else disk_records.get(name)
                if rec is None:
                    raise SecretAccessError(
                        f"Sandbox credential {name!r} is not available in this session or encrypted store"
                    )
                sec = self._resolve_record_locked(rec, target_scope="sandbox", consumer="sandbox", allow_session=True)
                resolved[name] = sec.value
        return resolved

    def sandbox_env_for_session(self, session_id: str | None) -> dict[str, str]:
        merged: dict[str, str] = {}
        with self._lock:
            sess = self._session_entries.get(session_id, {}) if session_id else {}
            pers = self._refresh_persistent_cache_locked(strict=True)
            for name, rec in [*sorted(sess.items()), *((n, r) for n, r in sorted(pers.items()) if n not in sess)]:
                try:
                    merged[name] = self._resolve_record_locked(rec, target_scope="sandbox", consumer="sandbox", allow_session=True).value
                except SecretAccessError:
                    continue
        return merged

    def delete_secret(self, name: str, *, storage: ManagedStorage | None = None, session_id: str | None = None) -> bool:
        v, removed = validate_secret_name(name), False
        with self._lock:
            if storage in (None, "session") and session_id and (bucket := self._session_entries.get(session_id)) is not None:
                if (old := bucket.pop(v, None)) is not None:
                    self._retire_locked(v, old.value)
                    removed = True
                if not bucket:
                    self._session_entries.pop(session_id, None)
            if storage in (None, "persistent") and self.entries_dir.is_dir():
                with self._file_lock():
                    path, cached = self._entry_path(v), self._persistent_cache.pop(v, None)
                    if path.exists():
                        retired_val = ""
                        try:
                            if (old := self._read_persistent_locked(v)) is not None:
                                retired_val = old.value
                        except OSError:
                            retired_val = cached[1].value if cached is not None else ""
                        if retired_val:
                            self._retire_locked(v, retired_val)
                        path.unlink(missing_ok=True)
                        dir_fd = open_private_dir(self.entries_dir, mode=0o700, create=False)
                        try:
                            fsync_dir_fd(dir_fd)
                        finally:
                            os.close(dir_fd)
                        self._record_entries_mtime_locked()
                        removed = True
                    elif cached is not None:
                        self._retire_locked(v, cached[1].value)
        return removed

    def list_secrets(self, *, session_id: str | None = None) -> list[SecretMetadata]:
        with self._lock:
            items = [self._session_entries[session_id][n].metadata() for n in sorted(self._session_entries.get(session_id, {}))] if session_id else []
            pers = self._refresh_persistent_cache_locked()
            return [*items, *(pers[n].metadata() for n in sorted(pers))]

    def clear_session(self, session_id: str) -> int:
        if not session_id:
            return 0
        with self._lock:
            if not (bucket := self._session_entries.pop(session_id, None)):
                return 0
            for rec in bucket.values():
                self._retire_locked(rec.name, rec.value)
            return len(bucket)

    def clear_all_sessions(self) -> None:
        with self._lock:
            for bucket in self._session_entries.values():
                for rec in bucket.values():
                    self._retire_locked(rec.name, rec.value)
            self._session_entries.clear()

    def redaction_refs(self, *, session_id: str | None = None, min_length: int = 1) -> tuple[SecretRef, ...]:
        refs: list[SecretRef] = []
        floor = max(1, min_length)
        with self._lock:
            if self.entries_dir.is_dir():
                need = not self._persistent_loaded
                if not need:
                    try:
                        need = os.lstat(self.entries_dir).st_mtime_ns != self._entries_dir_mtime_ns
                    except OSError:
                        pass
                if need:
                    self._refresh_persistent_cache_locked()
            buckets = ([self._session_entries.get(session_id, {})] if session_id else []) + [b for sid, b in self._session_entries.items() if sid != session_id]
            for b in buckets:
                refs.extend(SecretRef(r.name, r.value, raw=False) for r in b.values() if len(r.value) >= floor)
            refs.extend(SecretRef(r.name, r.value, raw=False) for _, r in self._persistent_cache.values() if len(r.value) >= floor)
            refs.extend(r for r in self._retired_refs.values() if len(r.value) >= floor)
        return tuple(refs)
