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

from agent.core.io_atomic import atomic_write_bytes, open_private_dir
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


class SecretExistsError(ValueError):
    """Raised when writing an existing secret without explicit overwrite confirmation."""

    def __init__(self, names: Sequence[str]) -> None:
        super().__init__(f"Credential already exists and requires overwrite confirmation: {', '.join(names)}")
        self.names = tuple(names)


class SecretAccessError(PermissionError):
    """Raised when a managed secret's scope or authorized consumers reject a caller."""


def valid_secret_name(name: object) -> bool:
    return (
        isinstance(name, str)
        and valid_env_name(name)
        and name not in RESERVED_SECRET_NAMES
        and not name.startswith("LC_")
    )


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


_FERNET_CACHE_LOCK = threading.Lock()
_FERNET_CACHE: dict[Path, tuple[tuple[int, int, int], Fernet]] = {}


def load_or_create_fernet(directory: Path) -> Fernet:
    """Create ``directory`` (0700) and safely load or atomically initialize ``directory/key`` (0600)."""
    target_dir = directory.expanduser()
    key_path = target_dir / "key"
    try:
        st = os.lstat(key_path)
        if not os.path.islink(key_path):
            stat_key = (st.st_ino, st.st_mtime_ns, st.st_size)
            with _FERNET_CACHE_LOCK:
                cached = _FERNET_CACHE.get(target_dir)
                if cached is not None and cached[0] == stat_key:
                    return cached[1]
    except OSError:
        pass

    dir_fd = open_private_dir(target_dir, mode=0o700, create=True)
    try:
        fd = os.open("key", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0), 0o600, dir_fd=dir_fd)
        with os.fdopen(fd, "r+b") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            os.fchmod(stream.fileno(), 0o600)
            key = stream.read().strip()
            if not key:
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
    """Isolated credential input submitted from a trusted host controller."""

    value: str = field(repr=False)
    storage: ManagedStorage = "session"
    overwrite: bool = False
    consumers: tuple[str, ...] = ()


@dataclass(frozen=True)
class SecretMetadata:
    """Public, value-free metadata for UI display and inspection."""

    name: str
    scope: SecretScope
    storage: ManagedStorage
    session_id: str | None = None
    consumers: tuple[str, ...] = ()
    updated_at: str = ""


@dataclass(frozen=True)
class ResolvedSecret:
    """Resolved credential for an authorized host or sandbox consumer."""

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
        return SecretMetadata(
            name=self.name, scope=self.scope, storage=self.storage,
            session_id=self.session_id, consumers=self.consumers, updated_at=self.updated_at,
        )


def _consumer_matches(authorized: Iterable[str], requested: str | None, scope: SecretScope) -> bool:
    if requested is None:
        return True
    allowed = set(authorized)
    if scope == "sandbox":
        return requested == "sandbox" and ("sandbox" in allowed or "*" in allowed)
    return requested in allowed or "host:*" in allowed


class SecretStore:
    """Thread-safe session + encrypted persistent credential store."""

    def __init__(self, config_dir: Path | None = None, *, environ: Mapping[str, str] | None = None) -> None:
        base = (config_dir or (Path.home() / ".deep-agent")).expanduser()
        self.directory = base / "secrets"
        self.entries_dir = self.directory / "entries"
        self._environ = os.environ if environ is None else environ
        self._lock = threading.RLock()
        self._session_entries: dict[str, dict[str, _SecretRecord]] = {}
        self._persistent_cache: dict[str, tuple[tuple[int, int, int], _SecretRecord]] = {}
        self._persistent_loaded = False
        self._entries_dir_mtime_ns: int = -1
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
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as handle:
            token = handle.read()
        try:
            raw = json.loads(cipher.decrypt(token).decode("utf-8"))
        except (InvalidToken, UnicodeError, ValueError):
            # Never chain JSONDecodeError (.doc carries decrypted plaintext secret!).
            raise OSError(f"Corrupted encrypted credential {name}") from None
        if not isinstance(raw, dict) or raw.get("name") != name:
            raise OSError(f"Invalid credential record for {name}")
        scope = validate_secret_scope(raw.get("scope"))
        value = raw.get("value")
        if not isinstance(value, str) or value == "":
            raise OSError(f"Invalid credential value for {name}")
        consumers_raw = raw.get("consumers")
        consumers = tuple(dict.fromkeys(str(item) for item in consumers_raw if item)) if isinstance(consumers_raw, list) else ()
        return _SecretRecord(
            name=name, value=value, scope=scope, storage="persistent",
            session_id=None, consumers=consumers, updated_at=str(raw.get("updated_at") or ""),
        )

    def _write_persistent_locked(self, record: _SecretRecord, fernet: Fernet | None = None) -> None:
        cipher = fernet or load_or_create_fernet(self.directory)
        payload = json.dumps(
            {
                "name": record.name, "scope": record.scope, "value": record.value,
                "consumers": list(record.consumers), "updated_at": record.updated_at,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        target = self._entry_path(record.name)
        atomic_write_bytes(target, cipher.encrypt(payload), mode=0o600, dir_mode=0o700)
        st = os.lstat(target)
        self._persistent_cache[record.name] = ((st.st_ino, st.st_mtime_ns, st.st_size), record)
        self._persistent_loaded = True
        self._record_entries_mtime_locked()

    def _retire_locked(self, name: str, value: str) -> None:
        if value:
            self._retired_refs[(name, value)] = SecretRef(name=name, value=value, raw=False)

    def _refresh_persistent_cache_locked(self, *, strict: bool = False) -> dict[str, _SecretRecord]:
        """Refresh persistent cache using cheap stat keys; decrypt only new/modified entries.

        When ``strict=True``, entries that fail verification/decryption are excluded from
        the returned mapping (fail-closed injection) while keeping the last-known cache
        intact for output redaction.
        """
        if not self.entries_dir.is_dir():
            self._persistent_cache.clear()
            self._persistent_loaded = True
            return {}
        failed: set[str] = set()
        try:
            with self._file_lock():
                fernet: Fernet | None = None
                seen: set[str] = set()
                for path in sorted(self.entries_dir.glob("*.enc")):
                    name = path.stem
                    if not valid_secret_name(name):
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
                    stat_key = (st.st_ino, st.st_mtime_ns, st.st_size)
                    cached = self._persistent_cache.get(name)
                    if cached is not None and cached[0] == stat_key:
                        continue
                    try:
                        fernet = fernet or load_or_create_fernet(self.directory)
                        rec = self._read_persistent_locked(name, fernet)
                        if rec is not None:
                            if cached is not None and cached[1].value != rec.value:
                                self._retire_locked(cached[1].name, cached[1].value)
                            self._persistent_cache[name] = (stat_key, rec)
                    except (OSError, ValueError):
                        failed.add(name)
                        continue
                for stale in list(self._persistent_cache):
                    if stale not in seen:
                        old_rec = self._persistent_cache.pop(stale)[1]
                        self._retire_locked(old_rec.name, old_rec.value)
                self._persistent_loaded = True
                self._record_entries_mtime_locked()
        except (OSError, ValueError):
            if strict:
                return {}
        return {
            name: entry[1]
            for name, entry in self._persistent_cache.items()
            if not (strict and name in failed)
        }

    def acquire_redaction_hold(self) -> None:
        with self._lock:
            self._redaction_holds += 1

    def release_redaction_hold(self) -> int:
        with self._lock:
            if self._redaction_holds > 0:
                self._redaction_holds -= 1
            if self._redaction_holds == 0 and self._retired_refs:
                reclaimed = len(self._retired_refs)
                self._retired_refs.clear()
                return reclaimed
            return 0

    def prune_retired(self, *, force: bool = False) -> int:
        with self._lock:
            if not force and self._redaction_holds > 0:
                return 0
            reclaimed = len(self._retired_refs)
            self._retired_refs.clear()
            return reclaimed

    @property
    def retired_count(self) -> int:
        with self._lock:
            return len(self._retired_refs)

    def has_session_secret(self, name: str) -> bool:
        try:
            validated = validate_secret_name(name)
        except ValueError:
            return False
        with self._lock:
            return any(validated in bucket for bucket in self._session_entries.values())

    def get_metadata(
        self,
        name: str,
        *,
        session_id: str | None = None,
        storage: ManagedStorage | None = None,
    ) -> SecretMetadata | None:
        validated = validate_secret_name(name)
        with self._lock:
            if storage in (None, "session") and session_id:
                rec = self._session_entries.get(session_id, {}).get(validated)
                if rec is not None:
                    return rec.metadata()
                if storage == "session":
                    return None
            if storage in (None, "persistent") and self.entries_dir.is_dir():
                with self._file_lock():
                    rec = self._read_persistent_locked(validated)
                    if rec is not None:
                        return rec.metadata()
        return None

    def find_conflicts(
        self,
        items: Sequence[tuple[str, ManagedStorage]],
        *,
        session_id: str | None = None,
    ) -> list[SecretMetadata]:
        conflicts: list[SecretMetadata] = []
        with self._lock:
            for name, storage in items:
                validated = validate_secret_name(name)
                other: ManagedStorage = "persistent" if storage == "session" else "session"
                existing = (
                    self.get_metadata(validated, session_id=session_id, storage=storage)
                    or self.get_metadata(validated, session_id=session_id, storage=other)
                )
                if existing is not None:
                    conflicts.append(existing)
        return conflicts

    def set_secret(
        self,
        name: str,
        value: str,
        *,
        scope: SecretScope,
        storage: ManagedStorage = "session",
        session_id: str | None = None,
        consumers: Iterable[str] = (),
        overwrite: bool = False,
    ) -> SecretMetadata:
        return self.set_secrets_atomic(
            [(name, value, scope, storage, tuple(consumers))],
            session_id=session_id,
            overwrite=overwrite,
        )[0]

    def set_secrets_atomic(
        self,
        entries: Sequence[tuple[str, str, SecretScope, ManagedStorage, Sequence[str]]],
        *,
        session_id: str | None = None,
        overwrite: bool = False,
    ) -> list[SecretMetadata]:
        """Validate and store a batch of secrets atomically; rolls back on failure."""
        if not entries:
            return []
        normalized: list[tuple[str, str, SecretScope, ManagedStorage, tuple[str, ...]]] = []
        seen_names: set[str] = set()
        for raw_name, raw_value, raw_scope, raw_storage, raw_consumers in entries:
            name = validate_secret_name(raw_name)
            if name in seen_names:
                raise ValueError(f"Duplicate credential name in batch: {name}")
            seen_names.add(name)
            scope = validate_secret_scope(raw_scope)
            if raw_storage not in MANAGED_STORAGES:
                raise ValueError(f"Unsupported credential storage {raw_storage!r}")
            if raw_storage == "session" and not session_id:
                raise ValueError("Session-scoped credentials require an active session_id")
            if not isinstance(raw_value, str) or raw_value == "":
                raise ValueError(f"Credential {name} must not be empty")
            default_consumers = ("sandbox",) if scope == "sandbox" else ()
            merged = tuple(dict.fromkeys([*default_consumers, *(str(c) for c in raw_consumers if c)]))
            normalized.append((name, raw_value, scope, raw_storage, merged))

        now = datetime.now(timezone.utc).isoformat()
        has_persistent = any(storage == "persistent" for _, _, _, storage, _ in normalized)
        needs_disk = has_persistent or self.entries_dir.is_dir()
        with self._lock:
            lock_ctx = self._file_lock() if needs_disk else None
            try:
                fernet = load_or_create_fernet(self.directory) if has_persistent else None
                if not overwrite:
                    conflicts = [
                        name
                        for name, _val, _scope, _storage, _cons in normalized
                        if (session_id and name in self._session_entries.get(session_id, {}))
                        or (self.entries_dir.is_dir() and self._read_persistent_locked(name, fernet) is not None)
                    ]
                    if conflicts:
                        raise SecretExistsError(conflicts)

                prev_session: dict[str, _SecretRecord | None] = {}
                prev_persistent: dict[str, bytes | None] = {}
                for name, _val, _scope, storage, _cons in normalized:
                    if storage == "session" and session_id:
                        prev_session[name] = self._session_entries.get(session_id, {}).get(name)
                    elif storage == "persistent":
                        path = self._entry_path(name)
                        if path.is_symlink():
                            raise OSError(f"Refusing symlinked secret entry: {path}")
                        if path.exists():
                            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as handle:
                                prev_persistent[name] = handle.read()
                        else:
                            prev_persistent[name] = None

                results: list[SecretMetadata] = []
                written_persistent: list[str] = []
                written_session: list[str] = []
                try:
                    for name, value, scope, storage, consumers in normalized:
                        if storage == "session":
                            assert session_id is not None
                            bucket = self._session_entries.setdefault(session_id, {})
                            old = bucket.get(name)
                            merged = tuple(dict.fromkeys([*old.consumers, *consumers])) if (old and old.scope == scope) else consumers
                            record = _SecretRecord(name, value, scope, "session", session_id, merged, now)
                            bucket[name] = record
                            written_session.append(name)
                        else:
                            try:
                                old = self._read_persistent_locked(name, fernet)
                            except (OSError, ValueError):
                                if not overwrite:
                                    raise
                                old = None
                            merged = tuple(dict.fromkeys([*old.consumers, *consumers])) if (old and old.scope == scope) else consumers
                            record = _SecretRecord(name, value, scope, "persistent", None, merged, now)
                            self._write_persistent_locked(record, fernet)
                            written_persistent.append(name)
                        if old is not None and old.value != value:
                            self._retire_locked(name, old.value)
                        results.append(record.metadata())
                except BaseException:
                    if session_id and written_session:
                        bucket = self._session_entries.get(session_id, {})
                        for name in written_session:
                            prior = prev_session.get(name)
                            if prior is None:
                                bucket.pop(name, None)
                            else:
                                bucket[name] = prior
                    for name in written_persistent:
                        path = self._entry_path(name)
                        prior_bytes = prev_persistent.get(name)
                        try:
                            if prior_bytes is None:
                                path.unlink(missing_ok=True)
                            else:
                                atomic_write_bytes(path, prior_bytes, mode=0o600, dir_mode=0o700)
                                self._persistent_loaded = False
                            self._persistent_cache.pop(name, None)
                        except OSError:
                            pass
                    raise
                return results
            finally:
                if lock_ctx is not None:
                    lock_ctx.close()

    def _mutate_record_consumers(
        self,
        name: str,
        *,
        session_id: str | None,
        updater: Callable[[_SecretRecord], bool],
    ) -> bool:
        validated = validate_secret_name(name)
        changed = False
        with self._lock:
            if session_id:
                rec = self._session_entries.get(session_id, {}).get(validated)
                if rec is not None and updater(rec):
                    changed = True
            if self.entries_dir.is_dir():
                with self._file_lock():
                    fernet = load_or_create_fernet(self.directory)
                    rec = self._read_persistent_locked(validated, fernet)
                    if rec is not None and updater(rec):
                        self._write_persistent_locked(rec, fernet)
                        changed = True
        return changed

    def authorize_consumer(
        self,
        name: str,
        consumer: str,
        *,
        expected_scope: SecretScope = "host",
        session_id: str | None = None,
    ) -> bool:
        if not consumer or (consumer in ("*", "host:*") and expected_scope == "sandbox"):
            return False

        def _grant(rec: _SecretRecord) -> bool:
            if rec.scope != expected_scope:
                raise SecretAccessError(
                    f"Credential {rec.name} has scope '{rec.scope}', cannot authorize for '{expected_scope}'"
                )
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

    def _resolve_record_locked(
        self,
        record: _SecretRecord,
        *,
        target_scope: SecretScope,
        consumer: str | None,
        allow_session: bool,
    ) -> ResolvedSecret:
        if record.storage == "session" and not allow_session:
            raise SecretAccessError(
                f"Session credential {record.name} cannot be used by a persistent global consumer"
            )
        if record.scope != target_scope:
            raise SecretAccessError(
                f"Credential {record.name} has scope '{record.scope}' and cannot be used in '{target_scope}'"
            )
        if not _consumer_matches(record.consumers, consumer, target_scope):
            raise SecretAccessError(
                f"Credential {record.name} is not authorized for consumer {consumer!r}"
            )
        return ResolvedSecret(record.name, record.value, record.scope, record.storage, record.consumers)

    def resolve_secret(
        self,
        name: str,
        *,
        scope: SecretScope,
        session_id: str | None = None,
        consumer: str | None = None,
        allow_session: bool = True,
        allow_env: bool = False,
    ) -> ResolvedSecret | None:
        validated = validate_secret_name(name)
        target_scope = validate_secret_scope(scope)
        with self._lock:
            if session_id:
                sess_rec = self._session_entries.get(session_id, {}).get(validated)
                if sess_rec is not None:
                    return self._resolve_record_locked(
                        sess_rec, target_scope=target_scope, consumer=consumer, allow_session=allow_session,
                    )
            if self.entries_dir.is_dir():
                with self._file_lock():
                    pers_rec = self._read_persistent_locked(validated)
                if pers_rec is not None:
                    return self._resolve_record_locked(
                        pers_rec, target_scope=target_scope, consumer=consumer, allow_session=True,
                    )
            if allow_env:
                env_val = self._environ.get(validated)
                if env_val:
                    return ResolvedSecret(validated, env_val, target_scope, "environment")
        return None

    def sandbox_env_for_session(self, session_id: str | None) -> dict[str, str]:
        """Return all authorized ``sandbox`` credentials with single-lock stat-verified reads."""
        merged: dict[str, str] = {}
        with self._lock:
            sess_bucket = self._session_entries.get(session_id, {}) if session_id else {}
            for name, rec in sorted(sess_bucket.items()):
                try:
                    resolved = self._resolve_record_locked(
                        rec, target_scope="sandbox", consumer="sandbox", allow_session=True,
                    )
                    merged[resolved.name] = resolved.value
                except SecretAccessError:
                    continue
            for name, rec in sorted(self._refresh_persistent_cache_locked(strict=True).items()):
                if name in sess_bucket:
                    continue
                try:
                    resolved = self._resolve_record_locked(
                        rec, target_scope="sandbox", consumer="sandbox", allow_session=True,
                    )
                    merged[resolved.name] = resolved.value
                except SecretAccessError:
                    continue
        return merged

    def delete_secret(
        self,
        name: str,
        *,
        storage: ManagedStorage | None = None,
        session_id: str | None = None,
    ) -> bool:
        validated = validate_secret_name(name)
        removed = False
        with self._lock:
            if storage in (None, "session") and session_id:
                bucket = self._session_entries.get(session_id)
                if bucket is not None:
                    old = bucket.pop(validated, None)
                    if old is not None:
                        self._retire_locked(validated, old.value)
                        removed = True
                    if not bucket:
                        self._session_entries.pop(session_id, None)
            if storage in (None, "persistent") and self.entries_dir.is_dir():
                with self._file_lock():
                    path = self._entry_path(validated)
                    cached = self._persistent_cache.pop(validated, None)
                    if path.exists():
                        retired_val = ""
                        try:
                            old = self._read_persistent_locked(validated)
                            if old is not None:
                                retired_val = old.value
                        except OSError:
                            if cached is not None:
                                retired_val = cached[1].value
                        if retired_val:
                            self._retire_locked(validated, retired_val)
                        path.unlink(missing_ok=True)
                        removed = True
                    elif cached is not None:
                        self._retire_locked(validated, cached[1].value)
        return removed

    def list_secrets(self, *, session_id: str | None = None) -> list[SecretMetadata]:
        with self._lock:
            items = [
                self._session_entries[session_id][name].metadata()
                for name in sorted(self._session_entries.get(session_id, {}))
            ] if session_id else []
            pers_records = self._refresh_persistent_cache_locked()
            items.extend(pers_records[name].metadata() for name in sorted(pers_records))
            return items

    def clear_session(self, session_id: str) -> int:
        if not session_id:
            return 0
        with self._lock:
            bucket = self._session_entries.pop(session_id, None)
            if not bucket:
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
        """Return ``SecretRef`` placeholders from memory (zero disk decrypt per output chunk)."""
        refs: list[SecretRef] = []
        floor = max(1, min_length)
        with self._lock:
            if self.entries_dir.is_dir():
                need_refresh = not self._persistent_loaded
                if not need_refresh:
                    try:
                        need_refresh = os.lstat(self.entries_dir).st_mtime_ns != self._entries_dir_mtime_ns
                    except OSError:
                        pass
                if need_refresh:
                    self._refresh_persistent_cache_locked()
            buckets = (
                [self._session_entries.get(session_id, {})] if session_id else []
            ) + [b for sid, b in self._session_entries.items() if sid != session_id]
            for bucket in buckets:
                for rec in bucket.values():
                    if len(rec.value) >= floor:
                        refs.append(SecretRef(name=rec.name, value=rec.value, raw=False))
            for _stat_key, rec in self._persistent_cache.values():
                if len(rec.value) >= floor:
                    refs.append(SecretRef(name=rec.name, value=rec.value, raw=False))
            refs.extend(r for r in self._retired_refs.values() if len(r.value) >= floor)
        return tuple(refs)
