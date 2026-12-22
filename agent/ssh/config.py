"""Parse and atomically store ~/.deep-agent/ssh.json and discover ~/.ssh/config aliases."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
from typing import Any, Literal

from agent.core.io_atomic import atomic_write_bytes, open_private_dir, read_private_text
from agent.secrets.store import RESERVED_SECRET_NAMES, validate_secret_name

SSHScope = Literal["restricted", "full-access"]
ProfileSource = Literal["saved", "ssh_config", "adhoc"]

_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_HOST_RE = re.compile(r"^[A-Za-z0-9:][A-Za-z0-9._:\[\]-]{0,252}$")
_USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")
_SECRET_KEY_RE = re.compile(r"(?i)password|passwd|passphrase|secret|private_key|token")
RESERVED_ALIASES: frozenset[str] = frozenset({
    "connect", "disconnect", "off", "local", "reconnect", "status",
    "add", "remove", "rm", "list", "ls", "upload", "download", "forward", "unforward", "scope",
})


class SSHConfigError(ValueError):
    """Invalid SSH host profile or malformed ssh.json catalog."""


def valid_alias(name: object) -> bool:
    if not isinstance(name, str):
        return False
    text = name.strip()
    return bool(text and _ALIAS_RE.fullmatch(text) and text.lower() not in RESERVED_ALIASES)


def validate_alias(name: object) -> str:
    text = str(name or "").strip()
    if not valid_alias(text):
        raise SSHConfigError(f"Invalid SSH alias {name!r}: must match [A-Za-z0-9][A-Za-z0-9._-]* and must not be a reserved /ssh subcommand")
    return text


def validate_host(host: object) -> str:
    text = str(host or "").strip()
    if not text or text.startswith("-") or any(c.isspace() for c in text) or not _HOST_RE.fullmatch(text):
        raise SSHConfigError(f"Invalid SSH host {host!r}")
    return text


def validate_user(user: object | None) -> str | None:
    if user is None or not (text := str(user).strip()):
        return None
    if text.startswith("-") or not _USER_RE.fullmatch(text):
        raise SSHConfigError(f"Invalid SSH user {user!r}")
    return text


def validate_port(port: object | None) -> int | None:
    if port is None or port == "":
        return None
    if isinstance(port, bool):
        raise SSHConfigError(f"Invalid SSH port {port!r}")
    try:
        value = int(port)
    except (TypeError, ValueError) as exc:
        raise SSHConfigError(f"Invalid SSH port {port!r}") from exc
    if not 1 <= value <= 65535:
        raise SSHConfigError(f"SSH port must be between 1 and 65535, got {value}")
    return value


def validate_remote_dir(remote_dir: object | None) -> str:
    if not (text := str(remote_dir or "").strip()):
        return "~"
    if any(c in text for c in ("\x00", "\n", "\r")):
        raise SSHConfigError("Remote directory cannot contain control characters")
    return text


def validate_identity_file(path: object | None) -> str | None:
    if path is None or not (text := str(path).strip()):
        return None
    if text.startswith("-") or any(c in text for c in ("\x00", "\n", "\r")):
        raise SSHConfigError(f"Invalid identity_file path {path!r}")
    return text


def validate_scope(scope: object | None) -> SSHScope:
    text = str(scope or "restricted").strip().lower()
    if text in ("restricted", "full-access"):
        return text  # type: ignore[return-value]
    raise SSHConfigError(f"SSH scope must be restricted or full-access, got {scope!r}")


def normalize_identity_path(path: str) -> str:
    text = (path or "").strip()
    if not text:
        return ""
    return str(Path(text).expanduser().resolve(strict=False))


def default_credential_ref_for_alias(alias: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", alias.upper()).strip("_") or "HOST"
    cand = f"SSH_CRED_{cleaned}"
    if cand in RESERVED_SECRET_NAMES or cand.startswith("LC_"):
        cand = f"SSH_HOST_{cleaned}"
    return validate_secret_name(cand)


@dataclass(frozen=True)
class SSHHostProfile:
    """Non-sensitive SSH target metadata; plaintext secrets never live here."""

    alias: str
    host: str
    port: int | None = None
    user: str | None = None
    remote_dir: str = "~"
    identity_file: str | None = None
    credential_ref: str | None = None
    host_key_fingerprint: str = ""
    scope: SSHScope = "restricted"
    source: ProfileSource = "saved"

    def __post_init__(self) -> None:
        if self.source == "saved":
            alias = validate_alias(self.alias)
        else:
            alias = str(self.alias or "").strip()
            if not alias or alias.startswith("-") or any(c.isspace() for c in alias):
                raise SSHConfigError(f"Invalid SSH target label {self.alias!r}")
        object.__setattr__(self, "alias", alias)
        object.__setattr__(self, "host", validate_host(self.host))
        object.__setattr__(self, "port", validate_port(self.port))
        object.__setattr__(self, "user", validate_user(self.user))
        object.__setattr__(self, "remote_dir", validate_remote_dir(self.remote_dir))
        object.__setattr__(self, "identity_file", validate_identity_file(self.identity_file))
        if self.credential_ref is not None:
            ref = str(self.credential_ref).strip()
            object.__setattr__(self, "credential_ref", validate_secret_name(ref) if ref else None)
        object.__setattr__(self, "host_key_fingerprint", str(self.host_key_fingerprint or "").strip())
        object.__setattr__(self, "scope", validate_scope(self.scope))

    def ssh_destination(self) -> str:
        return f"{self.user}@{self.host}" if self.user else self.host

    def display_target(self) -> str:
        base = self.ssh_destination()
        return f"{base}:{self.port}" if self.port is not None and self.port != 22 else base

    def fingerprint(self) -> str:
        payload = {"host": self.host, "port": self.port, "user": self.user, "identity_file": self.identity_file, "host_key_fingerprint": self.host_key_fingerprint}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

    def secret_consumer(self) -> str:
        return f"ssh:{self.alias}:{self.fingerprint()}"

    def secret_consumer_for(
        self,
        effective_fingerprint: str,
        *,
        auth_kind: str = "password",
        key_path: str = "",
    ) -> str:
        kind = (auth_kind or "password").strip().lower()
        if kind == "passphrase" and key_path.strip():
            key_norm = normalize_identity_path(key_path)
            key_tag = hashlib.sha256(key_norm.encode("utf-8")).hexdigest()[:12]
            return f"ssh:{self.alias}:{effective_fingerprint}:passphrase:{key_tag}"
        return f"ssh:{self.alias}:{effective_fingerprint}:{kind}"

    def default_credential_ref(self) -> str:
        return self.credential_ref or default_credential_ref_for_alias(self.alias)

    def to_json(self) -> dict[str, Any]:
        body: dict[str, Any] = {"host": self.host, "remote_dir": self.remote_dir, "scope": self.scope}
        for key, val in (("port", self.port), ("user", self.user), ("identity_file", self.identity_file), ("credential_ref", self.credential_ref)):
            if val is not None:
                body[key] = val
        if self.host_key_fingerprint:
            body["host_key_fingerprint"] = self.host_key_fingerprint
        return body


def parse_profile(alias: str, raw: Any) -> SSHHostProfile:
    if not isinstance(raw, Mapping):
        raise SSHConfigError(f"SSH host {alias!r} must be a JSON object")
    for key in raw:
        if key != "credential_ref" and _SECRET_KEY_RE.search(str(key)):
            raise SSHConfigError(f"SSH host {alias!r} must not store plaintext secrets in ssh.json (rejected field {key!r}); use credential_ref with SecretStore instead")
    allowed = {"host", "port", "user", "remote_dir", "identity_file", "credential_ref", "host_key_fingerprint", "scope"}
    if (unknown := set(raw) - allowed):
        raise SSHConfigError(f"SSH host {alias!r} has unknown fields: {', '.join(sorted(unknown))}")
    return SSHHostProfile(
        alias=alias, host=raw.get("host", ""), port=raw.get("port"), user=raw.get("user"),
        remote_dir=raw.get("remote_dir", "~"), identity_file=raw.get("identity_file"),
        credential_ref=raw.get("credential_ref"), host_key_fingerprint=raw.get("host_key_fingerprint", ""),
        scope=raw.get("scope", "restricted"), source="saved",
    )


class SSHConfigStore:
    """Atomic 0600 JSON store for saved SSH host profiles under ~/.deep-agent/ssh.json."""

    def __init__(self, config_dir: Path | None = None) -> None:
        self.directory = (config_dir or (Path.home() / ".deep-agent")).expanduser()
        self.path = self.directory / "ssh.json"

    @contextmanager
    def _locked(self):
        dir_fd = open_private_dir(self.directory, mode=0o700, create=True)
        try:
            lock_fd = os.open(
                ".ssh.json.lock",
                os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
                0o600,
                dir_fd=dir_fd,
            )
        finally:
            os.close(dir_fd)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)

    def load(self) -> tuple[dict[str, SSHHostProfile], dict[str, str]]:
        if not self.path.exists():
            return {}, {}
        if self.path.is_symlink():
            return {}, {"_file": f"Refusing symlinked SSH config: {self.path}"}
        try:
            raw = json.loads(read_private_text(self.path, max_bytes=2 * 1024 * 1024))
        except (OSError, ValueError) as exc:
            return {}, {"_file": f"Failed to read {self.path}: {exc}"}
        if not isinstance(raw, dict):
            return {}, {"_file": f"{self.path} must contain a JSON object"}
        hosts_raw = raw.get("hosts", {})
        if not isinstance(hosts_raw, dict):
            return {}, {"_file": f"{self.path} field 'hosts' must be an object"}
        profiles, errors = {}, {}
        for alias, entry in hosts_raw.items():
            try:
                p = parse_profile(str(alias), entry)
                profiles[p.alias] = p
            except (SSHConfigError, ValueError) as exc:
                errors[str(alias)] = str(exc)
        return profiles, errors

    def save(self, profiles: Mapping[str, SSHHostProfile]) -> None:
        if self.directory.exists() and self.directory.is_symlink():
            raise OSError(f"Refusing symlinked config directory: {self.directory}")
        if self.path.exists() and self.path.is_symlink():
            raise OSError(f"Refusing symlinked SSH config: {self.path}")
        payload = {"version": 1, "hosts": {a: p.to_json() for a, p in sorted(profiles.items())}}
        atomic_write_bytes(self.path, (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8"), mode=0o600)

    def _load_strict(self) -> dict[str, SSHHostProfile]:
        profiles, errors = self.load()
        if errors:
            detail = "; ".join(f"{k}: {v}" for k, v in sorted(errors.items()))
            raise SSHConfigError(f"Refusing to overwrite {self.path} with existing errors: {detail}")
        return profiles

    def upsert(self, profile: SSHHostProfile) -> SSHHostProfile:
        saved = replace(profile, source="saved")
        with self._locked():
            profiles = self._load_strict()
            profiles[saved.alias] = saved
            self.save(profiles)
        return saved

    def remove(self, alias: str) -> bool:
        with self._locked():
            profiles = self._load_strict()
            if alias not in profiles:
                return False
            del profiles[alias]
            self.save(profiles)
        return True

    def update_host_key_fingerprint(self, alias: str, fingerprint: str) -> SSHHostProfile | None:
        with self._locked():
            profiles = self._load_strict()
            if (current := profiles.get(alias)) is None:
                return None
            updated = replace(current, host_key_fingerprint=fingerprint)
            profiles[alias] = updated
            self.save(profiles)
        return updated


def discover_ssh_config_aliases(ssh_config_path: Path | None = None, *, _depth: int = 0) -> list[str]:
    if _depth > 2:
        return []
    path = (ssh_config_path or (Path.home() / ".ssh" / "config")).expanduser()
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    aliases, seen, ssh_dir = [], set(), path.parent
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or len(parts := line.split(None, 1)) != 2:
            continue
        kw, rest = parts[0].lower(), parts[1].strip()
        if kw == "include":
            for pat in rest.split():
                inc = Path(pat).expanduser()
                if not inc.is_absolute():
                    inc = ssh_dir / inc
                if inc.parent.is_dir():
                    for match in sorted(inc.parent.glob(inc.name)):
                        for sub in discover_ssh_config_aliases(match, _depth=_depth + 1):
                            if sub not in seen:
                                seen.add(sub)
                                aliases.append(sub)
        elif kw == "host":
            for tok in rest.split():
                if not any(c in tok for c in ("*", "?", "!", "%")) and not tok.startswith("-") and tok not in seen and _HOST_RE.fullmatch(tok):
                    seen.add(tok)
                    aliases.append(tok)
    return aliases


def _split_remote_dir(spec: str) -> tuple[str, str | None]:
    best_pos = -1
    best_marker = ""
    best_prefix = ""
    for marker, prefix in ((":/", "/"), (":~", "~")):
        pos = spec.find(marker)
        if pos != -1 and (best_pos == -1 or pos < best_pos):
            best_pos, best_marker, best_prefix = pos, marker, prefix
    if best_pos != -1:
        head = spec[:best_pos]
        tail = spec[best_pos + len(best_marker) :]
        return head, best_prefix + tail
    return spec, None


def parse_ssh_spec(raw: str, *, saved: Mapping[str, SSHHostProfile] = (), ssh_config_aliases: Collection[str] = ()) -> SSHHostProfile:
    text = raw.strip()
    if not text or any(c.isspace() for c in text):
        raise SSHConfigError("SSH target must be a single non-empty alias or user@host[:port][:/dir]")
    if text.startswith("-"):
        raise SSHConfigError(f"Invalid SSH target {raw!r}")
    target_part, dir_override = _split_remote_dir(text)
    if target_part in saved:
        p = saved[target_part]
        return replace(p, remote_dir=dir_override) if dir_override is not None else p
    if target_part in ssh_config_aliases:
        return SSHHostProfile(alias=target_part, host=target_part, remote_dir=dir_override or "~", source="ssh_config")
    user, host_port, port = None, target_part, None
    if "@" in host_port:
        user_part, host_port = host_port.rsplit("@", 1)
        if not (user := validate_user(user_part)):
            raise SSHConfigError(f"Missing username before '@' in {raw!r}")
    if host_port.startswith("["):
        if "]" not in host_port:
            raise SSHConfigError(f"Malformed IPv6 host in {raw!r}")
        bracket, rest = host_port.split("]", 1)
        host = bracket[1:]
        if rest.startswith(":"):
            port = validate_port(rest[1:])
        elif rest:
            raise SSHConfigError(f"Unexpected suffix after IPv6 host in {raw!r}")
    elif host_port.count(":") > 1:
        try:
            ipaddress.IPv6Address(host_port)
        except ValueError as exc:
            raise SSHConfigError(f"IPv6 address with port must use brackets like [::1]:22 in {raw!r}") from exc
        host = host_port
    elif ":" in host_port:
        host_part, port_part = host_port.rsplit(":", 1)
        if not port_part.isdigit():
            raise SSHConfigError(f"Invalid port or remote path in {raw!r}; remote paths must start with '/' or '~'")
        host, port = host_part, validate_port(port_part)
    else:
        host = host_port
    host = validate_host(host)
    alias = re.sub(r"[^A-Za-z0-9._-]", "-", host).strip("-") or "remote"
    return SSHHostProfile(alias=alias, host=host, port=port, user=user, remote_dir=dir_override or "~", source="adhoc")
