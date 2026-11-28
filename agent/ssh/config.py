"""Parse and atomically store ~/.deep-agent/ssh.json and discover ~/.ssh/config aliases.

Passwords and passphrases are never stored in ssh.json; only non-sensitive host
metadata and optional SecretStore reference names live here.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Literal

from agent.secrets.store import RESERVED_SECRET_NAMES, validate_secret_name


SSHScope = Literal["restricted", "full-access"]
ProfileSource = Literal["saved", "ssh_config", "adhoc"]

_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_HOST_RE = re.compile(r"^[A-Za-z0-9:][A-Za-z0-9._:\[\]-]{0,252}$")
_USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")
_SECRET_KEY_RE = re.compile(r"(?i)password|passwd|passphrase|secret|private_key|token")

RESERVED_ALIASES: frozenset[str] = frozenset({
    "connect",
    "disconnect",
    "off",
    "local",
    "reconnect",
    "status",
    "add",
    "remove",
    "rm",
    "list",
    "ls",
    "upload",
    "download",
    "forward",
    "unforward",
    "scope",
})


class SSHConfigError(ValueError):
    """Invalid SSH host profile or malformed ssh.json catalog."""


def valid_alias(name: object) -> bool:
    if not isinstance(name, str):
        return False
    text = name.strip()
    if not text or not _ALIAS_RE.fullmatch(text):
        return False
    return text.lower() not in RESERVED_ALIASES


def validate_alias(name: object) -> str:
    text = str(name or "").strip()
    if not valid_alias(text):
        raise SSHConfigError(
            f"Invalid SSH alias {name!r}: must match [A-Za-z0-9][A-Za-z0-9._-]* "
            "and must not be a reserved /ssh subcommand"
        )
    return text


def validate_host(host: object) -> str:
    text = str(host or "").strip()
    if not text or text.startswith("-") or any(ch.isspace() for ch in text):
        raise SSHConfigError(f"Invalid SSH host {host!r}")
    if not _HOST_RE.fullmatch(text):
        raise SSHConfigError(f"Invalid SSH host {host!r}")
    return text


def validate_user(user: object | None) -> str | None:
    if user is None:
        return None
    text = str(user).strip()
    if not text:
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
    text = str(remote_dir or "").strip()
    if not text:
        return "~"
    if "\x00" in text or "\n" in text or "\r" in text:
        raise SSHConfigError("Remote directory cannot contain control characters")
    return text


def validate_identity_file(path: object | None) -> str | None:
    if path is None:
        return None
    text = str(path).strip()
    if not text:
        return None
    if text.startswith("-") or "\x00" in text or "\n" in text or "\r" in text:
        raise SSHConfigError(f"Invalid identity_file path {path!r}")
    return text


def validate_scope(scope: object | None) -> SSHScope:
    text = str(scope or "restricted").strip().lower()
    if text == "restricted":
        return "restricted"
    if text == "full-access":
        return "full-access"
    raise SSHConfigError(f"SSH scope must be restricted or full-access, got {scope!r}")


def default_credential_ref_for_alias(alias: str) -> str:
    """Derive a valid, deterministic SecretStore ref name for an SSH host alias."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", alias.upper()).strip("_") or "HOST"
    candidate = f"SSH_CRED_{cleaned}"
    if candidate in RESERVED_SECRET_NAMES or candidate.startswith("LC_"):
        candidate = f"SSH_HOST_{cleaned}"
    return validate_secret_name(candidate)


@dataclass(frozen=True)
class SSHHostProfile:
    """Non-sensitive SSH target metadata. Plaintext secrets never live here."""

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
            object.__setattr__(self, "alias", validate_alias(self.alias))
        else:
            alias = str(self.alias or "").strip()
            if not alias or alias.startswith("-") or any(ch.isspace() for ch in alias):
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
        if self.port is not None and self.port != 22:
            return f"{base}:{self.port}"
        return base

    def fingerprint(self) -> str:
        """Stable SHA256 fingerprint of target identity for SecretStore consumer binding."""
        payload = {
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "identity_file": self.identity_file,
            "host_key_fingerprint": self.host_key_fingerprint,
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def secret_consumer(self) -> str:
        return f"ssh:{self.alias}:{self.fingerprint()}"

    def default_credential_ref(self) -> str:
        return self.credential_ref or default_credential_ref_for_alias(self.alias)

    def to_json(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "host": self.host,
            "remote_dir": self.remote_dir,
            "scope": self.scope,
        }
        if self.port is not None:
            body["port"] = self.port
        if self.user is not None:
            body["user"] = self.user
        if self.identity_file is not None:
            body["identity_file"] = self.identity_file
        if self.credential_ref is not None:
            body["credential_ref"] = self.credential_ref
        if self.host_key_fingerprint:
            body["host_key_fingerprint"] = self.host_key_fingerprint
        return body


def _reject_secret_keys(alias: str, raw: Mapping[str, Any]) -> None:
    for key in raw:
        if key == "credential_ref":
            continue
        if _SECRET_KEY_RE.search(str(key)):
            raise SSHConfigError(
                f"SSH host {alias!r} must not store plaintext secrets in ssh.json (rejected field {key!r}); "
                "use credential_ref with SecretStore instead"
            )


def parse_profile(alias: str, raw: Any) -> SSHHostProfile:
    if not isinstance(raw, Mapping):
        raise SSHConfigError(f"SSH host {alias!r} must be a JSON object")
    _reject_secret_keys(alias, raw)
    allowed = {"host", "port", "user", "remote_dir", "identity_file", "credential_ref", "host_key_fingerprint", "scope"}
    unknown = set(raw) - allowed
    if unknown:
        raise SSHConfigError(f"SSH host {alias!r} has unknown fields: {', '.join(sorted(unknown))}")
    return SSHHostProfile(
        alias=alias,
        host=raw.get("host", ""),
        port=raw.get("port"),
        user=raw.get("user"),
        remote_dir=raw.get("remote_dir", "~"),
        identity_file=raw.get("identity_file"),
        credential_ref=raw.get("credential_ref"),
        host_key_fingerprint=raw.get("host_key_fingerprint", ""),
        scope=raw.get("scope", "restricted"),
        source="saved",
    )


class SSHConfigStore:
    """Atomic 0600 JSON store for saved SSH host profiles under ~/.deep-agent/ssh.json."""

    def __init__(self, config_dir: Path | None = None) -> None:
        base = (config_dir or (Path.home() / ".deep-agent")).expanduser()
        self.directory = base
        self.path = base / "ssh.json"

    def load(self) -> tuple[dict[str, SSHHostProfile], dict[str, str]]:
        """Return (valid_profiles, errors_by_alias)."""
        if not self.path.exists():
            return {}, {}
        if self.path.is_symlink():
            return {}, {"_file": f"Refusing symlinked SSH config: {self.path}"}
        try:
            fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
        except (OSError, ValueError) as exc:
            return {}, {"_file": f"Failed to read {self.path}: {exc}"}
        if not isinstance(raw, dict):
            return {}, {"_file": f"{self.path} must contain a JSON object"}
        hosts_raw = raw.get("hosts", {})
        if not isinstance(hosts_raw, dict):
            return {}, {"_file": f"{self.path} field 'hosts' must be an object"}
        profiles: dict[str, SSHHostProfile] = {}
        errors: dict[str, str] = {}
        for alias, entry in hosts_raw.items():
            try:
                profile = parse_profile(str(alias), entry)
                profiles[profile.alias] = profile
            except (SSHConfigError, ValueError) as exc:
                errors[str(alias)] = str(exc)
        return profiles, errors

    def save(self, profiles: Mapping[str, SSHHostProfile]) -> None:
        if self.directory.exists() and self.directory.is_symlink():
            raise OSError(f"Refusing symlinked config directory: {self.directory}")
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.directory, 0o700)
        if self.path.exists() and self.path.is_symlink():
            raise OSError(f"Refusing symlinked SSH config: {self.path}")
        payload = {
            "version": 1,
            "hosts": {
                alias: profile.to_json()
                for alias, profile in sorted(profiles.items())
            },
        }
        encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        fd, temp_path = tempfile.mkstemp(dir=self.directory, prefix=".ssh-", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temp_path, 0o600)
            os.replace(temp_path, self.path)
            os.chmod(self.path, 0o600)
        except BaseException:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            raise

    def upsert(self, profile: SSHHostProfile) -> SSHHostProfile:
        saved_profile = replace(profile, source="saved")
        profiles, _ = self.load()
        profiles[saved_profile.alias] = saved_profile
        self.save(profiles)
        return saved_profile

    def remove(self, alias: str) -> bool:
        profiles, _ = self.load()
        if alias not in profiles:
            return False
        del profiles[alias]
        self.save(profiles)
        return True

    def update_host_key_fingerprint(self, alias: str, fingerprint: str) -> SSHHostProfile | None:
        profiles, _ = self.load()
        current = profiles.get(alias)
        if current is None:
            return None
        updated = replace(current, host_key_fingerprint=fingerprint)
        profiles[alias] = updated
        self.save(profiles)
        return updated


def discover_ssh_config_aliases(ssh_config_path: Path | None = None, *, _depth: int = 0) -> list[str]:
    """Read concrete Host aliases from ~/.ssh/config (excluding wildcards)."""
    if _depth > 2:
        return []
    path = (ssh_config_path or (Path.home() / ".ssh" / "config")).expanduser()
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    aliases: list[str] = []
    seen: set[str] = set()
    ssh_dir = path.parent
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        keyword, rest = parts[0].lower(), parts[1].strip()
        if keyword == "include":
            for pattern in rest.split():
                inc = Path(pattern).expanduser()
                if not inc.is_absolute():
                    inc = ssh_dir / inc
                parent = inc.parent
                if parent.is_dir():
                    for match in sorted(parent.glob(inc.name)):
                        for sub in discover_ssh_config_aliases(match, _depth=_depth + 1):
                            if sub not in seen:
                                seen.add(sub)
                                aliases.append(sub)
            continue
        if keyword != "host":
            continue
        for token in rest.split():
            if any(ch in token for ch in ("*", "?", "!", "%")) or token.startswith("-"):
                continue
            if token not in seen and _HOST_RE.fullmatch(token):
                seen.add(token)
                aliases.append(token)
    return aliases


def _split_remote_dir(spec: str) -> tuple[str, str | None]:
    """Split trailing ':/path' or ':~...' from an SSH target spec while preserving IPv6 & ports."""
    if ":/" in spec:
        head, tail = spec.split(":/", 1)
        return head, "/" + tail
    if ":~" in spec:
        head, tail = spec.split(":~", 1)
        return head, "~" + tail
    return spec, None


def parse_ssh_spec(
    raw: str,
    *,
    saved: Mapping[str, SSHHostProfile] = (),
    ssh_config_aliases: Collection[str] = (),
) -> SSHHostProfile:
    """Resolve an alias, ~/.ssh/config host, or ad-hoc user@host[:port][:/remote_dir]."""
    text = raw.strip()
    if not text or any(ch.isspace() for ch in text):
        raise SSHConfigError("SSH target must be a single non-empty alias or user@host[:port][:/dir]")
    if text.startswith("-"):
        raise SSHConfigError(f"Invalid SSH target {raw!r}")

    target_part, dir_override = _split_remote_dir(text)
    if target_part in saved:
        profile = saved[target_part]
        if dir_override is not None:
            return replace(profile, remote_dir=dir_override)
        return profile

    if target_part in ssh_config_aliases:
        return SSHHostProfile(
            alias=target_part,
            host=target_part,
            remote_dir=dir_override or "~",
            source="ssh_config",
        )

    user: str | None = None
    host_port = target_part
    if "@" in host_port:
        user_part, host_port = host_port.rsplit("@", 1)
        user = validate_user(user_part)
        if not user:
            raise SSHConfigError(f"Missing username before '@' in {raw!r}")

    port: int | None = None
    if host_port.startswith("["):
        if "]" not in host_port:
            raise SSHConfigError(f"Malformed IPv6 host in {raw!r}")
        bracket_host, rest = host_port.split("]", 1)
        host = bracket_host[1:]
        if rest.startswith(":"):
            port = validate_port(rest[1:])
        elif rest:
            raise SSHConfigError(f"Unexpected suffix after IPv6 host in {raw!r}")
    elif ":" in host_port:
        host_part, port_part = host_port.rsplit(":", 1)
        if port_part.isdigit():
            host = host_part
            port = validate_port(port_part)
        else:
            raise SSHConfigError(
                f"Invalid port or remote path in {raw!r}; remote paths must start with '/' or '~'"
            )
    else:
        host = host_port

    host = validate_host(host)
    alias = re.sub(r"[^A-Za-z0-9._-]", "-", host).strip("-") or "remote"
    return SSHHostProfile(
        alias=alias,
        host=host,
        port=port,
        user=user,
        remote_dir=dir_override or "~",
        source="adhoc",
    )
