"""OpenSSH effective configuration resolution (``ssh -G``) and strict ``known_hosts`` / KRL trust verification."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import tempfile
from typing import Literal

from agent.core.io_atomic import open_private_dir
from agent.ssh.config import SSHHostProfile, normalize_identity_path

KnownHostState = Literal["trusted", "unknown", "changed", "error"]
_DEFAULT_KNOWN_HOSTS = Path.home() / ".ssh" / "known_hosts"
_KEY_PREFERENCE = ("ssh-ed25519", "ecdsa-sha2-nistp256", "ecdsa-sha2-nistp384", "ecdsa-sha2-nistp521", "ssh-rsa")
_SSH_KEY_TYPE_RE = re.compile(r"^(?:ssh-|ecdsa-sha2-|sk-|rsa-sha2-)[A-Za-z0-9@._-]+$")


def _normalize_ssh_bool(value: str, *, allow_extra: tuple[str, ...] = ()) -> str:
    low = value.strip().lower()
    if low in {"yes", "true", "on", "1"}:
        return "yes"
    if low in {"no", "false", "off", "0"}:
        return "no"
    if low in allow_extra:
        return low
    return low


def _split_ssh_paths(raw: str) -> list[str]:
    try:
        tokens = shlex.split(raw)
    except ValueError:
        tokens = raw.split()
    paths: list[str] = []
    for tok in tokens:
        if tok and tok.lower() != "none":
            expanded = str(Path(tok).expanduser())
            if expanded not in paths:
                paths.append(expanded)
    return paths


@dataclass(frozen=True)
class SSHResolvedConfig:
    """Effective OpenSSH target configuration resolved via ``ssh -G``."""

    hostname: str
    port: int
    user: str
    host_key_alias: str = ""
    proxy_jump: str = ""
    proxy_command: str = ""
    identity_files: tuple[str, ...] = ()
    identity_agent: str = ""
    identities_only: str = ""
    preferred_authentications: str = ""
    password_authentication: str = ""
    kbd_interactive_authentication: str = ""
    pubkey_authentication: str = ""
    user_known_hosts_files: tuple[str, ...] = ()
    global_known_hosts_files: tuple[str, ...] = ()
    known_hosts_command: str = ""
    revoked_host_keys: str = ""
    resolved_from_ssh: bool = False

    @property
    def uses_proxy(self) -> bool:
        return bool(self.proxy_jump or self.proxy_command)

    @property
    def known_hosts_lookup_host(self) -> str:
        # OpenSSH 9.6 looks up HostKeyAlias verbatim (without [alias]:port), and
        # falls back to [hostname]:port (for non-22) or hostname otherwise.
        return self.host_key_alias if self.host_key_alias else format_known_hosts_host(self.hostname, self.port)

    def allows_auth_method(self, auth_kind: str) -> bool:
        kind = (auth_kind or "").strip().lower()
        preferred = (
            [m.strip().lower() for m in self.preferred_authentications.split(",") if m.strip()]
            if self.preferred_authentications
            else []
        )
        if kind == "password":
            if self.password_authentication == "no":
                return False
            if preferred and "password" not in preferred:
                return False
            return True
        if kind == "passphrase":
            if self.pubkey_authentication == "no":
                return False
            if preferred and "publickey" not in preferred:
                return False
            return True
        if kind == "keyboard_interactive":
            if self.kbd_interactive_authentication == "no":
                return False
            if preferred and "keyboard-interactive" not in preferred:
                return False
            return True
        return True

    def _fingerprint_payload(self) -> dict[str, object]:
        return {
            "hostname": self.hostname,
            "port": self.port,
            "user": self.user,
            "host_key_alias": self.host_key_alias,
            "proxy_jump": self.proxy_jump,
            "proxy_command": self.proxy_command,
            "identity_files": list(self.identity_files),
            "identity_agent": self.identity_agent,
            "identities_only": self.identities_only,
            "preferred_authentications": self.preferred_authentications,
            "password_authentication": self.password_authentication,
            "kbd_interactive_authentication": self.kbd_interactive_authentication,
            "pubkey_authentication": self.pubkey_authentication,
            "known_hosts_command": self.known_hosts_command,
            "revoked_host_keys": self.revoked_host_keys,
        }

    def config_fingerprint(self) -> str:
        payload = self._fingerprint_payload()
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

    def identity_fingerprint(self, host_key_fingerprint: str = "") -> str:
        payload = self._fingerprint_payload()
        payload["host_key_fingerprint"] = host_key_fingerprint.strip()
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class KnownHostStatus:
    status: KnownHostState
    host: str
    port: int
    fingerprint: str = ""
    key_type: str = ""
    key_line: str = ""
    expected_fingerprints: tuple[str, ...] = ()
    error: str = ""
    matched_entries: tuple[tuple[str, str, str], ...] = ()
    lookup_host: str = ""
    resolved_config: SSHResolvedConfig | None = None
    revoked_lines: tuple[str, ...] = ()


def format_known_hosts_host(host: str, port: int) -> str:
    return f"[{host}]:{port}" if port != 22 else host


def resolve_ssh_effective_config(
    profile: SSHHostProfile,
    *,
    ssh_bin: str = "ssh",
    ssh_config_path: Path | None = None,
    timeout: float = 5.0,
) -> SSHResolvedConfig:
    cmd = [ssh_bin]
    if ssh_config_path is not None:
        cmd += ["-F", str(ssh_config_path.expanduser())]
    cmd.append("-G")
    if profile.port is not None:
        cmd += ["-p", str(profile.port)]
    if profile.user is not None:
        cmd += ["-l", profile.user]
    if profile.identity_file:
        cmd += ["-i", str(Path(profile.identity_file).expanduser())]
    cmd += ["--", profile.host]
    hostname = profile.host
    port = profile.port or 22
    user = profile.user or ""
    host_key_alias = ""
    proxy_jump = ""
    proxy_command = ""
    identity_files: list[str] = []
    identity_agent = ""
    identities_only = ""
    preferred_authentications = ""
    password_authentication = ""
    kbd_interactive_authentication = ""
    pubkey_authentication = ""
    known_hosts_files: list[str] = []
    global_known_hosts_files: list[str] = []
    known_hosts_command = ""
    revoked_host_keys = ""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        ident = (normalize_identity_path(profile.identity_file),) if profile.identity_file else ()
        return SSHResolvedConfig(hostname=hostname, port=port, user=user, identity_files=ident, resolved_from_ssh=False)
    if proc.returncode != 0:
        ident = (normalize_identity_path(profile.identity_file),) if profile.identity_file else ()
        return SSHResolvedConfig(hostname=hostname, port=port, user=user, identity_files=ident, resolved_from_ssh=False)
    for line in proc.stdout.splitlines():
        if len(parts := line.strip().split(None, 1)) != 2:
            continue
        k, v = parts[0].lower(), parts[1].strip()
        if k == "hostname" and v:
            hostname = v
        elif k == "port" and v.isdigit():
            port = int(v)
        elif k == "user" and v:
            user = v
        elif k == "hostkeyalias" and v:
            host_key_alias = v
        elif k == "proxyjump":
            proxy_jump = "" if v.lower() in {"", "none"} else v
        elif k == "proxycommand":
            proxy_command = "" if v.lower() in {"", "none"} else v
        elif k == "identityfile" and v:
            expanded = normalize_identity_path(v)
            if expanded and expanded not in identity_files:
                identity_files.append(expanded)
        elif k == "identityagent" and v:
            if v.lower() == "none":
                identity_agent = "none"
            elif v == "SSH_AUTH_SOCK":
                identity_agent = "SSH_AUTH_SOCK"
            else:
                identity_agent = str(Path(v).expanduser())
        elif k == "identitiesonly" and v:
            identities_only = _normalize_ssh_bool(v)
        elif k == "preferredauthentications" and v:
            preferred_authentications = ",".join(m.strip().lower() for m in v.split(",") if m.strip())
        elif k == "passwordauthentication" and v:
            password_authentication = _normalize_ssh_bool(v)
        elif k in {"kbdinteractiveauthentication", "challengeresponseauthentication"} and v:
            kbd_interactive_authentication = _normalize_ssh_bool(v)
        elif k == "pubkeyauthentication" and v:
            pubkey_authentication = _normalize_ssh_bool(v, allow_extra=("unbound", "host-bound"))
        elif k == "userknownhostsfile" and v:
            for expanded in _split_ssh_paths(v):
                if expanded not in known_hosts_files:
                    known_hosts_files.append(expanded)
        elif k == "globalknownhostsfile" and v:
            for expanded in _split_ssh_paths(v):
                if expanded not in global_known_hosts_files:
                    global_known_hosts_files.append(expanded)
        elif k == "knownhostscommand":
            known_hosts_command = "" if v.lower() in {"", "none"} else v
        elif k == "revokedhostkeys":
            revoked_host_keys = "" if v.lower() in {"", "none"} else str(Path(v).expanduser())
    return SSHResolvedConfig(
        hostname=hostname,
        port=port,
        user=user,
        host_key_alias=host_key_alias,
        proxy_jump=proxy_jump,
        proxy_command=proxy_command,
        identity_files=tuple(identity_files),
        identity_agent=identity_agent,
        identities_only=identities_only,
        preferred_authentications=preferred_authentications,
        password_authentication=password_authentication,
        kbd_interactive_authentication=kbd_interactive_authentication,
        pubkey_authentication=pubkey_authentication,
        user_known_hosts_files=tuple(known_hosts_files),
        global_known_hosts_files=tuple(global_known_hosts_files),
        known_hosts_command=known_hosts_command,
        revoked_host_keys=revoked_host_keys,
        resolved_from_ssh=True,
    )


def resolve_ssh_effective_host_port(
    profile: SSHHostProfile,
    *,
    ssh_bin: str = "ssh",
    ssh_config_path: Path | None = None,
    timeout: float = 5.0,
) -> tuple[str, int, bool]:
    resolved = resolve_ssh_effective_config(profile, ssh_bin=ssh_bin, ssh_config_path=ssh_config_path, timeout=timeout)
    return resolved.hostname, resolved.port, resolved.uses_proxy


def _key_fingerprints(key_lines: list[str], *, ssh_keygen: str = "ssh-keygen") -> list[tuple[str, str, str]]:
    del ssh_keygen
    entries: list[tuple[str, str, str]] = []
    for raw in key_lines:
        if not (line := raw.strip()) or line.startswith("#"):
            continue
        parts = line.split()
        idx = 2 if parts[0].startswith("@") else 1
        if len(parts) < idx + 2:
            continue
        key_type, key_b64 = parts[idx], parts[idx + 1]
        try:
            blob = base64.b64decode(key_b64.encode("ascii"), validate=True)
        except (ValueError, UnicodeEncodeError):
            continue
        if blob:
            digest = base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")
            entries.append((f"SHA256:{digest}", key_type, line))
    return entries


def _lookup_known_hosts_token(lookup_host: str, known_hosts: Path, *, ssh_keygen: str = "ssh-keygen") -> list[tuple[str, str, str]]:
    if not known_hosts.is_file():
        return []
    try:
        proc = subprocess.run([ssh_keygen, "-F", lookup_host, "-f", str(known_hosts)], capture_output=True, text=True, timeout=5.0, check=False)
    except (OSError, subprocess.SubprocessError):
        return []
    return _key_fingerprints(proc.stdout.splitlines(), ssh_keygen=ssh_keygen) if proc.returncode == 0 and proc.stdout.strip() else []


def _lookup_known_hosts(host: str, port: int, known_hosts: Path, *, ssh_keygen: str = "ssh-keygen") -> list[tuple[str, str, str]]:
    return _lookup_known_hosts_token(format_known_hosts_host(host, port), known_hosts, ssh_keygen=ssh_keygen)


def _rewrite_key_line_host(key_line: str, lookup_host: str) -> str:
    parts = key_line.strip().split()
    if len(parts) < 3:
        return key_line.strip()
    if parts[0].startswith("@") and len(parts) >= 4:
        return " ".join([parts[0], lookup_host, *parts[2:]])
    return " ".join([lookup_host, *parts[1:]])


def _scan_host_keys(host: str, port: int, *, ssh_keyscan: str = "ssh-keyscan", ssh_keygen: str = "ssh-keygen", timeout: float = 6.0) -> list[tuple[str, str, str]]:
    try:
        proc = subprocess.run([ssh_keyscan, "-T", str(max(2, int(timeout - 1))), "-p", str(port), "--", host], capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return []
    return _key_fingerprints(proc.stdout.splitlines(), ssh_keygen=ssh_keygen) if proc.returncode == 0 and proc.stdout.strip() else []


def _pick_preferred_key(entries: list[tuple[str, str, str]], *, preferred_fingerprint: str = "") -> tuple[str, str, str]:
    if preferred_fingerprint:
        for entry in entries:
            if entry[0] == preferred_fingerprint:
                return entry
    return min(entries, key=lambda it: _KEY_PREFERENCE.index(it[1]) if it[1] in _KEY_PREFERENCE else len(_KEY_PREFERENCE))


def _partition_known_hosts_entries(
    entries: Sequence[tuple[str, str, str]],
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Split known_hosts matches into (trusted, revoked, cert_authorities)."""
    trusted: list[tuple[str, str, str]] = []
    revoked: list[tuple[str, str, str]] = []
    cert_authorities: list[tuple[str, str, str]] = []
    for entry in entries:
        line = entry[2].lstrip()
        first = line.split(None, 1)[0].lower() if line else ""
        if first == "@revoked":
            revoked.append(entry)
        elif first == "@cert-authority":
            cert_authorities.append(entry)
        elif first.startswith("@"):
            # Unknown marker: fail closed (never treat as a plain trusted host key).
            continue
        else:
            trusted.append(entry)
    return trusted, revoked, cert_authorities


def _extract_pubkey_fields(line: str) -> tuple[str, str] | None:
    parts = line.strip().split()
    if len(parts) < 2:
        return None
    idx = 2 if parts[0].startswith("@") else 1
    if len(parts) >= idx + 2 and _SSH_KEY_TYPE_RE.fullmatch(parts[idx]):
        try:
            if base64.b64decode(parts[idx + 1].encode("ascii"), validate=True):
                return parts[idx], parts[idx + 1]
        except (ValueError, UnicodeEncodeError):
            pass
    # Plain public key format: "<key_type> <base64> [comment]"
    if _SSH_KEY_TYPE_RE.fullmatch(parts[0]):
        try:
            if base64.b64decode(parts[1].encode("ascii"), validate=True):
                return parts[0], parts[1]
        except (ValueError, UnicodeEncodeError):
            return None
    return None


def _revoked_fingerprints_from_file(
    revoked_path: Path,
    candidates: Sequence[tuple[str, str, str]],
    *,
    ssh_keygen: str = "ssh-keygen",
) -> set[str]:
    """Return candidate fingerprints revoked by an OpenSSH RevokedHostKeys file (text or binary KRL)."""
    if not revoked_path.is_file():
        raise FileNotFoundError(f"RevokedHostKeys file not found: {revoked_path}")
    data = revoked_path.read_bytes()
    if not candidates:
        return set()
    if data.startswith(b"SSHKRL\n\x00"):
        revoked: set[str] = set()
        seen: set[str] = set()
        for fp, _kt, line in candidates:
            if fp in seen:
                continue
            seen.add(fp)
            fields = _extract_pubkey_fields(line)
            if fields is None:
                continue
            kt, b64 = fields
            fd, tmp_name = tempfile.mkstemp(prefix="da-krl-", suffix=".pub")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as h:
                    h.write(f"{kt} {b64}\n")
                proc = subprocess.run(
                    [ssh_keygen, "-Q", "-f", str(revoked_path), tmp_name],
                    capture_output=True, text=True, timeout=5.0, check=False,
                )
            finally:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            if proc.returncode == 1 and "REVOKED" in (proc.stdout + proc.stderr).upper():
                revoked.add(fp)
            elif proc.returncode != 0:
                detail = (proc.stderr or proc.stdout).strip() or f"rc={proc.returncode}"
                raise ValueError(f"ssh-keygen -Q failed on KRL {revoked_path}: {detail}")
        return revoked
    # Plain text list of public keys (or known_hosts lines).
    text_fps: set[str] = set()
    for raw in data.decode("utf-8", "replace").splitlines():
        if not (ln := raw.strip()) or ln.startswith("#"):
            continue
        fields = _extract_pubkey_fields(ln)
        if fields is None:
            continue
        blob = base64.b64decode(fields[1].encode("ascii"), validate=True)
        digest = base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")
        text_fps.add(f"SHA256:{digest}")
    return {fp for fp, _, _ in candidates if fp in text_fps}


def _collect_known_hosts_paths(
    known_hosts: Path | None,
    resolved_config: SSHResolvedConfig | None = None,
) -> list[Path]:
    if known_hosts is not None:
        return [known_hosts.expanduser()]
    if resolved_config is not None and resolved_config.resolved_from_ssh:
        paths: list[Path] = []
        for raw in (*resolved_config.user_known_hosts_files, *resolved_config.global_known_hosts_files):
            p = Path(raw).expanduser()
            if p not in paths:
                paths.append(p)
        if paths:
            return paths
    return [_DEFAULT_KNOWN_HOSTS]


def _lookup_known_hosts_entries(
    host: str,
    port: int,
    *,
    known_hosts: Path | None = None,
    host_key_alias: str = "",
    resolved_config: SSHResolvedConfig | None = None,
    ssh_keygen: str = "ssh-keygen",
) -> list[tuple[str, str, str]]:
    alias = host_key_alias.strip()
    seen: set[tuple[str, str, str]] = set()
    collected: list[tuple[str, str, str]] = []
    for path in _collect_known_hosts_paths(known_hosts, resolved_config):
        entries = (
            _lookup_known_hosts_token(alias, path, ssh_keygen=ssh_keygen)
            if alias
            else _lookup_known_hosts(host, port, path)
        )
        for item in entries:
            if item not in seen:
                seen.add(item)
                collected.append(item)
    return collected


def check_known_host(
    host: str,
    port: int = 22,
    *,
    uses_proxy: bool = False,
    known_hosts: Path | None = None,
    timeout: float = 6.0,
    host_key_alias: str = "",
    expected_fingerprint: str = "",
    resolved_config: SSHResolvedConfig | None = None,
) -> KnownHostStatus:
    alias = host_key_alias.strip()
    lookup = alias if alias else format_known_hosts_host(host, port)
    if resolved_config is not None and resolved_config.known_hosts_command:
        return KnownHostStatus(
            "error", host, port,
            error=(
                f"SSH KnownHostsCommand ({resolved_config.known_hosts_command!r}) is not supported; "
                "use static known_hosts for host key verification and credential binding."
            ),
            lookup_host=lookup, resolved_config=resolved_config,
        )
    raw_known = _lookup_known_hosts_entries(
        host, port, known_hosts=known_hosts, host_key_alias=alias, resolved_config=resolved_config,
    )
    trusted_known, revoked_known, ca_known = _partition_known_hosts_entries(raw_known)
    revoked_fps = {fp for fp, _, _ in revoked_known}
    revoked_lines = tuple(ln for _, _, ln in revoked_known)

    scanned: list[tuple[str, str, str]] = []
    if not (uses_proxy and (trusted_known or revoked_known or ca_known)):
        scanned = _scan_host_keys(host, port, timeout=timeout)

    if resolved_config is not None and resolved_config.revoked_host_keys:
        try:
            revoked_fps |= _revoked_fingerprints_from_file(
                Path(resolved_config.revoked_host_keys),
                [*trusted_known, *scanned],
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return KnownHostStatus(
                "error", host, port,
                error=f"Could not verify SSH RevokedHostKeys ({resolved_config.revoked_host_keys}): {exc}",
                lookup_host=lookup, resolved_config=resolved_config, revoked_lines=revoked_lines,
            )

    trusted_known = [it for it in trusted_known if it[0] not in revoked_fps]
    known_fps = {fp for fp, _, _ in trusted_known}

    if expected_fingerprint and expected_fingerprint in revoked_fps:
        return KnownHostStatus(
            "changed", host, port, expected_fingerprint,
            expected_fingerprints=tuple(sorted(known_fps)),
            error=f"HOST KEY REVOKED for {lookup} ({expected_fingerprint}). Refusing connection.",
            lookup_host=lookup, resolved_config=resolved_config, revoked_lines=revoked_lines,
        )

    if scanned:
        revoked_scanned = [it for it in scanned if it[0] in revoked_fps]
        clean_scanned = [it for it in scanned if it[0] not in revoked_fps]
        clean_scanned_fps = {fp for fp, _, _ in clean_scanned}
        matched_known = [it for it in trusted_known if it[0] in clean_scanned_fps]
        if revoked_scanned and not matched_known:
            rfp, rkt, rline = revoked_scanned[0]
            return KnownHostStatus(
                "changed", host, port, rfp, rkt, rline,
                expected_fingerprints=tuple(sorted(known_fps)),
                error=f"HOST KEY REVOKED for {lookup}! Presented revoked key {rfp}. Refusing connection.",
                lookup_host=lookup, resolved_config=resolved_config, revoked_lines=revoked_lines,
            )
        if not trusted_known and ca_known:
            return KnownHostStatus(
                "error", host, port,
                error=(
                    f"Host {lookup} uses @cert-authority in known_hosts; "
                    "SSH host certificate authentication is not supported for managed credential pinning."
                ),
                lookup_host=lookup, resolved_config=resolved_config, revoked_lines=revoked_lines,
            )
        if trusted_known:
            if matched_known:
                fp, kt, line = _pick_preferred_key(matched_known, preferred_fingerprint=expected_fingerprint)
                return KnownHostStatus(
                    "trusted", host, port, fp, kt, line,
                    matched_entries=tuple(matched_known), lookup_host=lookup,
                    resolved_config=resolved_config, revoked_lines=revoked_lines,
                )
            fp, kt, line = _pick_preferred_key(clean_scanned)
            if alias:
                line = _rewrite_key_line_host(line, alias)
            expected = tuple(sorted(known_fps))
            return KnownHostStatus(
                "changed", host, port, fp, kt, line, expected_fingerprints=expected,
                error=f"HOST KEY CHANGED for {lookup}! Presented {fp}, expected {', '.join(expected)}. Refusing connection to prevent MITM.",
                lookup_host=lookup, resolved_config=resolved_config, revoked_lines=revoked_lines,
            )
        fp, kt, line = _pick_preferred_key(clean_scanned)
        if alias:
            line = _rewrite_key_line_host(line, alias)
        return KnownHostStatus(
            "unknown", host, port, fp, kt, line,
            lookup_host=lookup, resolved_config=resolved_config, revoked_lines=revoked_lines,
        )

    if trusted_known:
        fp, kt, line = _pick_preferred_key(trusted_known, preferred_fingerprint=expected_fingerprint)
        return KnownHostStatus(
            "trusted", host, port, fp, kt, line,
            matched_entries=tuple(trusted_known), lookup_host=lookup,
            resolved_config=resolved_config, revoked_lines=revoked_lines,
        )
    if revoked_known or revoked_fps:
        return KnownHostStatus(
            "changed", host, port,
            error=f"HOST KEY REVOKED for {lookup}. Refusing connection.",
            lookup_host=lookup, resolved_config=resolved_config, revoked_lines=revoked_lines,
        )
    if ca_known:
        return KnownHostStatus(
            "error", host, port,
            error=(
                f"Host {lookup} uses @cert-authority in known_hosts; "
                "SSH host certificate authentication is not supported for managed credential pinning."
            ),
            lookup_host=lookup, resolved_config=resolved_config, revoked_lines=revoked_lines,
        )
    hint = " (host uses ProxyJump/ProxyCommand; connect once in your terminal to record its host key)" if uses_proxy else ""
    return KnownHostStatus(
        "error", host, port,
        error=f"Could not scan SSH host key for {host}:{port}{hint}",
        lookup_host=lookup, resolved_config=resolved_config, revoked_lines=revoked_lines,
    )


def trust_known_host(key_line: str, *, known_hosts: Path | None = None) -> Path:
    normalized = " ".join(key_line.strip().split())
    if not normalized or "\n" in key_line or "\r" in key_line or len(normalized.split()) < 3:
        raise ValueError("Invalid SSH known_hosts key entry")
    kh = (known_hosts or _DEFAULT_KNOWN_HOSTS).expanduser()
    if os.fspath(kh) == "/dev/null":
        raise ValueError("Refusing to write host key to /dev/null")
    ssh_dir = kh.parent
    dir_fd = open_private_dir(ssh_dir, mode=0o700, create=True)
    try:
        fd = os.open(
            kh.name,
            os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
            0o600,
            dir_fd=dir_fd,
        )
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OSError(f"Refusing non-regular known_hosts: {kh}")
            handle = os.fdopen(fd, "r+", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            os.fchmod(handle.fileno(), 0o600)
            existing = handle.read()
            if normalized not in existing.splitlines():
                if existing and not existing.endswith("\n"):
                    handle.write("\n")
                handle.write(normalized + "\n")
                handle.flush()
                os.fsync(handle.fileno())
    finally:
        os.close(dir_fd)
    return kh
