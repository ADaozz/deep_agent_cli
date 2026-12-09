"""Zero-leak OpenSSH SSH_ASKPASS socket helper and strict known_hosts TOFU verification."""

from __future__ import annotations

import atexit
import base64
from collections.abc import Callable
from dataclasses import dataclass
import fcntl
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import threading
from typing import Literal
import weakref

from agent.core.io_atomic import ensure_private_runtime_dir, make_private_runtime_subdir
from agent.ssh.config import SSHHostProfile

KnownHostState = Literal["trusted", "unknown", "changed", "error"]
AskPassPromptKind = Literal["password", "passphrase", "keyboard_interactive", "host_confirm", "unknown"]
_DEFAULT_KNOWN_HOSTS = Path.home() / ".ssh" / "known_hosts"
_KEY_PREFERENCE = ("ssh-ed25519", "ecdsa-sha2-nistp256", "ecdsa-sha2-nistp384", "ecdsa-sha2-nistp521", "ssh-rsa")
_MAX_ASKPASS_SOCK_BYTES = 100

_PASSPHRASE_KEY_SINGLE_RE = re.compile(r"(?i)enter passphrase for key\s+'([^']+)'")
_PASSPHRASE_KEY_DOUBLE_RE = re.compile(r'(?i)enter passphrase for key\s+"([^"]+)"')
_PASSPHRASE_GENERIC_RE = re.compile(r"(?i)\benter passphrase for\b")
_KBDINT_PREFIX_RE = re.compile(r"^\([^()\n]+@[^()\n]+\)\s+")
_KBDINT_TOKENS_RE = re.compile(
    r"(?i)(verification\s+code|one[- ]time|\botp\b|passcode|token\s+code|"
    r"authenticator|security\s+key|enter\s+pin|\b2fa\b|\bmfa\b|\bduo\b|"
    r"challenge|keyboard[- ]interactive)"
)
_PASSWORD_USER_HOST_RE = re.compile(r"(?i)^[^\s:()]+@[^\s:()]+'s password:\s*$")
_PASSWORD_PLAIN_RE = re.compile(r"(?i)^password(?:\s+for\s+[^\n:]+)?:\s*$")

_ASKPASS_HELPER_TEMPLATE = """#!/bin/sh
exec {python_quoted} -I -c '
import json, os, socket, sys
sock_path = os.environ.get("DEEP_AGENT_ASKPASS_SOCK", "")
token = os.environ.get("DEEP_AGENT_ASKPASS_TOKEN", "")
prompt = sys.argv[1] if len(sys.argv) > 1 else ""
if not sock_path or not token: sys.exit(1)
client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
try:
    client.settimeout(120.0); client.connect(sock_path)
    payload = json.dumps({{"token": token, "prompt": prompt}}, separators=(",", ":")).encode("utf-8") + b"\\n"
    client.sendall(payload); client.shutdown(socket.SHUT_WR)
    chunks = []
    while (c := client.recv(4096)): chunks.append(c)
    data = b"".join(chunks)
    if not data or data[:1] != b"1": sys.exit(1)
    sys.stdout.buffer.write(data[1:]); sys.stdout.buffer.flush(); sys.exit(0)
except Exception: sys.exit(1)
finally: client.close()
' "$@"
"""


@dataclass(frozen=True)
class AskPassPromptInfo:
    kind: AskPassPromptKind
    raw_prompt: str
    key_path: str = ""


def classify_askpass_prompt(prompt: str) -> AskPassPromptInfo:
    """Strictly classify OpenSSH SSH_ASKPASS prompts before deciding credential eligibility."""
    text = (prompt or "").strip()
    if not text:
        return AskPassPromptInfo("unknown", text)
    low = text.lower()
    if any(tok in low for tok in (
        "are you sure you want to continue connecting",
        "authenticity of host",
        "(yes/no",
        "please type 'yes', 'no'",
    )):
        return AskPassPromptInfo("host_confirm", text)
    if (m := _PASSPHRASE_KEY_SINGLE_RE.search(text)) is not None:
        return AskPassPromptInfo("passphrase", text, key_path=m.group(1).strip())
    if (m := _PASSPHRASE_KEY_DOUBLE_RE.search(text)) is not None:
        return AskPassPromptInfo("passphrase", text, key_path=m.group(1).strip())
    if _PASSPHRASE_GENERIC_RE.search(text):
        return AskPassPromptInfo("passphrase", text)
    if _KBDINT_PREFIX_RE.match(text) or _KBDINT_TOKENS_RE.search(text):
        return AskPassPromptInfo("keyboard_interactive", text)
    if _PASSWORD_USER_HOST_RE.match(text) or _PASSWORD_PLAIN_RE.match(text):
        return AskPassPromptInfo("password", text)
    return AskPassPromptInfo("unknown", text)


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
    user_known_hosts_files: tuple[str, ...] = ()
    resolved_from_ssh: bool = False

    @property
    def uses_proxy(self) -> bool:
        return bool(self.proxy_jump or self.proxy_command)

    @property
    def known_hosts_lookup_host(self) -> str:
        # OpenSSH 9.6 looks up HostKeyAlias verbatim (without [alias]:port), and
        # falls back to [hostname]:port (for non-22) or hostname otherwise.
        return self.host_key_alias if self.host_key_alias else format_known_hosts_host(self.hostname, self.port)

    def config_fingerprint(self) -> str:
        payload = {
            "hostname": self.hostname,
            "port": self.port,
            "user": self.user,
            "host_key_alias": self.host_key_alias,
            "proxy_jump": self.proxy_jump,
            "proxy_command": self.proxy_command,
            "identity_files": list(self.identity_files),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

    def identity_fingerprint(self, host_key_fingerprint: str = "") -> str:
        payload = {
            "hostname": self.hostname,
            "port": self.port,
            "user": self.user,
            "host_key_alias": self.host_key_alias,
            "proxy_jump": self.proxy_jump,
            "proxy_command": self.proxy_command,
            "identity_files": list(self.identity_files),
            "host_key_fingerprint": host_key_fingerprint.strip(),
        }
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
    known_hosts_files: list[str] = []
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        ident = (str(Path(profile.identity_file).expanduser()),) if profile.identity_file else ()
        return SSHResolvedConfig(hostname=hostname, port=port, user=user, identity_files=ident, resolved_from_ssh=False)
    if proc.returncode != 0:
        ident = (str(Path(profile.identity_file).expanduser()),) if profile.identity_file else ()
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
            expanded = str(Path(v).expanduser())
            if expanded not in identity_files:
                identity_files.append(expanded)
        elif k == "userknownhostsfile" and v:
            for tok in v.split():
                if tok.lower() != "none":
                    expanded = str(Path(tok).expanduser())
                    if expanded not in known_hosts_files:
                        known_hosts_files.append(expanded)
    return SSHResolvedConfig(
        hostname=hostname,
        port=port,
        user=user,
        host_key_alias=host_key_alias,
        proxy_jump=proxy_jump,
        proxy_command=proxy_command,
        identity_files=tuple(identity_files),
        user_known_hosts_files=tuple(known_hosts_files),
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
    kh = (known_hosts or _DEFAULT_KNOWN_HOSTS).expanduser()
    alias = host_key_alias.strip()
    lookup = alias if alias else format_known_hosts_host(host, port)
    known = _lookup_known_hosts_token(lookup, kh) if alias else _lookup_known_hosts(host, port, kh)
    known_fps = {fp for fp, _, _ in known}
    if uses_proxy and known:
        fp, kt, line = _pick_preferred_key(known, preferred_fingerprint=expected_fingerprint)
        return KnownHostStatus(
            "trusted", host, port, fp, kt, line,
            matched_entries=tuple(known), lookup_host=lookup, resolved_config=resolved_config,
        )
    if not (scanned := _scan_host_keys(host, port, timeout=timeout)):
        if known:
            fp, kt, line = _pick_preferred_key(known, preferred_fingerprint=expected_fingerprint)
            return KnownHostStatus(
                "trusted", host, port, fp, kt, line,
                matched_entries=tuple(known), lookup_host=lookup, resolved_config=resolved_config,
            )
        hint = " (host uses ProxyJump/ProxyCommand; connect once in your terminal to record its host key)" if uses_proxy else ""
        return KnownHostStatus(
            "error", host, port,
            error=f"Could not scan SSH host key for {host}:{port}{hint}",
            lookup_host=lookup, resolved_config=resolved_config,
        )
    if known:
        scanned_fps = {fp for fp, _, _ in scanned}
        if (matched_known := [it for it in known if it[0] in scanned_fps]):
            fp, kt, line = _pick_preferred_key(matched_known, preferred_fingerprint=expected_fingerprint)
            return KnownHostStatus(
                "trusted", host, port, fp, kt, line,
                matched_entries=tuple(matched_known), lookup_host=lookup, resolved_config=resolved_config,
            )
        fp, kt, line = _pick_preferred_key(scanned)
        if alias:
            line = _rewrite_key_line_host(line, alias)
        expected = tuple(sorted(known_fps))
        return KnownHostStatus(
            "changed", host, port, fp, kt, line, expected_fingerprints=expected,
            error=f"HOST KEY CHANGED for {lookup}! Presented {fp}, expected {', '.join(expected)}. Refusing connection to prevent MITM.",
            lookup_host=lookup, resolved_config=resolved_config,
        )
    fp, kt, line = _pick_preferred_key(scanned)
    if alias:
        line = _rewrite_key_line_host(line, alias)
    return KnownHostStatus(
        "unknown", host, port, fp, kt, line,
        lookup_host=lookup, resolved_config=resolved_config,
    )


def trust_known_host(key_line: str, *, known_hosts: Path | None = None) -> Path:
    normalized = " ".join(key_line.strip().split())
    if not normalized or "\n" in key_line or "\r" in key_line or len(normalized.split()) < 3:
        raise ValueError("Invalid SSH known_hosts key entry")
    kh = (known_hosts or _DEFAULT_KNOWN_HOSTS).expanduser()
    ssh_dir = kh.parent
    if ssh_dir.exists() and ssh_dir.is_symlink():
        raise OSError(f"Refusing symlinked SSH directory: {ssh_dir}")
    ssh_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(ssh_dir, 0o700)
    if kh.exists() and kh.is_symlink():
        raise OSError(f"Refusing symlinked known_hosts: {kh}")
    fd = os.open(kh, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "r+", encoding="utf-8") as h:
        fcntl.flock(h, fcntl.LOCK_EX)
        os.fchmod(h.fileno(), 0o600)
        existing = h.read()
        if normalized not in existing.splitlines():
            if existing and not existing.endswith("\n"):
                h.write("\n")
            h.write(normalized + "\n")
            h.flush()
            os.fsync(h.fileno())
    return kh


def _read_proc_ppid(pid: int) -> int | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    idx = raw.rfind(")")
    if idx < 0:
        return None
    parts = raw[idx + 1 :].split()
    if len(parts) < 2:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def _is_descendant_of(pid: int, ancestor_pid: int, *, max_depth: int = 16) -> bool:
    if pid <= 0 or ancestor_pid <= 0:
        return False
    cur = pid
    seen: set[int] = set()
    for _ in range(max_depth + 1):
        if cur == ancestor_pid:
            return True
        if cur <= 1 or cur in seen:
            return False
        seen.add(cur)
        parent = _read_proc_ppid(cur)
        if parent is None:
            return False
        cur = parent
    return False


def _same_linux_namespaces(peer_pid: int) -> bool:
    self_pid_ns = Path("/proc/self/ns/pid")
    self_mnt_ns = Path("/proc/self/ns/mnt")
    if not self_pid_ns.exists() or not self_mnt_ns.exists():
        return not sys.platform.startswith("linux")
    try:
        return (
            os.readlink(f"/proc/{peer_pid}/ns/pid") == os.readlink(self_pid_ns)
            and os.readlink(f"/proc/{peer_pid}/ns/mnt") == os.readlink(self_mnt_ns)
        )
    except OSError:
        return False


def _verify_peer_uid(conn: socket.socket) -> bool:
    if (so_peercred := getattr(socket, "SO_PEERCRED", None)) is None:
        return not sys.platform.startswith("linux")
    try:
        peer_pid, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, so_peercred, struct.calcsize("3i")))
    except OSError:
        return False
    if uid != os.getuid() or peer_pid <= 0:
        return False
    if not _same_linux_namespaces(peer_pid):
        return False
    if Path("/proc/self/stat").exists() and not _is_descendant_of(peer_pid, os.getpid()):
        return False
    return True


_ACTIVE_ASKPASS_SESSIONS: weakref.WeakSet[AskPassSession] = weakref.WeakSet()


@atexit.register
def _cleanup_active_askpass_sessions() -> None:
    for session in list(_ACTIVE_ASKPASS_SESSIONS):
        try:
            session.__exit__(None, None, None)
        except Exception:  # noqa: BLE001
            pass


class AskPassSession:
    """Short-lived host-private Unix-socket SSH_ASKPASS server; never exposes secrets in argv or disk."""

    def __init__(
        self,
        handler: Callable[[str], str | None],
        *,
        max_prompts: int = 3,
        runtime_dir: Path | None = None,
        config_dir: Path | None = None,
    ) -> None:
        self._handler = handler
        self._max_prompts = max(1, int(max_prompts))
        self._runtime_dir = runtime_dir
        self._config_dir = config_dir
        self._token = secrets.token_hex(32)
        self._dir: Path | None = None
        self._sock_path: Path | None = None
        self._helper_path: Path | None = None
        self._server: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.prompt_count = 0
        self.prompts_seen: list[str] = []

    def __enter__(self) -> AskPassSession:
        rt_dir = self._runtime_dir if self._runtime_dir is not None else ensure_private_runtime_dir(self._config_dir)
        temp_dir = make_private_runtime_subdir(rt_dir, "ap-")
        try:
            self._dir, self._sock_path, self._helper_path = temp_dir, temp_dir / "s", temp_dir / "ask.sh"
            if len(os.fsencode(self._sock_path)) > _MAX_ASKPASS_SOCK_BYTES:
                raise OSError(f"AskPass Unix socket path exceeds safe AF_UNIX length: {self._sock_path}")
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                server.bind(str(self._sock_path))
                os.chmod(self._sock_path, 0o600)
                server.listen(4)
                server.settimeout(0.2)
            except BaseException:
                server.close()
                raise
            self._server = server
            script = _ASKPASS_HELPER_TEMPLATE.format(python_quoted=shlex.quote(sys.executable))
            fd = os.open(
                self._helper_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | os.O_CLOEXEC,
                0o700,
            )
            try:
                handle = os.fdopen(fd, "w", encoding="utf-8")
            except BaseException:
                os.close(fd)
                raise
            with handle:
                handle.write(script)
            self._thread = threading.Thread(target=self._serve, name="deep-agent-askpass", daemon=True)
            self._thread.start()
            _ACTIVE_ASKPASS_SESSIONS.add(self)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
            self._server = None
        if self._thread is not None:
            if self._thread is not threading.current_thread():
                self._thread.join(timeout=2.0)
            self._thread = None
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None
        self._sock_path = self._helper_path = None
        self._token = ""

    def env_overlay(self) -> dict[str, str]:
        if self._helper_path is None or self._sock_path is None or not self._token:
            raise RuntimeError("AskPassSession must be entered before requesting env_overlay")
        return {
            "SSH_ASKPASS": str(self._helper_path),
            "SSH_ASKPASS_REQUIRE": "force",
            "DISPLAY": "deep-agent:0",
            "DEEP_AGENT_ASKPASS_SOCK": str(self._sock_path),
            "DEEP_AGENT_ASKPASS_TOKEN": self._token,
        }

    def _serve(self) -> None:
        if (server := self._server) is None:
            return
        while not self._stop.is_set():
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                if not _verify_peer_uid(conn):
                    try:
                        conn.sendall(b"0")
                    except OSError:
                        pass
                    continue
                try:
                    conn.settimeout(5.0)
                    raw = b""
                    while b"\n" not in raw and len(raw) < 8192 and (chunk := conn.recv(1024)):
                        raw += chunk
                    if not raw or b"\n" not in raw:
                        conn.sendall(b"0")
                        continue
                    msg = json.loads(raw.split(b"\n", 1)[0].decode("utf-8", "strict"))
                    if not isinstance(msg, dict):
                        conn.sendall(b"0")
                        continue
                    peer_token = msg.get("token")
                    raw_prompt = msg.get("prompt")
                    if (
                        not isinstance(peer_token, str)
                        or not isinstance(raw_prompt, str)
                        or not self._token
                        or not hmac.compare_digest(peer_token, self._token)
                    ):
                        conn.sendall(b"0")
                        continue
                    prompt = raw_prompt.strip()
                    self.prompts_seen.append(prompt)
                    self.prompt_count += 1
                    secret = None if self.prompt_count > self._max_prompts else self._handler(prompt)
                    conn.sendall(b"0" if secret is None else (b"1" + secret.encode("utf-8")))
                except Exception:  # noqa: BLE001
                    try:
                        conn.sendall(b"0")
                    except OSError:
                        pass
