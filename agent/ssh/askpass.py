"""Zero-leak OpenSSH SSH_ASKPASS socket helper and strict known_hosts TOFU verification."""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass
import fcntl
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
from typing import Literal

from agent.ssh.config import SSHHostProfile


KnownHostState = Literal["trusted", "unknown", "changed", "error"]

_DEFAULT_KNOWN_HOSTS = Path.home() / ".ssh" / "known_hosts"
_KEY_PREFERENCE = ("ssh-ed25519", "ecdsa-sha2-nistp256", "ecdsa-sha2-nistp384", "ecdsa-sha2-nistp521", "ssh-rsa")

_ASKPASS_HELPER_TEMPLATE = """#!/bin/sh
exec {python_quoted} -I -c '
import os, socket, sys
sock_path = os.environ.get("DEEP_AGENT_ASKPASS_SOCK", "")
prompt = sys.argv[1] if len(sys.argv) > 1 else ""
if not sock_path:
    sys.exit(1)
client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
try:
    client.settimeout(120.0)
    client.connect(sock_path)
    client.sendall(prompt.encode("utf-8", "replace") + b"\\n")
    client.shutdown(socket.SHUT_WR)
    chunks = []
    while True:
        chunk = client.recv(4096)
        if not chunk:
            break
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data or data[:1] != b"1":
        sys.exit(1)
    sys.stdout.buffer.write(data[1:])
    sys.stdout.buffer.flush()
    sys.exit(0)
except Exception:
    sys.exit(1)
finally:
    client.close()
' "$@"
"""


@dataclass(frozen=True)
class KnownHostStatus:
    """Result of verifying a remote SSH host key against known_hosts."""

    status: KnownHostState
    host: str
    port: int
    fingerprint: str = ""
    key_type: str = ""
    key_line: str = ""
    expected_fingerprints: tuple[str, ...] = ()
    error: str = ""


def format_known_hosts_host(host: str, port: int) -> str:
    return f"[{host}]:{port}" if port != 22 else host


def resolve_ssh_effective_host_port(
    profile: SSHHostProfile,
    *,
    ssh_bin: str = "ssh",
    timeout: float = 5.0,
) -> tuple[str, int, bool]:
    """Resolve effective (hostname, port, uses_proxy) via local `ssh -G` (no network)."""
    cmd = [ssh_bin, "-G"]
    if profile.port is not None:
        cmd += ["-p", str(profile.port)]
    if profile.user is not None:
        cmd += ["-l", profile.user]
    if profile.identity_file:
        cmd += ["-i", str(Path(profile.identity_file).expanduser())]
    cmd += ["--", profile.host]
    host = profile.host
    port = profile.port or 22
    uses_proxy = False
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return host, port, False
    if completed.returncode != 0:
        return host, port, False
    for line in completed.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        key, val = parts[0].lower(), parts[1].strip()
        if key == "hostname" and val:
            host = val
        elif key == "port" and val.isdigit():
            port = int(val)
        elif key in {"proxyjump", "proxycommand"} and val.lower() not in {"", "none"}:
            uses_proxy = True
    return host, port, uses_proxy


def _key_fingerprints(key_lines: list[str], *, ssh_keygen: str = "ssh-keygen") -> list[tuple[str, str, str]]:
    """Return list of (SHA256 fingerprint, key_type, normalized_line) in pure Python (no subprocess per key)."""
    del ssh_keygen
    entries: list[tuple[str, str, str]] = []
    for raw in key_lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0].startswith("@"):
            if len(parts) < 4:
                continue
            key_type, key_b64 = parts[2], parts[3]
        else:
            if len(parts) < 3:
                continue
            key_type, key_b64 = parts[1], parts[2]
        try:
            blob = base64.b64decode(key_b64.encode("ascii"), validate=True)
        except (ValueError, UnicodeEncodeError):
            continue
        if not blob:
            continue
        digest = base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")
        entries.append((f"SHA256:{digest}", key_type, line))
    return entries


def _lookup_known_hosts(host: str, port: int, known_hosts: Path, *, ssh_keygen: str = "ssh-keygen") -> list[tuple[str, str, str]]:
    if not known_hosts.is_file():
        return []
    host_spec = format_known_hosts_host(host, port)
    try:
        proc = subprocess.run(
            [ssh_keygen, "-F", host_spec, "-f", str(known_hosts)],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    return _key_fingerprints(proc.stdout.splitlines(), ssh_keygen=ssh_keygen)


def _scan_host_keys(
    host: str,
    port: int,
    *,
    ssh_keyscan: str = "ssh-keyscan",
    ssh_keygen: str = "ssh-keygen",
    timeout: float = 6.0,
) -> list[tuple[str, str, str]]:
    try:
        proc = subprocess.run(
            [ssh_keyscan, "-T", str(max(2, int(timeout - 1))), "-p", str(port), "--", host],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    return _key_fingerprints(proc.stdout.splitlines(), ssh_keygen=ssh_keygen)


def _pick_preferred_key(entries: list[tuple[str, str, str]]) -> tuple[str, str, str]:
    def rank(item: tuple[str, str, str]) -> int:
        try:
            return _KEY_PREFERENCE.index(item[1])
        except ValueError:
            return len(_KEY_PREFERENCE)
    return min(entries, key=rank)


def check_known_host(
    host: str,
    port: int = 22,
    *,
    uses_proxy: bool = False,
    known_hosts: Path | None = None,
    timeout: float = 6.0,
) -> KnownHostStatus:
    """Verify remote host key against known_hosts. Changed keys are always hard-rejected."""
    kh = (known_hosts or _DEFAULT_KNOWN_HOSTS).expanduser()
    known = _lookup_known_hosts(host, port, kh)
    known_fps = {fp for fp, _, _ in known}

    # For proxied targets where host is unreachable directly from local network,
    # rely on OpenSSH StrictHostKeyChecking=yes when known_hosts already trusts it.
    if uses_proxy and known:
        fp, key_type, line = _pick_preferred_key(known)
        return KnownHostStatus(
            status="trusted", host=host, port=port,
            fingerprint=fp, key_type=key_type, key_line=line,
        )

    scanned = _scan_host_keys(host, port, timeout=timeout)
    if not scanned:
        if known:
            fp, key_type, line = _pick_preferred_key(known)
            return KnownHostStatus(
                status="trusted", host=host, port=port,
                fingerprint=fp, key_type=key_type, key_line=line,
            )
        hint = (
            " (host uses ProxyJump/ProxyCommand; connect once in your terminal to record its host key)"
            if uses_proxy else ""
        )
        return KnownHostStatus(
            status="error",
            host=host,
            port=port,
            error=f"Could not scan SSH host key for {host}:{port}{hint}",
        )

    scanned_fps = {fp for fp, _, _ in scanned}
    if known:
        matched = [item for item in scanned if item[0] in known_fps]
        if matched:
            fp, key_type, line = _pick_preferred_key(matched)
            return KnownHostStatus(
                status="trusted", host=host, port=port,
                fingerprint=fp, key_type=key_type, key_line=line,
            )
        fp, key_type, line = _pick_preferred_key(scanned)
        return KnownHostStatus(
            status="changed",
            host=host,
            port=port,
            fingerprint=fp,
            key_type=key_type,
            key_line=line,
            expected_fingerprints=tuple(sorted(known_fps)),
            error=(
                f"HOST KEY CHANGED for {format_known_hosts_host(host, port)}! "
                f"Presented {fp}, expected {', '.join(sorted(known_fps))}. "
                "Refusing connection to prevent MITM."
            ),
        )

    fp, key_type, line = _pick_preferred_key(scanned)
    return KnownHostStatus(
        status="unknown",
        host=host,
        port=port,
        fingerprint=fp,
        key_type=key_type,
        key_line=line,
    )


def trust_known_host(key_line: str, *, known_hosts: Path | None = None) -> Path:
    """Append a user-approved host key entry to ~/.ssh/known_hosts safely (0600, no symlinks)."""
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
    with os.fdopen(fd, "r+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        os.fchmod(handle.fileno(), 0o600)
        existing = handle.read()
        if normalized not in existing.splitlines():
            if existing and not existing.endswith("\n"):
                handle.write("\n")
            handle.write(normalized + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    return kh


def _verify_peer_uid(conn: socket.socket) -> bool:
    """Verify the connecting Unix socket peer belongs to the current UID (Linux SO_PEERCRED)."""
    so_peercred = getattr(socket, "SO_PEERCRED", None)
    if so_peercred is None:
        return True
    try:
        creds = conn.getsockopt(socket.SOL_SOCKET, so_peercred, struct.calcsize("3i"))
        _pid, uid, _gid = struct.unpack("3i", creds)
        return uid == os.getuid()
    except OSError:
        return False


class AskPassSession:
    """Short-lived 0700 Unix-socket SSH_ASKPASS server; never exposes secrets in argv or disk."""

    def __init__(self, handler: Callable[[str], str | None], *, max_prompts: int = 3) -> None:
        self._handler = handler
        self._max_prompts = max(1, int(max_prompts))
        self._dir: Path | None = None
        self._sock_path: Path | None = None
        self._helper_path: Path | None = None
        self._server: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.prompt_count = 0
        self.prompts_seen: list[str] = []

    def __enter__(self) -> "AskPassSession":
        # Always allocate under /tmp so AF_UNIX socket path stays well below the 104-byte limit.
        temp_dir = Path(tempfile.mkdtemp(prefix="da-ap-", dir="/tmp"))
        try:
            os.chmod(temp_dir, 0o700)
            self._dir = temp_dir
            self._sock_path = temp_dir / "s"
            self._helper_path = temp_dir / "ask.sh"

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
            fd = os.open(self._helper_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o700)
            try:
                handle = os.fdopen(fd, "w", encoding="utf-8")
            except BaseException:
                os.close(fd)
                raise
            with handle:
                handle.write(script)

            self._thread = threading.Thread(target=self._serve, name="deep-agent-askpass", daemon=True)
            self._thread.start()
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
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None
        self._sock_path = None
        self._helper_path = None

    def env_overlay(self) -> dict[str, str]:
        if self._helper_path is None or self._sock_path is None:
            raise RuntimeError("AskPassSession must be entered before requesting env_overlay")
        return {
            "SSH_ASKPASS": str(self._helper_path),
            "SSH_ASKPASS_REQUIRE": "force",
            "DISPLAY": "deep-agent:0",
            "DEEP_AGENT_ASKPASS_SOCK": str(self._sock_path),
        }

    def _serve(self) -> None:
        server = self._server
        if server is None:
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
                    while b"\n" not in raw and len(raw) < 4096:
                        chunk = conn.recv(1024)
                        if not chunk:
                            break
                        raw += chunk
                    prompt = raw.split(b"\n", 1)[0].decode("utf-8", "replace").strip()
                    self.prompts_seen.append(prompt)
                    self.prompt_count += 1
                    if self.prompt_count > self._max_prompts:
                        secret = None
                    else:
                        secret = self._handler(prompt)
                    if secret is None:
                        conn.sendall(b"0")
                    else:
                        conn.sendall(b"1" + secret.encode("utf-8"))
                except Exception:  # noqa: BLE001
                    try:
                        conn.sendall(b"0")
                    except OSError:
                        pass
