"""Zero-leak host-private OpenSSH SSH_ASKPASS Unix-socket helper and prompt classifier."""

from __future__ import annotations

import atexit
from collections.abc import Callable
from dataclasses import dataclass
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
import sys
import threading
from typing import Literal
import weakref

from agent.core.io_atomic import ensure_private_runtime_dir, make_private_runtime_subdir

AskPassPromptKind = Literal["password", "passphrase", "keyboard_interactive", "host_confirm", "unknown"]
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
_PASSWORD_USER_HOST_RE = re.compile(
    r"(?i)^[^\s:()]+@(?:[^\s:()]+|\[[0-9a-f:.%]+\]|[0-9a-f:.]+)'s password:\s*$"
)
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
        peer_pid, uid, _ = struct.unpack("iII", conn.getsockopt(socket.SOL_SOCKET, so_peercred, struct.calcsize("iII")))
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
        self._lock = threading.Lock()
        self.prompt_count = 0
        self.prompts_seen: list[str] = []

    def revoke(self) -> None:
        with self._lock:
            self._token = ""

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
        self.revoke()

    def env_overlay(self) -> dict[str, str]:
        with self._lock:
            token = self._token
        if self._helper_path is None or self._sock_path is None or not token:
            raise RuntimeError("AskPassSession must be entered before requesting env_overlay")
        return {
            "SSH_ASKPASS": str(self._helper_path),
            "SSH_ASKPASS_REQUIRE": "force",
            "DISPLAY": "deep-agent:0",
            "DEEP_AGENT_ASKPASS_SOCK": str(self._sock_path),
            "DEEP_AGENT_ASKPASS_TOKEN": token,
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
                    with self._lock:
                        active_token = self._token
                    if (
                        not isinstance(peer_token, str)
                        or not isinstance(raw_prompt, str)
                        or not active_token
                        or not hmac.compare_digest(peer_token, active_token)
                    ):
                        conn.sendall(b"0")
                        continue
                    prompt = raw_prompt.strip()
                    with self._lock:
                        self.prompts_seen.append(prompt)
                        self.prompt_count += 1
                        count = self.prompt_count
                    secret = None if count > self._max_prompts else self._handler(prompt)
                    conn.sendall(b"0" if secret is None else (b"1" + secret.encode("utf-8")))
                except Exception:  # noqa: BLE001
                    try:
                        conn.sendall(b"0")
                    except OSError:
                        pass
