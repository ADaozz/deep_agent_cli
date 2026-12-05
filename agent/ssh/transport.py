"""OpenSSH ControlMaster transport, SFTP transfer, dynamic port forwarding, and remote Worker bootstrap."""

from __future__ import annotations

from collections import deque
import hashlib
import logging
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from typing import Any
import zlib

from agent.ssh.askpass import AskPassSession
from agent.ssh.config import SSHHostProfile


LOG = logging.getLogger(__name__)

# Probe initial umask once during single-threaded module import as fallback when /proc/self/status is unavailable.
_INITIAL_UMASK = os.umask(0o022)
os.umask(_INITIAL_UMASK)


def _current_umask() -> int:
    try:
        with open("/proc/self/status", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith("Umask:"):
                    return int(line.split(":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        pass
    return _INITIAL_UMASK

DEFAULT_CONNECT_TIMEOUT = 15.0
DEFAULT_TRANSFER_TIMEOUT = 60.0
MAX_TRANSFER_BYTES = 50 * 1024 * 1024
_WORKER_PATH = Path(__file__).resolve().parents[1] / "execution" / "worker.py"
_CORE_DIR = Path(__file__).resolve().parents[1] / "core"
_CORE_BUNDLE_MODULES = ("edit_ops", "proc_sampler", "repo_search")
_REMOTE_EXT_PATH = Path(__file__).with_name("remote_ext.py")

# Executed remotely by python3 -I -S -u -c '...'; reads exact N bytes from raw fd 0 so
# the subsequent JSON control stream on fd 0 starts at byte N cleanly. Supports zlib payloads.
_BOOTSTRAP_LOADER = (
    'import os,sys,zlib;n=int(sys.argv[1]);b=bytearray()\n'
    'while len(b)<n:\n'
    ' c=os.read(0,n-len(b))\n'
    ' if not c:sys.exit(2)\n'
    ' b+=c\n'
    'src=zlib.decompress(bytes(b)) if b[:1]==b"x" else bytes(b)\n'
    'exec(compile(src,"<ssh-worker>","exec"),{"__name__":"deep_agent_ssh_worker"})'
)


class SSHError(RuntimeError):
    """Base error for SSH transport or remote worker failures."""


class SSHAuthRequiredError(SSHError):
    """Authentication requires interactive secret input (password, passphrase, or 2FA)."""


class SSHDisconnectedError(SSHError):
    """The active SSH connection is down (fail-closed; never falls back locally)."""


def build_remote_worker_bootstrap() -> bytes:
    """Assemble and zlib-compress the pure-stdlib remote worker script (worker.py + core modules + remote_ext.py + main())."""
    base = _WORKER_PATH.read_text(encoding="utf-8")
    core_sources = {
        name: (_CORE_DIR / f"{name}.py").read_text(encoding="utf-8")
        for name in _CORE_BUNDLE_MODULES
    }
    loader = (
        "\nimport types as _types\n"
        f"_CORE_SOURCES = {core_sources!r}\n"
        "def _load_core_mod(_n):\n"
        "    _m = _types.ModuleType(f'agent_remote_core.{_n}')\n"
        "    sys.modules[_m.__name__] = _m\n"
        "    exec(compile(_CORE_SOURCES[_n], f'<core:{_n}>', 'exec'), _m.__dict__)\n"
        "    return _m\n"
        "_core_edit_ops = _load_core_mod('edit_ops')\n"
        "_core_proc_sampler = _load_core_mod('proc_sampler')\n"
        "_core_repo_search = _load_core_mod('repo_search')\n"
        "del _CORE_SOURCES, _load_core_mod\n"
    )
    ext = _REMOTE_EXT_PATH.read_text(encoding="utf-8")
    combined = f"{base}\n{loader}\n# --- SSH remote extension ---\n{ext}\n\nmain()\n"
    return zlib.compress(combined.encode("utf-8"), level=6)


def remote_worker_shell_command(bootstrap_len: int) -> str:
    """Remote command passed to OpenSSH to receive bootstrap bytes and start the Worker."""
    return f"python3 -I -S -u -c '{_BOOTSTRAP_LOADER}' {int(bootstrap_len)}"


def _sftp_quote(path: str) -> str:
    if "\n" in path or "\r" in path or "\x00" in path:
        raise ValueError("Path cannot contain newline or NUL bytes")
    escaped = path.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _looks_like_auth_failure(stderr: str) -> bool:
    lowered = stderr.lower()
    return any(
        token in lowered
        for token in (
            "permission denied",
            "authentication failed",
            "enter passphrase",
            "too many authentication failures",
            "publickey,password",
            "keyboard-interactive",
        )
    )


class SSHConnection:
    """Single OpenSSH ControlMaster connection owned by the CLI."""

    def __init__(
        self,
        profile: SSHHostProfile,
        *,
        known_hosts: Path | None = None,
        ssh_bin: str = "ssh",
        sftp_bin: str = "sftp",
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    ) -> None:
        self.profile = profile
        self.known_hosts = known_hosts.expanduser() if known_hosts is not None else None
        self.ssh_bin = ssh_bin
        self.sftp_bin = sftp_bin
        self.connect_timeout = connect_timeout
        self._lock = threading.RLock()
        self._sock_dir: Path | None = None
        self._socket_path: Path | None = None
        self._master: subprocess.Popen[bytes] | None = None
        self._stderr_chunks: deque[bytes] = deque(maxlen=64)
        self._stderr_thread: threading.Thread | None = None
        self._forwards: dict[int, tuple[str, int]] = {}  # local_port -> (bind_addr, remote_port)
        self._closed = False
        self._last_error = ""

    @property
    def socket_path(self) -> Path | None:
        return self._socket_path

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def last_error(self) -> str:
        return self._last_error

    def _base_ssh_options(self) -> list[str]:
        opts = [
            "-o", "StrictHostKeyChecking=yes",
            "-o", f"ConnectTimeout={max(3, int(self.connect_timeout))}",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3",
        ]
        if self.known_hosts is not None:
            opts += ["-o", f'UserKnownHostsFile="{self.known_hosts}"']
        if self.profile.port is not None:
            opts += ["-p", str(self.profile.port)]
        if self.profile.user is not None:
            opts += ["-l", self.profile.user]
        if self.profile.identity_file:
            opts += ["-i", str(Path(self.profile.identity_file).expanduser())]
        return opts

    def start(self, *, askpass: AskPassSession | None = None, timeout: float | None = None) -> None:
        """Start the dedicated OpenSSH ControlMaster process and wait until the socket is live."""
        with self._lock:
            if self._closed:
                raise SSHError("SSHConnection is already closed")
            if self.is_alive():
                return
            effective_timeout = timeout if timeout is not None else self.connect_timeout
            sock_dir = Path(tempfile.mkdtemp(prefix="da-ssh-", dir="/tmp"))
            os.chmod(sock_dir, 0o700)
            tag = hashlib.sha256(f"{self.profile.alias}:{time.monotonic_ns()}".encode()).hexdigest()[:12]
            sock_path = sock_dir / f"{tag}.sock"
            self._sock_dir = sock_dir
            self._socket_path = sock_path

            cmd = [
                self.ssh_bin,
                "-M",
                "-N",
                "-S", str(sock_path),
                "-o", "ControlPersist=no",
                "-o", "ExitOnForwardFailure=yes",
                *self._base_ssh_options(),
            ]
            env = dict(os.environ)
            if askpass is not None:
                cmd += ["-o", "BatchMode=no", "-o", "NumberOfPasswordPrompts=2"]
                env.update(askpass.env_overlay())
            else:
                cmd += ["-o", "BatchMode=yes"]
            cmd += ["--", self.profile.host]

            try:
                proc = subprocess.Popen(  # noqa: S603
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    env=env,
                    start_new_session=True,
                    close_fds=True,
                )
            except OSError as exc:
                self._cleanup_dir()
                raise SSHError(f"Failed to start OpenSSH ({self.ssh_bin}): {exc}") from exc
            self._master = proc
            self._stderr_chunks.clear()
            if proc.stderr is not None:
                stderr_pipe = proc.stderr
                chunks = self._stderr_chunks

                def _drain_stderr() -> None:
                    try:
                        while True:
                            data = stderr_pipe.read(4096)
                            if not data:
                                break
                            chunks.append(data)
                    except OSError:
                        pass
                    finally:
                        try:
                            stderr_pipe.close()
                        except OSError:
                            pass

                drain = threading.Thread(
                    target=_drain_stderr,
                    name=f"ssh-stderr-{self.profile.alias[:12]}",
                    daemon=True,
                )
                self._stderr_thread = drain
                drain.start()

        deadline = time.monotonic() + max(3.0, effective_timeout)
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                drain = self._stderr_thread
                if drain is not None:
                    drain.join(timeout=1.0)
                stderr_text = b"".join(self._stderr_chunks).decode("utf-8", "replace").strip()
                self._last_error = stderr_text or f"ssh exited with code {proc.returncode}"
                self.close()
                if _looks_like_auth_failure(self._last_error):
                    raise SSHAuthRequiredError(self._last_error)
                raise SSHError(f"SSH connection to {self.profile.alias} failed: {self._last_error}")
            if sock_path.exists() and self.check_alive(timeout=2.0):
                return
            time.sleep(0.08)

        self._last_error = f"SSH connection to {self.profile.alias} timed out after {effective_timeout:g}s"
        self.close()
        raise SSHError(self._last_error)

    def is_alive(self) -> bool:
        proc = self._master
        sock = self._socket_path
        return (
            not self._closed
            and proc is not None
            and proc.poll() is None
            and sock is not None
            and sock.exists()
        )

    def check_alive(self, *, timeout: float = 3.0) -> bool:
        sock = self._socket_path
        if self._closed or sock is None or not sock.exists():
            return False
        try:
            proc = subprocess.run(  # noqa: S603
                [self.ssh_bin, "-S", str(sock), "-O", "check", "--", self.profile.host],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def worker_launch_args(self, bootstrap_len: int) -> list[str]:
        if not self.is_alive() or self._socket_path is None:
            raise SSHDisconnectedError(f"SSH connection to {self.profile.alias} is not active")
        cmd = [
            self.ssh_bin,
            "-S", str(self._socket_path),
            "-T",
            "-o", "BatchMode=yes",
            "-o", "ClearAllForwardings=yes",
            *self._base_ssh_options(),
            "--",
            self.profile.host,
            remote_worker_shell_command(bootstrap_len),
        ]
        return cmd

    def upload_file(
        self,
        local_path: Path,
        remote_path: str,
        *,
        max_bytes: int = MAX_TRANSFER_BYTES,
        timeout: float = DEFAULT_TRANSFER_TIMEOUT,
    ) -> int:
        if not self.is_alive() or self._socket_path is None:
            raise SSHDisconnectedError(f"SSH connection to {self.profile.alias} is disconnected")
        if not local_path.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")
        size = local_path.stat().st_size
        if size > max_bytes:
            raise ValueError(f"File exceeds transfer limit ({size} > {max_bytes} bytes)")
        batch = f"put {_sftp_quote(str(local_path))} {_sftp_quote(remote_path)}\n"
        self._run_sftp_batch(batch, timeout=timeout)
        return size

    def download_file(
        self,
        remote_path: str,
        local_path: Path,
        *,
        max_bytes: int = MAX_TRANSFER_BYTES,
        timeout: float = DEFAULT_TRANSFER_TIMEOUT,
    ) -> int:
        if not self.is_alive() or self._socket_path is None:
            raise SSHDisconnectedError(f"SSH connection to {self.profile.alias} is disconnected")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(dir=local_path.parent, prefix=".ssh-dl-", suffix=".tmp")
        os.close(fd)
        temp_path = Path(temp_name)
        try:
            batch = f"get {_sftp_quote(remote_path)} {_sftp_quote(str(temp_path))}\n"
            self._run_sftp_batch(batch, timeout=timeout)
            size = temp_path.stat().st_size
            if size > max_bytes:
                raise ValueError(f"Downloaded file exceeds transfer limit ({size} > {max_bytes} bytes)")
            try:
                existing_st = os.lstat(local_path)
            except FileNotFoundError:
                existing_st = None
            if existing_st is not None:
                if stat.S_ISLNK(existing_st.st_mode):
                    raise PermissionError(f"Refusing to overwrite local symlink: {local_path}")
                if stat.S_ISDIR(existing_st.st_mode):
                    raise IsADirectoryError(f"Local path is a directory: {local_path}")
                if not stat.S_ISREG(existing_st.st_mode):
                    raise PermissionError(f"Refusing to overwrite non-regular file: {local_path}")
                target_mode = stat.S_IMODE(existing_st.st_mode) & 0o777
            else:
                target_mode = 0o644 & ~_current_umask()
            os.chmod(temp_path, target_mode)
            os.replace(temp_path, local_path)
            return size
        except BaseException:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _run_sftp_batch(self, batch: str, *, timeout: float) -> None:
        assert self._socket_path is not None
        cmd = [
            self.sftp_bin,
            "-b", "-",
            "-o", f"ControlPath={self._socket_path}",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes",
        ]
        if self.known_hosts is not None:
            cmd += ["-o", f'UserKnownHostsFile="{self.known_hosts}"']
        if self.profile.port is not None:
            cmd += ["-P", str(self.profile.port)]
        if self.profile.identity_file:
            cmd += ["-i", str(Path(self.profile.identity_file).expanduser())]
        cmd += ["--", self.profile.ssh_destination()]
        try:
            proc = subprocess.run(  # noqa: S603
                cmd,
                input=batch.encode("utf-8"),
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SSHError(f"SFTP transfer timed out after {timeout:g}s") from exc
        except OSError as exc:
            raise SSHError(f"SFTP failed to start: {exc}") from exc
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", "replace").strip() or f"sftp exited with code {proc.returncode}"
            if not self.is_alive():
                raise SSHDisconnectedError(err)
            raise SSHError(err)

    def forward_port(
        self,
        local_port: int,
        remote_port: int,
        *,
        bind_address: str = "127.0.0.1",
        timeout: float = 5.0,
    ) -> None:
        if not (1 <= local_port <= 65535 and 1 <= remote_port <= 65535):
            raise ValueError("Ports must be between 1 and 65535")
        with self._lock:
            if not self.is_alive() or self._socket_path is None:
                raise SSHDisconnectedError(f"SSH connection to {self.profile.alias} is disconnected")
            if local_port in self._forwards:
                existing_bind, existing_remote = self._forwards[local_port]
                if existing_remote == remote_port and existing_bind == bind_address:
                    return
                raise SSHError(f"Local port {local_port} is already forwarded to remote port {existing_remote}")
            spec = f"{bind_address}:{local_port}:127.0.0.1:{remote_port}"
            proc = subprocess.run(  # noqa: S603
                [self.ssh_bin, "-S", str(self._socket_path), "-O", "forward", "-L", spec, "--", self.profile.host],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", "replace").strip() or f"ssh -O forward failed ({proc.returncode})"
                raise SSHError(err)
            self._forwards[local_port] = (bind_address, remote_port)

    def unforward_port(self, local_port: int, *, timeout: float = 5.0) -> bool:
        with self._lock:
            entry = self._forwards.get(local_port)
            if entry is None:
                return False
            bind_address, remote_port = entry
            if not self.is_alive() or self._socket_path is None:
                self._forwards.pop(local_port, None)
                return True
            spec = f"{bind_address}:{local_port}:127.0.0.1:{remote_port}"
            try:
                proc = subprocess.run(  # noqa: S603
                    [self.ssh_bin, "-S", str(self._socket_path), "-O", "cancel", "-L", spec, "--", self.profile.host],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=timeout,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                if not self.is_alive():
                    self._forwards.pop(local_port, None)
                    return True
                raise SSHError(f"Failed to cancel SSH port forward {local_port}: {exc}") from exc
            if proc.returncode != 0:
                if not self.is_alive():
                    self._forwards.pop(local_port, None)
                    return True
                err = proc.stderr.decode("utf-8", "replace").strip() or f"ssh -O cancel failed ({proc.returncode})"
                raise SSHError(err)
            self._forwards.pop(local_port, None)
            return True

    def list_forwards(self) -> dict[int, int]:
        """Return mapping of local_port -> remote_port."""
        with self._lock:
            return {local_port: remote_port for local_port, (_bind, remote_port) in sorted(self._forwards.items())}

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sock = self._socket_path
            proc = self._master
            self._forwards.clear()
        if sock is not None and sock.exists():
            try:
                subprocess.run(  # noqa: S603
                    [self.ssh_bin, "-S", str(sock), "-O", "exit", "--", self.profile.host],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=3.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass
        if proc is not None:
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
        self._cleanup_dir()

    def _cleanup_dir(self) -> None:
        sock_dir = self._sock_dir
        self._sock_dir = None
        self._socket_path = None
        if sock_dir is not None:
            shutil.rmtree(sock_dir, ignore_errors=True)
