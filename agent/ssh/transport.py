"""OpenSSH ControlMaster transport, SFTP transfer, dynamic port forwarding, and remote Worker bootstrap."""

from __future__ import annotations

import atexit
from collections import deque
from collections.abc import Sequence
import logging
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
import weakref
import zlib

from agent.core.io_atomic import ensure_private_runtime_dir, make_private_runtime_subdir
from agent.ssh.askpass import (
    AskPassPromptInfo,
    AskPassPromptKind,
    AskPassSession,
    classify_askpass_prompt,
)
from agent.ssh.config import SSHHostProfile
from agent.ssh.known_hosts import SSHResolvedConfig

_MAX_CONTROL_SOCK_BYTES = 88

LOG = logging.getLogger(__name__)


def _current_umask() -> int:
    try:
        with open("/proc/self/status", encoding="utf-8", errors="replace") as h:
            for line in h:
                if line.startswith("Umask:"):
                    return int(line.split(":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        pass
    return 0o022


def _quote_ssh_opt(value: str, *, allow_keyword: bool = False) -> str:
    if any(ch in value for ch in ('"', "\n", "\r", "\x00")):
        raise ValueError(f"Invalid characters in SSH option value: {value!r}")
    if allow_keyword and value in ("none", "SSH_AUTH_SOCK"):
        return value
    return f'"{value}"' if any(ch.isspace() for ch in value) else value


DEFAULT_CONNECT_TIMEOUT = 15.0
DEFAULT_TRANSFER_TIMEOUT = 60.0
MAX_TRANSFER_BYTES = 50 * 1024 * 1024
_WORKER_PATH = Path(__file__).resolve().parents[1] / "execution" / "worker.py"
_CORE_DIR = Path(__file__).resolve().parents[1] / "core"
_CORE_BUNDLE_MODULES = ("edit_ops", "proc_sampler", "repo_search")
_REMOTE_EXT_PATH = Path(__file__).with_name("remote_ext.py")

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
    """Authentication requires interactive secret input."""

    def __init__(
        self,
        message: str,
        *,
        auth_kind: AskPassPromptKind = "unknown",
        prompt: str = "",
        key_path: str = "",
    ) -> None:
        super().__init__(message)
        self.auth_kind: AskPassPromptKind = auth_kind
        self.prompt = prompt
        self.key_path = key_path


class SSHDisconnectedError(SSHError):
    """The active SSH connection is down (fail-closed; never falls back locally)."""


def build_remote_worker_bootstrap() -> bytes:
    base = _WORKER_PATH.read_text(encoding="utf-8")
    core_sources = {name: (_CORE_DIR / f"{name}.py").read_text(encoding="utf-8") for name in _CORE_BUNDLE_MODULES}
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
    return zlib.compress(f"{base}\n{loader}\n# --- SSH remote extension ---\n{ext}\n\nmain()\n".encode("utf-8"), level=6)


def remote_worker_shell_command(bootstrap_len: int) -> str:
    return f"python3 -I -S -u -c '{_BOOTSTRAP_LOADER}' {int(bootstrap_len)}"


def _sftp_quote(path: str) -> str:
    if any(c in path for c in ("\n", "\r", "\x00")):
        raise ValueError("Path cannot contain newline or NUL bytes")
    escaped = (
        path.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("*", "\\*")
        .replace("?", "\\?")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )
    return f'"{escaped}"'


def _looks_like_auth_failure(stderr: str) -> bool:
    low = stderr.lower()
    return any(t in low for t in (
        "permission denied", "authentication failed", "enter passphrase",
        "too many authentication failures", "publickey,password", "keyboard-interactive",
    ))


class SSHConnection:
    """Single OpenSSH ControlMaster connection owned by the CLI."""

    def __init__(
        self, profile: SSHHostProfile, *, known_hosts: Path | None = None,
        ssh_bin: str = "ssh", sftp_bin: str = "sftp", connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        runtime_dir: Path | None = None, config_dir: Path | None = None,
        ssh_config_path: Path | None = None,
        pinned_known_hosts_lines: Sequence[str] = (),
        resolved_config: SSHResolvedConfig | None = None,
        auth_method_options: Sequence[str] = (),
    ) -> None:
        self.profile = profile
        self.known_hosts = known_hosts.expanduser() if known_hosts is not None else None
        self.ssh_config_path = ssh_config_path.expanduser() if ssh_config_path is not None else None
        self.ssh_bin = ssh_bin
        self.sftp_bin = sftp_bin
        self.connect_timeout = connect_timeout
        self._runtime_dir = runtime_dir
        self._config_dir = config_dir
        self._pinned_known_hosts_lines = tuple(ln.strip() for ln in pinned_known_hosts_lines if ln and ln.strip())
        self._pinned_known_hosts_path: Path | None = None
        self._resolved_config = resolved_config
        self._auth_method_options = tuple(auth_method_options)
        self.auth_prompt_info: AskPassPromptInfo | None = None
        self._lock = threading.RLock()
        self._sock_dir: Path | None = None
        self._socket_path: Path | None = None
        self._master: subprocess.Popen[bytes] | None = None
        self._stderr_chunks: deque[bytes] = deque(maxlen=64)
        self._stderr_thread: threading.Thread | None = None
        self._forwards: dict[int, tuple[str, int]] = {}
        self._closed = False
        self._last_error = ""
        _ACTIVE_CONNECTIONS.add(self)

    @property
    def socket_path(self) -> Path | None:
        return self._socket_path

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def last_error(self) -> str:
        return self._last_error

    def _base_ssh_options(self, *, for_mux_client: bool = False) -> list[str]:
        opts: list[str] = []
        if self.ssh_config_path is not None:
            opts += ["-F", str(self.ssh_config_path)]
        if for_mux_client:
            # Strictly require the active ControlMaster socket; never silently open a new connection.
            opts += [
                "-o", "ControlMaster=no",
                "-o", "ProxyJump=none",
                "-o", "ProxyCommand=/bin/false",
            ]
        elif self._auth_method_options:
            # First -o wins in OpenSSH: protocol-level auth binding overrides defaults and -F config.
            opts += list(self._auth_method_options)
        opts += [
            "-o", "StrictHostKeyChecking=yes",
            "-o", "UpdateHostKeys=no",
            "-o", "KnownHostsCommand=none",
            "-o", f"ConnectTimeout={max(3, int(self.connect_timeout))}",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3",
        ]
        effective_kh = self._pinned_known_hosts_path or self.known_hosts
        if effective_kh is not None:
            opts += [
                "-o", f'UserKnownHostsFile={_quote_ssh_opt(str(effective_kh))}',
                "-o", "GlobalKnownHostsFile=/dev/null",
            ]
        if self._resolved_config is not None and self._resolved_config.resolved_from_ssh:
            rc = self._resolved_config
            opts += [
                "-o", f"HostName={rc.hostname}",
                "-o", f"Port={rc.port}",
            ]
            if rc.user:
                opts += ["-o", f"User={rc.user}"]
            if rc.host_key_alias:
                opts += ["-o", f"HostKeyAlias={rc.host_key_alias}"]
            if not for_mux_client:
                opts += [
                    "-o", f"ProxyJump={rc.proxy_jump or 'none'}",
                    "-o", f"ProxyCommand={rc.proxy_command or 'none'}",
                    "-o", f"IdentityAgent={_quote_ssh_opt(rc.identity_agent or 'SSH_AUTH_SOCK', allow_keyword=True)}",
                    "-o", f"RevokedHostKeys={_quote_ssh_opt(rc.revoked_host_keys or 'none', allow_keyword=True)}",
                ]
                if rc.identities_only:
                    opts += ["-o", f"IdentitiesOnly={rc.identities_only}"]
                if rc.password_authentication:
                    opts += ["-o", f"PasswordAuthentication={rc.password_authentication}"]
                if rc.kbd_interactive_authentication:
                    opts += ["-o", f"KbdInteractiveAuthentication={rc.kbd_interactive_authentication}"]
                if rc.pubkey_authentication:
                    opts += ["-o", f"PubkeyAuthentication={rc.pubkey_authentication}"]
                if rc.preferred_authentications:
                    opts += ["-o", f"PreferredAuthentications={rc.preferred_authentications}"]
        else:
            if self.profile.port is not None:
                opts += ["-p", str(self.profile.port)]
            if self.profile.user is not None:
                opts += ["-l", self.profile.user]
        if (
            not for_mux_client
            and self.profile.identity_file
            and not any(o.startswith("IdentityFile=") for o in self._auth_method_options)
        ):
            opts += ["-i", str(Path(self.profile.identity_file).expanduser())]
        return opts

    def _write_pinned_known_hosts(self, sock_dir: Path) -> Path | None:
        if not self._pinned_known_hosts_lines:
            return None
        pinned_path = sock_dir / "known_hosts"
        fd = os.open(
            pinned_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | os.O_CLOEXEC,
            0o600,
        )
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write("\n".join(self._pinned_known_hosts_lines) + "\n")
            handle.flush()
        return pinned_path

    def start(self, *, askpass: AskPassSession | None = None, timeout: float | None = None) -> None:
        try:
            with self._lock:
                if self._closed:
                    raise SSHError("SSHConnection is already closed")
                if self.is_alive():
                    return
                eff_timeout = timeout if timeout is not None else self.connect_timeout
                rt_dir = self._runtime_dir if self._runtime_dir is not None else ensure_private_runtime_dir(self._config_dir)
                sock_dir = make_private_runtime_subdir(rt_dir, "cm-")
                sock_path = sock_dir / "c.sock"
                if len(os.fsencode(sock_path)) > _MAX_CONTROL_SOCK_BYTES:
                    shutil.rmtree(sock_dir, ignore_errors=True)
                    raise SSHError(f"SSH ControlMaster socket path exceeds safe AF_UNIX length: {sock_path}")
                self._sock_dir, self._socket_path = sock_dir, sock_path
                self._pinned_known_hosts_path = self._write_pinned_known_hosts(sock_dir)
                cmd = [
                    self.ssh_bin, "-M", "-N", "-S", str(sock_path), "-o", "ControlPersist=no",
                    "-o", "ExitOnForwardFailure=yes", *self._base_ssh_options(),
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
                        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                        env=env, start_new_session=True, close_fds=True,
                    )
                except OSError as exc:
                    raise SSHError(f"Failed to start OpenSSH ({self.ssh_bin}): {exc}") from exc
                self._master = proc
                self._stderr_chunks.clear()
                if proc.stderr is not None:
                    pipe, chunks = proc.stderr, self._stderr_chunks

                    def _drain() -> None:
                        try:
                            while (data := pipe.read(4096)):
                                chunks.append(data)
                        except OSError:
                            pass
                        finally:
                            try:
                                pipe.close()
                            except OSError:
                                pass

                    self._stderr_thread = threading.Thread(target=_drain, name=f"ssh-stderr-{self.profile.alias[:12]}", daemon=True)
                    self._stderr_thread.start()

            deadline = time.monotonic() + max(3.0, eff_timeout)
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    if self._stderr_thread is not None:
                        self._stderr_thread.join(timeout=1.0)
                    stderr_text = b"".join(self._stderr_chunks).decode("utf-8", "replace").strip()
                    self._last_error = stderr_text or f"ssh exited with code {proc.returncode}"
                    self.close()
                    if _looks_like_auth_failure(self._last_error):
                        pinfo = (
                            classify_askpass_prompt(askpass.prompts_seen[-1])
                            if askpass is not None and askpass.prompts_seen
                            else AskPassPromptInfo("unknown", "")
                        )
                        raise SSHAuthRequiredError(
                            self._last_error,
                            auth_kind=pinfo.kind,
                            prompt=pinfo.raw_prompt,
                            key_path=pinfo.key_path,
                        )
                    raise SSHError(f"SSH connection to {self.profile.alias} failed: {self._last_error}")
                if sock_path.exists() and self.check_alive(timeout=2.0):
                    if askpass is not None:
                        askpass.revoke()
                    return
                time.sleep(0.08)

            self._last_error = f"SSH connection to {self.profile.alias} timed out after {eff_timeout:g}s"
            self.close()
            raise SSHError(self._last_error)
        except BaseException:
            self.close()
            raise
        finally:
            if askpass is not None:
                askpass.revoke()

    def _current_socket(self) -> Path | None:
        with self._lock:
            return None if self._closed else self._socket_path

    def _mux_config_args(self) -> list[str]:
        return ["-F", str(self.ssh_config_path)] if self.ssh_config_path is not None else []

    def is_alive(self) -> bool:
        with self._lock:
            return (
                not self._closed and self._master is not None and self._master.poll() is None
                and self._socket_path is not None and self._socket_path.exists()
            )

    def check_alive(self, *, timeout: float = 3.0) -> bool:
        sock = self._current_socket()
        if sock is None or not sock.exists():
            return False
        try:
            proc = subprocess.run(  # noqa: S603
                [self.ssh_bin, *self._mux_config_args(), "-S", str(sock), "-O", "check", "--", self.profile.host],
                stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, check=False,
            )
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def worker_launch_args(self, bootstrap_len: int) -> list[str]:
        with self._lock:
            sock = self._socket_path
            if not self.is_alive() or sock is None:
                raise SSHDisconnectedError(f"SSH connection to {self.profile.alias} is not active")
        return [
            self.ssh_bin, "-S", str(sock), "-T", "-o", "BatchMode=yes",
            "-o", "ClearAllForwardings=yes", *self._base_ssh_options(for_mux_client=True), "--",
            self.profile.host, remote_worker_shell_command(bootstrap_len),
        ]

    def upload_file(self, local_path: Path, remote_path: str, *, max_bytes: int = MAX_TRANSFER_BYTES, timeout: float = DEFAULT_TRANSFER_TIMEOUT) -> int:
        if not self.is_alive() or self._current_socket() is None:
            raise SSHDisconnectedError(f"SSH connection to {self.profile.alias} is disconnected")
        if not local_path.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")
        if (size := local_path.stat().st_size) > max_bytes:
            raise ValueError(f"File exceeds transfer limit ({size} > {max_bytes} bytes)")
        self._run_sftp_batch(f"put {_sftp_quote(str(local_path))} {_sftp_quote(remote_path)}\n", timeout=timeout)
        return size

    def download_file(self, remote_path: str, local_path: Path, *, max_bytes: int = MAX_TRANSFER_BYTES, timeout: float = DEFAULT_TRANSFER_TIMEOUT) -> int:
        if not self.is_alive() or self._current_socket() is None:
            raise SSHDisconnectedError(f"SSH connection to {self.profile.alias} is disconnected")
        if local_path.parent.is_symlink() or local_path.is_symlink():
            raise PermissionError(f"Refusing to overwrite local symlink: {local_path}")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(dir=local_path.parent, prefix=".ssh-dl-", suffix=".tmp")
        os.close(fd)
        temp_path = Path(temp_name)
        try:
            self._run_sftp_batch(f"get {_sftp_quote(remote_path)} {_sftp_quote(str(temp_path))}\n", timeout=timeout)
            temp_st = os.lstat(temp_path)
            if not stat.S_ISREG(temp_st.st_mode):
                raise PermissionError(f"Downloaded target is not a regular file: {temp_path}")
            if (size := temp_st.st_size) > max_bytes:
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
                mode = stat.S_IMODE(existing_st.st_mode) & 0o777
            else:
                mode = 0o644 & ~_current_umask()
            os.chmod(temp_path, mode)
            os.replace(temp_path, local_path)
            return size
        except BaseException:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _run_sftp_batch(self, batch: str, *, timeout: float) -> None:
        sock = self._current_socket()
        if sock is None:
            raise SSHDisconnectedError(f"SSH connection to {self.profile.alias} is disconnected")
        cmd = [self.sftp_bin]
        if self.ssh_config_path is not None:
            cmd += ["-F", str(self.ssh_config_path)]
        cmd += [
            "-b", "-",
            "-o", f"ControlPath={_quote_ssh_opt(str(sock))}",
            "-o", "ControlMaster=no",
            "-o", "ProxyJump=none",
            "-o", "ProxyCommand=/bin/false",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes",
            "-o", "UpdateHostKeys=no",
            "-o", "KnownHostsCommand=none",
        ]
        effective_kh = self._pinned_known_hosts_path or self.known_hosts
        if effective_kh is not None:
            cmd += ["-o", f"UserKnownHostsFile={_quote_ssh_opt(str(effective_kh))}", "-o", "GlobalKnownHostsFile=/dev/null"]
        if self._resolved_config is not None and self._resolved_config.resolved_from_ssh:
            rc = self._resolved_config
            cmd += [
                "-o", f"HostName={rc.hostname}",
                "-P", str(rc.port),
                "-o", f"RevokedHostKeys={_quote_ssh_opt(rc.revoked_host_keys or 'none', allow_keyword=True)}",
            ]
            if rc.user:
                cmd += ["-o", f"User={rc.user}"]
            if rc.host_key_alias:
                cmd += ["-o", f"HostKeyAlias={rc.host_key_alias}"]
            dest = self.profile.host
        else:
            if self.profile.port is not None:
                cmd += ["-P", str(self.profile.port)]
            dest = self.profile.ssh_destination()
        cmd += ["--", dest]
        try:
            proc = subprocess.run(cmd, input=batch.encode("utf-8"), capture_output=True, timeout=timeout, check=False)  # noqa: S603
        except subprocess.TimeoutExpired as exc:
            raise SSHError(f"SFTP transfer timed out after {timeout:g}s") from exc
        except OSError as exc:
            raise SSHError(f"SFTP failed to start: {exc}") from exc
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", "replace").strip() or f"sftp exited with code {proc.returncode}"
            raise (SSHDisconnectedError(err) if (not self.is_alive() or not self.check_alive(timeout=1.5)) else SSHError(err))

    def _ctl_forward(self, op: str, spec: str, timeout: float) -> subprocess.CompletedProcess[bytes]:
        assert self._socket_path is not None
        return subprocess.run(  # noqa: S603
            [self.ssh_bin, *self._mux_config_args(), "-S", str(self._socket_path), "-O", op, "-L", spec, "--", self.profile.host],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, check=False,
        )

    def forward_port(self, local_port: int, remote_port: int, *, bind_address: str = "127.0.0.1", timeout: float = 5.0) -> None:
        if not (1 <= local_port <= 65535 and 1 <= remote_port <= 65535):
            raise ValueError("Ports must be between 1 and 65535")
        with self._lock:
            if not self.is_alive() or self._socket_path is None:
                raise SSHDisconnectedError(f"SSH connection to {self.profile.alias} is disconnected")
            if local_port in self._forwards:
                eb, er = self._forwards[local_port]
                if er == remote_port and eb == bind_address:
                    return
                raise SSHError(f"Local port {local_port} is already forwarded to remote port {er}")
            proc = self._ctl_forward("forward", f"{bind_address}:{local_port}:127.0.0.1:{remote_port}", timeout)
            if proc.returncode != 0:
                raise SSHError(proc.stderr.decode("utf-8", "replace").strip() or f"ssh -O forward failed ({proc.returncode})")
            self._forwards[local_port] = (bind_address, remote_port)

    def unforward_port(self, local_port: int, *, timeout: float = 5.0) -> bool:
        with self._lock:
            if (entry := self._forwards.get(local_port)) is None:
                return False
            bind_address, remote_port = entry
            if not self.is_alive() or self._socket_path is None:
                self._forwards.pop(local_port, None)
                return True
            try:
                proc = self._ctl_forward("cancel", f"{bind_address}:{local_port}:127.0.0.1:{remote_port}", timeout)
            except (OSError, subprocess.SubprocessError) as exc:
                if not self.is_alive():
                    self._forwards.pop(local_port, None)
                    return True
                raise SSHError(f"Failed to cancel SSH port forward {local_port}: {exc}") from exc
            if proc.returncode != 0:
                if not self.is_alive():
                    self._forwards.pop(local_port, None)
                    return True
                raise SSHError(proc.stderr.decode("utf-8", "replace").strip() or f"ssh -O cancel failed ({proc.returncode})")
            self._forwards.pop(local_port, None)
            return True

    def list_forwards(self) -> dict[int, int]:
        with self._lock:
            return {lp: rp for lp, (_, rp) in sorted(self._forwards.items())}

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sock, proc, stderr_thread = self._socket_path, self._master, self._stderr_thread
            self._stderr_thread = None
            self._forwards.clear()
        try:
            if sock is not None and sock.exists():
                try:
                    subprocess.run(  # noqa: S603
                        [self.ssh_bin, *self._mux_config_args(), "-S", str(sock), "-O", "exit", "--", self.profile.host],
                        stdin=subprocess.DEVNULL, capture_output=True, timeout=3.0, check=False,
                    )
                except (OSError, subprocess.SubprocessError):
                    pass
            if proc is not None:
                try:
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        for sig, fallback in ((signal.SIGTERM, proc.terminate), (signal.SIGKILL, proc.kill)):
                            try:
                                os.killpg(proc.pid, sig)
                            except (ProcessLookupError, PermissionError, OSError):
                                try:
                                    fallback()
                                except OSError:
                                    pass
                            try:
                                proc.wait(timeout=1.0)
                                break
                            except subprocess.TimeoutExpired:
                                pass
                except BaseException:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        try:
                            proc.kill()
                        except OSError:
                            pass
                    try:
                        proc.wait(timeout=0.5)
                    except (OSError, subprocess.SubprocessError):
                        pass
                    raise
                finally:
                    if proc.stderr is not None:
                        try:
                            proc.stderr.close()
                        except OSError:
                            pass
            if stderr_thread is not None and stderr_thread is not threading.current_thread():
                stderr_thread.join(timeout=1.0)
        finally:
            self._cleanup_dir()

    def _cleanup_dir(self) -> None:
        sock_dir, self._sock_dir, self._socket_path, self._pinned_known_hosts_path = self._sock_dir, None, None, None
        if sock_dir is not None:
            shutil.rmtree(sock_dir, ignore_errors=True)


_ACTIVE_CONNECTIONS: weakref.WeakSet[SSHConnection] = weakref.WeakSet()


@atexit.register
def _close_all_ssh_connections() -> None:
    for conn in list(_ACTIVE_CONNECTIONS):
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
