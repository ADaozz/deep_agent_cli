"""Real system-level integration tests for OpenSSH host auth boundary & transport isolation."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Iterator

import pytest

from agent.core.io_atomic import ensure_private_runtime_dir, private_runtime_dir
from agent.execution.backend import BubblewrapBackend, select_backend
from agent.execution.filesystem import WorkspaceCompositeBackend
from agent.execution.network import reset_execute_network, set_execute_network
from agent.execution.policy import BindMount, SandboxConfig
from agent.execution.types import SandboxUnavailableError
from agent.secrets.store import SecretStore
from agent.ssh.askpass import AskPassSession
from agent.ssh.config import SSHHostProfile
from agent.ssh.manager import SSHManager
from agent.ssh.transport import SSHAuthRequiredError, SSHConnection, SSHError


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _require_real_sshd_and_bwrap() -> tuple[str, str]:
    sshd = shutil.which("sshd") or ("/usr/sbin/sshd" if Path("/usr/sbin/sshd").is_file() else None)
    ssh = shutil.which("ssh")
    if not sshd or not ssh:
        pytest.fail("Real OpenSSH server (/usr/sbin/sshd) and client (ssh) are required for security integration tests")
    if not shutil.which("bwrap"):
        pytest.fail("Bubblewrap (bwrap) is required for security integration tests")
    return sshd, ssh


@dataclass
class EphemeralSSHD:
    root: Path
    port: int
    user: str
    host_key_ed25519: Path
    host_pub_ed25519: str
    user_key_plain: Path
    user_key_encrypted: Path
    user_key_passphrase: str
    known_hosts: Path
    process: subprocess.Popen[bytes]

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5.0)
        for stream in (self.process.stdout, self.process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


def start_ephemeral_sshd(
    root: Path,
    *,
    extra_host_keys: tuple[str, ...] = (),
    passphrase: str = "fake-test-passphrase-040",
    allow_tcp_forwarding: bool = True,
) -> EphemeralSSHD:
    sshd_bin, _ = _require_real_sshd_and_bwrap()
    root.mkdir(parents=True, exist_ok=True)
    host_ed = root / "host_ed25519"
    user_plain = root / "user_plain_ed25519"
    user_enc = root / "user_enc_ed25519"
    subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(host_ed), "-q"], check=True)
    subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(user_plain), "-q"], check=True)
    subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", passphrase, "-f", str(user_enc), "-q"], check=True)

    host_key_lines = [f"HostKey {host_ed}"]
    for idx, key_type in enumerate(extra_host_keys, 1):
        extra = root / f"host_extra_{idx}_{key_type}"
        args = ["ssh-keygen", "-t", key_type, "-N", "", "-f", str(extra), "-q"]
        if key_type == "rsa":
            args += ["-b", "2048"]
        subprocess.run(args, check=True)
        host_key_lines.append(f"HostKey {extra}")

    auth_keys = root / "authorized_keys"
    auth_keys.write_text(
        (root / "user_plain_ed25519.pub").read_text(encoding="utf-8")
        + (root / "user_enc_ed25519.pub").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    auth_keys.chmod(0o600)

    port = _free_tcp_port()
    user = os.environ.get("USER") or os.getlogin()
    cfg = root / "sshd_config"
    cfg.write_text(
        "\n".join([
            "ListenAddress 127.0.0.1",
            f"Port {port}",
            *host_key_lines,
            f"PidFile {root / 'sshd.pid'}",
            f"AuthorizedKeysFile {auth_keys}",
            "PasswordAuthentication no",
            "KbdInteractiveAuthentication no",
            "PubkeyAuthentication yes",
            "UsePAM no",
            "StrictModes no",
            f"AllowTcpForwarding {'yes' if allow_tcp_forwarding else 'no'}",
            "Subsystem sftp internal-sftp",
            f"AllowUsers {user}",
            "",
        ]),
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [sshd_bin, "-D", "-e", "-f", str(cfg)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    ready = False
    for _ in range(80):
        if proc.poll() is not None:
            break
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                ready = True
                break
        except OSError:
            time.sleep(0.05)
    if not ready:
        err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        proc.kill()
        proc.wait()
        raise RuntimeError(f"Ephemeral sshd failed to start on port {port}: {err}")

    pub_parts = (root / "host_ed25519.pub").read_text(encoding="utf-8").strip().split()[:2]
    pub_line = f"[127.0.0.1]:{port} {pub_parts[0]} {pub_parts[1]}"
    known_hosts = root / "known_hosts"
    known_hosts.write_text(pub_line + "\n", encoding="utf-8")
    known_hosts.chmod(0o600)
    return EphemeralSSHD(
        root=root,
        port=port,
        user=user,
        host_key_ed25519=host_ed,
        host_pub_ed25519=pub_line,
        user_key_plain=user_plain,
        user_key_encrypted=user_enc,
        user_key_passphrase=passphrase,
        known_hosts=known_hosts,
        process=proc,
    )


@pytest.fixture
def ephemeral_sshd(tmp_path: Path) -> Iterator[EphemeralSSHD]:
    server = start_ephemeral_sshd(tmp_path / "sshd")
    try:
        yield server
    finally:
        server.stop()


def _start_tcp_echo_server() -> tuple[int, threading.Event, threading.Thread]:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    srv.settimeout(0.2)
    port = int(srv.getsockname()[1])
    stop = threading.Event()

    def _serve() -> None:
        try:
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with conn:
                    data = conn.recv(4096)
                    if data:
                        conn.sendall(b"ECHO:" + data)
        finally:
            srv.close()

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    return port, stop, thread


def _open_sandbox(workspace: Path, *, mode: str, config_dir: Path) -> WorkspaceCompositeBackend:
    try:
        sel = select_backend(SandboxConfig(workspace=workspace, mode=mode, protected_config_dir=config_dir))
    except SandboxUnavailableError as exc:
        pytest.fail(f"Bubblewrap sandbox unavailable ({mode}): {exc}")
    assert isinstance(sel.backend, WorkspaceCompositeBackend)
    return sel.backend


def _close_sandbox(backend: WorkspaceCompositeBackend) -> None:
    if isinstance(backend.executor, BubblewrapBackend):
        backend.executor.pool.shutdown("test complete")


def test_real_sshd_auth_sftp_port_forward_reconnect_and_zero_leak(
    ephemeral_sshd: EphemeralSSHD, tmp_path: Path,
) -> None:
    """Real sshd end-to-end: passphrase auth, SFTP, dynamic port-forward, reconnect, cleanup, no plaintext leak."""
    cfg_dir = tmp_path / "cfg"
    ws = tmp_path / "local_ws"
    remote_dir = tmp_path / "remote_dir"
    ws.mkdir()
    remote_dir.mkdir()
    secrets = SecretStore(cfg_dir)
    manager = SSHManager(
        config_dir=cfg_dir,
        secret_store=secrets,
        local_workspace=ws,
        known_hosts=ephemeral_sshd.known_hosts,
    )
    profile = SSHHostProfile(
        alias="localbox",
        host="127.0.0.1",
        port=ephemeral_sshd.port,
        user=ephemeral_sshd.user,
        remote_dir=str(remote_dir),
        identity_file=str(ephemeral_sshd.user_key_encrypted),
    )

    backend = manager.prepare_connection(
        profile,
        session_id="sess-1",
        secret=ephemeral_sshd.user_key_passphrase,
        save_storage="session",
    )
    manager.commit_active_backend(backend, session_id="sess-1")
    try:
        # ControlMaster socket must live strictly inside the protected private runtime dir.
        sock_path = backend.connection.socket_path
        assert sock_path is not None and sock_path.exists()
        assert sock_path.is_relative_to(manager.runtime_dir)
        assert not str(sock_path).startswith("/tmp/da-ssh-")
        assert (sock_path.parent.stat().st_mode & 0o777) == 0o700

        # Remote command execution works.
        res = backend.execute("echo HELLO_REAL_SSH && pwd")
        assert res.exit_code == 0, res.output
        assert "HELLO_REAL_SSH" in res.output
        assert str(remote_dir) in res.output

        # SFTP upload & download work without regression.
        src_file = ws / "upload.txt"
        src_file.write_text("payload-for-sftp-check\n", encoding="utf-8")
        uploaded = backend.connection.upload_file(src_file, str(remote_dir / "uploaded.txt"))
        assert uploaded == len("payload-for-sftp-check\n")
        assert (remote_dir / "uploaded.txt").read_text(encoding="utf-8") == "payload-for-sftp-check\n"

        dst_file = ws / "downloaded.txt"
        downloaded = backend.connection.download_file(str(remote_dir / "uploaded.txt"), dst_file)
        assert downloaded == uploaded
        assert dst_file.read_text(encoding="utf-8") == "payload-for-sftp-check\n"

        # Dynamic port forwarding works end-to-end.
        echo_port, stop_echo, echo_thread = _start_tcp_echo_server()
        fwd_local_port = _free_tcp_port()
        try:
            manager.forward_port(fwd_local_port, echo_port)
            assert manager.status_summary()["forwards"] == {fwd_local_port: echo_port}
            with socket.create_connection(("127.0.0.1", fwd_local_port), timeout=5.0) as client:
                client.sendall(b"ping-ssh-fwd")
                assert client.recv(4096) == b"ECHO:ping-ssh-fwd"
            assert manager.unforward_port(fwd_local_port) is True
            assert manager.status_summary()["forwards"] == {}
        finally:
            stop_echo.set()
            echo_thread.join(timeout=2.0)

        # Manual reconnect succeeds using session-bound credential and replaces socket cleanly.
        reconnected = manager.prepare_reconnect(session_id="sess-1")
        old_backend = manager.commit_active_backend(reconnected, session_id="sess-1")
        assert old_backend is backend
        old_sock = backend.connection.socket_path
        old_backend.close(stop_services=False)
        assert old_sock is not None and not old_sock.exists()
        res2 = reconnected.execute("echo RECONNECTED_OK")
        assert res2.exit_code == 0 and "RECONNECTED_OK" in res2.output

        # Secret never leaked to ssh.json or runtime dir files.
        ssh_json = cfg_dir / "ssh.json"
        if ssh_json.exists():
            assert ephemeral_sshd.user_key_passphrase not in ssh_json.read_text(encoding="utf-8")
        for p in manager.runtime_dir.rglob("*"):
            if p.is_file():
                assert ephemeral_sshd.user_key_passphrase not in p.read_text(encoding="utf-8", errors="ignore")
    finally:
        old_sock_final = manager.active_backend.connection.socket_path if manager.active_backend else None
        manager.disconnect(stop_services=False)
        if old_sock_final is not None:
            assert not old_sock_final.exists()
            assert not old_sock_final.parent.exists()


@pytest.mark.parametrize("mode", ["restricted", "full-access"])
@pytest.mark.parametrize("network", [False, True])
@pytest.mark.parametrize("placement", ["config_run", "xdg_fallback", "tmp_fallback"])
def test_sandbox_cannot_access_askpass_or_controlmaster_even_when_already_running(
    ephemeral_sshd: EphemeralSSHD,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    network: bool,
    placement: str,
) -> None:
    """Neither restricted nor full-access (online or offline, pre-running bg or concurrent) can reach host SSH sockets."""
    if placement == "config_run":
        short_base = Path(tempfile.mkdtemp(prefix="da-c-"))
        cfg_dir = short_base / "cfg"
    elif placement == "xdg_fallback":
        short_base = None
        xdg_dir = Path(tempfile.mkdtemp(prefix="da-xdg-"))
        xdg_dir.chmod(0o700)
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(xdg_dir))
        cfg_dir = tmp_path / ("a" * 55) / "cfg"
    else:
        short_base = None
        xdg_dir = None
        monkeypatch.setenv("XDG_RUNTIME_DIR", "")
        cfg_dir = tmp_path / ("b" * 55) / "cfg"

    ws = tmp_path / "ws"
    ws.mkdir()
    expected_rt = private_runtime_dir(cfg_dir)
    if placement == "config_run":
        assert expected_rt == cfg_dir.resolve() / "run"
    elif placement == "xdg_fallback":
        assert xdg_dir is not None and expected_rt.parent == xdg_dir
    else:
        assert expected_rt.parent == Path("/tmp") and expected_rt.name.startswith(f".da-rt-{os.getuid()}-")

    sandbox = _open_sandbox(ws, mode=mode, config_dir=cfg_dir)
    token = set_execute_network(network)
    try:
        # 1. Start a persistent background probe inside the sandbox BEFORE SSH auth even begins.
        bg_out = ws / "bg_probe.txt"
        probe_py = ws / "bg_probe.py"
        probe_py.write_text(
            "import os, time\n"
            f"p = {str(expected_rt)!r}\n"
            "res = []\n"
            "for _ in range(30):\n"
            "    try:\n"
            "        res.append(str(os.listdir(p)))\n"
            "    except Exception as exc:\n"
            "        res.append(type(exc).__name__)\n"
            "    time.sleep(0.05)\n"
            f"open({str(bg_out)!r}, 'w', encoding='utf-8').write('\\n'.join(res) + '\\n')\n",
            encoding="utf-8",
        )
        bg_resp = sandbox.execute(f"python3 {probe_py}", yield_time=0.05)
        assert bg_resp.running or bg_resp.exit_code == 0, bg_resp.output

        # 2. While the background sandbox command is running, open AskPass + real SSH ControlMaster.
        profile = SSHHostProfile(
            alias="target",
            host="127.0.0.1",
            port=ephemeral_sshd.port,
            user=ephemeral_sshd.user,
            identity_file=str(ephemeral_sshd.user_key_encrypted),
        )
        conn = SSHConnection(profile, known_hosts=ephemeral_sshd.known_hosts, config_dir=cfg_dir)
        try:
            with AskPassSession(lambda _p: ephemeral_sshd.user_key_passphrase, config_dir=cfg_dir) as ap:
                ap_sock = ap.env_overlay()["DEEP_AGENT_ASKPASS_SOCK"]
                # Foreground sandbox probe during live AskPass session.
                steal = sandbox.execute(
                    f"python3 -c \"import socket; s=socket.socket(socket.AF_UNIX); "
                    f"s.connect({ap_sock!r}); print('CONNECTED')\""
                )
                assert steal.exit_code != 0
                assert "CONNECTED" not in steal.output
                assert ephemeral_sshd.user_key_passphrase not in steal.output
                assert ap.prompt_count == 0

                # Real SSH auth succeeds through the isolated AskPass socket.
                conn.start(askpass=ap)

            assert conn.is_alive() and conn.check_alive()
            cm_sock = str(conn.socket_path)

            # 3. Sandbox cannot hijack ControlMaster (neither foreground nor concurrent thread).
            hijack_results: list[tuple[int | None, str]] = []

            def _concurrent_hijack() -> None:
                tok = set_execute_network(network)
                try:
                    r = sandbox.execute(
                        f"ssh -S {cm_sock} -o BatchMode=yes -o ConnectTimeout=2 127.0.0.1 echo HIJACKED"
                    )
                    hijack_results.append((r.exit_code, r.output))
                finally:
                    reset_execute_network(tok)

            t1 = threading.Thread(target=_concurrent_hijack)
            t2 = threading.Thread(target=_concurrent_hijack)
            t1.start()
            t2.start()
            t1.join(timeout=15.0)
            t2.join(timeout=15.0)
            assert len(hijack_results) == 2
            for code, out in hijack_results:
                assert code != 0
                assert "HIJACKED" not in out

            # 4. File tools cannot inspect runtime_dir either.
            assert sandbox.ls(str(expected_rt)).error is not None
            assert sandbox.read(cm_sock).error is not None
        finally:
            conn.close()

        # Wait for background probe file and confirm every sample failed (PermissionError / FileNotFoundError).
        for _ in range(80):
            if bg_out.exists() and bg_out.stat().st_size > 0:
                break
            time.sleep(0.05)
        assert bg_out.exists(), "background probe did not finish writing output"
        lines = [ln for ln in bg_out.read_text(encoding="utf-8").splitlines() if ln]
        assert len(lines) == 30
        assert all(ln in {"PermissionError", "FileNotFoundError"} for ln in lines), lines
    finally:
        reset_execute_network(token)
        _close_sandbox(sandbox)
        if short_base is not None:
            shutil.rmtree(short_base, ignore_errors=True)
        if placement == "xdg_fallback" and xdg_dir is not None:
            shutil.rmtree(xdg_dir, ignore_errors=True)
        if placement == "tmp_fallback":
            shutil.rmtree(expected_rt, ignore_errors=True)


def test_askpass_rejects_missing_token_wrong_token_and_non_descendant_peer(tmp_path: Path) -> None:
    """Defense-in-depth: AskPass refuses callers missing token, with wrong token, or outside host process ancestry."""
    cfg_dir = tmp_path / "cfg"
    handler_calls: list[str] = []

    def _handler(prompt: str) -> str | None:
        handler_calls.append(prompt)
        return "TOP_SECRET_CRED"

    with AskPassSession(_handler, config_dir=cfg_dir) as ap:
        overlay = ap.env_overlay()
        sock_path = overlay["DEEP_AGENT_ASKPASS_SOCK"]
        token = overlay["DEEP_AGENT_ASKPASS_TOKEN"]
        helper_path = Path(overlay["SSH_ASKPASS"])

        # Token must NOT be written into ask.sh on disk.
        assert token not in helper_path.read_text(encoding="utf-8")

        # 1. Raw prompt without token -> rejected without calling handler.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(sock_path)
            s.sendall(b"Enter passphrase:\n")
            s.shutdown(socket.SHUT_WR)
            assert s.recv(4096) == b"0"

        # 2. Wrong token -> rejected without calling handler.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(sock_path)
            s.sendall(b'{"token":"wrong","prompt":"Enter passphrase:"}\n')
            s.shutdown(socket.SHUT_WR)
            assert s.recv(4096) == b"0"

        # 3. Non-descendant same-UID process (double-forked orphan reparented to PID 1/subreaper)
        #    EVEN WITH the valid token -> rejected by peer ancestry verification!
        orphan_result = tmp_path / "orphan_res.txt"
        orphan_script = (
            "import json, os, socket, sys\n"
            "if os.fork() > 0: os._exit(0)\n"
            "os.setsid()\n"
            "if os.fork() > 0: os._exit(0)\n"
            "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
            f"s.connect({sock_path!r})\n"
            f"s.sendall((json.dumps({{'token': {token!r}, 'prompt': 'Enter passphrase:'}}) + '\\n').encode())\n"
            "s.shutdown(socket.SHUT_WR)\n"
            "data = s.recv(4096)\n"
            "s.close()\n"
            f"open({str(orphan_result)!r}, 'wb').write(data)\n"
            "os._exit(0)\n"
        )
        subprocess.run([sys.executable, "-c", orphan_script], check=True)
        for _ in range(50):
            if orphan_result.exists() and orphan_result.stat().st_size > 0:
                break
            time.sleep(0.05)
        assert orphan_result.read_bytes() == b"0"
        assert handler_calls == []
        assert ap.prompt_count == 0

        # 4. Legitimate child process via ask.sh with env_overlay -> succeeds!
        ok = subprocess.run(
            [str(helper_path), "Enter passphrase for key:"],
            env={**os.environ, **overlay},
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok.returncode == 0
        assert ok.stdout == "TOP_SECRET_CRED"
        assert handler_calls == ["Enter passphrase for key:"]


def test_extra_mounts_cannot_expose_private_runtime_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Extra mounts in restricted or full-access cannot expose or uncover the host private runtime dir."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", "")
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg_dir = tmp_path / ("c" * 55) / "cfg"
    rt_dir = ensure_private_runtime_dir(cfg_dir)
    try:
        for mode in ("restricted", "full-access"):
            bad_cfg = SandboxConfig(
                workspace=ws,
                mode=mode,
                protected_config_dir=cfg_dir,
                extra_read_only_mounts=(BindMount(rt_dir, "/mnt/rt"),),
            )
            with pytest.raises(ValueError, match="protected path"):
                select_backend(replace(bad_cfg, bwrap_path="/bin/true"), check=False)
    finally:
        shutil.rmtree(rt_dir, ignore_errors=True)


def test_ssh_connection_cleanup_on_timeout_auth_reject_and_abnormal_interrupt(
    ephemeral_sshd: EphemeralSSHD, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Timeout, rejected auth, and KeyboardInterrupt during start() all clean up master proc and socket dir."""
    cfg_dir = tmp_path / "cfg"
    rt_dir = ensure_private_runtime_dir(cfg_dir)

    # 1. Wrong passphrase -> SSHAuthRequiredError, no leaked sockets or askpass dirs.
    profile = SSHHostProfile(
        alias="badauth",
        host="127.0.0.1",
        port=ephemeral_sshd.port,
        user=ephemeral_sshd.user,
        identity_file=str(ephemeral_sshd.user_key_encrypted),
    )
    conn_auth = SSHConnection(profile, known_hosts=ephemeral_sshd.known_hosts, config_dir=cfg_dir, connect_timeout=5.0)
    with AskPassSession(lambda _p: "definitely-wrong-passphrase", config_dir=cfg_dir) as ap:
        with pytest.raises(SSHAuthRequiredError):
            conn_auth.start(askpass=ap)
    assert conn_auth.closed is True
    assert list(rt_dir.glob("cm-*")) == []
    assert list(rt_dir.glob("ap-*")) == []
    assert "definitely-wrong-passphrase" not in conn_auth.last_error

    # 2. Timeout -> SSHError, master process terminated & socket dir removed.
    slow_ssh = tmp_path / "slow_ssh.sh"
    slow_ssh.write_text("#!/bin/sh\nsleep 30\n", encoding="utf-8")
    slow_ssh.chmod(0o755)
    conn_to = SSHConnection(profile, ssh_bin=str(slow_ssh), config_dir=cfg_dir, connect_timeout=0.4)
    with pytest.raises(SSHError, match="timed out"):
        conn_to.start(timeout=0.4)
    assert conn_to.closed is True
    assert conn_to._master is not None and conn_to._master.poll() is not None
    assert list(rt_dir.glob("cm-*")) == []

    # 3. Abnormal KeyboardInterrupt while polling start() -> master process killed & socket dir removed.
    conn_kb = SSHConnection(profile, ssh_bin=str(slow_ssh), config_dir=cfg_dir, connect_timeout=5.0)
    real_sleep = time.sleep
    triggered = False

    def _interrupt_once(secs: float) -> None:
        nonlocal triggered
        if not triggered:
            triggered = True
            raise KeyboardInterrupt("simulated ctrl-c")
        real_sleep(secs)

    monkeypatch.setattr("agent.ssh.transport.time.sleep", _interrupt_once)
    with pytest.raises(KeyboardInterrupt):
        conn_kb.start()
    assert conn_kb.closed is True
    assert conn_kb._master is not None and conn_kb._master.poll() is not None
    assert list(rt_dir.glob("cm-*")) == []
