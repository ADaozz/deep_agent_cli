"""Phase 7 real OpenSSH server integration matrix (remaining Section 10 scenarios)."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import socket
import subprocess
import time

import pytest

from agent.secrets.store import SecretStore
from agent.ssh.askpass import AskPassSession, _key_fingerprints
from agent.ssh.config import SSHHostProfile
from agent.ssh.manager import SSHManager
from agent.ssh.transport import SSHAuthRequiredError, SSHConnection, SSHError
from tests.test_ssh_real_sshd_integration import (
    EphemeralSSHD,
    _free_tcp_port,
    _start_tcp_echo_server,
    start_ephemeral_sshd,
)


def _start_password_prompt_sshd(root: Path) -> tuple[subprocess.Popen[bytes], int, str, Path]:
    """Start a real unprivileged sshd advertising ONLY password auth to verify real ssh AskPass password wire flow."""
    root.mkdir(parents=True, exist_ok=True)
    host_ed = root / "host_ed25519"
    subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(host_ed), "-q"], check=True)
    port = _free_tcp_port()
    user = os.environ.get("USER") or os.getlogin()
    cfg = root / "sshd_pw_config"
    cfg.write_text(
        "\n".join([
            "ListenAddress 127.0.0.1",
            f"Port {port}",
            f"HostKey {host_ed}",
            f"PidFile {root / 'sshd_pw.pid'}",
            "PasswordAuthentication yes",
            "KbdInteractiveAuthentication no",
            "PubkeyAuthentication no",
            "UsePAM no",
            "StrictModes no",
            f"AllowUsers {user}",
            "",
        ]),
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        ["/usr/sbin/sshd", "-D", "-e", "-f", str(cfg)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    for _ in range(80):
        if proc.poll() is not None:
            break
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                pub_parts = (root / "host_ed25519.pub").read_text(encoding="utf-8").strip().split()[:2]
                kh = root / "known_hosts"
                kh.write_text(f"[127.0.0.1]:{port} {pub_parts[0]} {pub_parts[1]}\n", encoding="utf-8")
                kh.chmod(0o600)
                return proc, port, user, kh
        except OSError:
            time.sleep(0.05)
    err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    proc.kill()
    proc.wait()
    raise RuntimeError(f"password sshd failed on port {port}: {err}")


def test_real_sshd_plain_pubkey_tofu_known_host_and_host_key_changed(tmp_path: Path) -> None:
    """Real sshd: TOFU first connect -> plain pubkey auth -> known host -> host key changed rejected."""
    s1 = start_ephemeral_sshd(tmp_path / "sshd1")
    cfg_dir = tmp_path / "cfg"
    ws = tmp_path / "ws"
    remote_dir = tmp_path / "remote"
    ws.mkdir()
    remote_dir.mkdir()
    kh = tmp_path / "known_hosts"
    secrets = SecretStore(cfg_dir)
    manager = SSHManager(config_dir=cfg_dir, secret_store=secrets, local_workspace=ws, known_hosts=kh)
    profile = SSHHostProfile(
        alias="plainbox", host="127.0.0.1", port=s1.port, user=s1.user,
        remote_dir=str(remote_dir), identity_file=str(s1.user_key_plain),
    )
    try:
        # 1. First TOFU: unknown host -> trust writes known_hosts entry.
        st1 = manager.check_host_key(profile)
        assert st1.status == "unknown"
        trusted = manager.trust_host_key(st1, profile)

        # 2. Known host status is now trusted; plain pubkey auth succeeds without AskPass secret.
        st2 = manager.check_host_key(trusted)
        assert st2.status == "trusted" and st2.fingerprint == st1.fingerprint
        backend = manager.prepare_connection(trusted, session_id="s-plain", verified_fingerprint=st2.fingerprint)
        manager.commit_active_backend(backend, session_id="s-plain")
        assert backend.execute("echo PLAIN_PUBKEY_OK").exit_code == 0

        # Protected local path guard on SFTP upload refuses config_dir and runtime_dir!
        cfg_dir.mkdir(parents=True, exist_ok=True)
        secret_file = cfg_dir / "leak.txt"
        secret_file.write_text("do-not-upload", encoding="utf-8")
        with pytest.raises(PermissionError):
            backend.upload_local_file(str(secret_file), str(remote_dir / "leak.txt"))
        manager.disconnect(stop_services=False)

        # 3. Host key changed on the same host:port -> check_host_key reports mismatch & prepare_connection rejects!
        port = s1.port
        s1.stop()
        new_host_key = tmp_path / "new_host_ed25519"
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(new_host_key), "-q"], check=True)
        cfg2 = tmp_path / "sshd_rotated_cfg"
        cfg2.write_text(
            "\n".join([
                "ListenAddress 127.0.0.1",
                f"Port {port}",
                f"HostKey {new_host_key}",
                f"PidFile {tmp_path / 'sshd_rot.pid'}",
                f"AuthorizedKeysFile {s1.root / 'authorized_keys'}",
                "PasswordAuthentication no",
                "KbdInteractiveAuthentication no",
                "PubkeyAuthentication yes",
                "UsePAM no",
                "StrictModes no",
                f"AllowUsers {s1.user}",
                "",
            ]),
            encoding="utf-8",
        )
        proc2 = subprocess.Popen(
            ["/usr/sbin/sshd", "-D", "-e", "-f", str(cfg2)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            for _ in range(80):
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.05)
            st_changed = manager.check_host_key(trusted)
            assert st_changed.status == "changed"
            with pytest.raises(SSHError):
                manager.prepare_connection(trusted, session_id="s-plain")
        finally:
            proc2.terminate()
            proc2.wait(timeout=5.0)
    finally:
        manager.disconnect(stop_services=False)
        s1.stop()
        assert list(manager.runtime_dir.glob("cm-*")) == []
        assert list(manager.runtime_dir.glob("ap-*")) == []


def test_real_sshd_password_auth_askpass_wire_handshake_and_cleanup(tmp_path: Path) -> None:
    """Real /usr/bin/ssh <-> real /usr/sbin/sshd password prompt hits isolated AskPass with auth_kind=password and cleans up."""
    proc, port, user, kh = _start_password_prompt_sshd(tmp_path / "sshd_pw")
    cfg_dir = tmp_path / "cfg"
    ws = tmp_path / "ws"
    ws.mkdir()
    fake_pw = "fictional_ssh_pw_040_xyz"
    secrets = SecretStore(cfg_dir)
    manager = SSHManager(config_dir=cfg_dir, secret_store=secrets, local_workspace=ws, known_hosts=kh)
    fp = _key_fingerprints([kh.read_text(encoding="utf-8").strip()])[0][0]
    profile = SSHHostProfile(
        alias="pwbox", host="127.0.0.1", port=port, user=user,
        remote_dir=str(tmp_path), host_key_fingerprint=fp, source="saved",
    )
    try:
        # 1. With no stored password, real ssh triggers real password prompt -> SSHAuthRequiredError(auth_kind="password").
        with pytest.raises(SSHAuthRequiredError) as exc_info:
            manager.prepare_connection(profile, session_id="s-pw", verified_fingerprint=fp)
        assert exc_info.value.auth_kind == "password"
        assert "password" in exc_info.value.prompt.lower()

        # 2. Supplying fictional password delivers it over isolated AskPass to real ssh -> real sshd rejects
        #    (non-root sshd cannot verify /etc/shadow without root), password never leaks to error/disk, and sockets clean up.
        seen_prompts: list[str] = []
        conn = SSHConnection(
            profile,
            known_hosts=kh,
            pinned_known_hosts_lines=(kh.read_text(encoding="utf-8").strip(),),
            config_dir=cfg_dir,
            connect_timeout=5.0,
        )

        def _pw_handler(prompt: str) -> str | None:
            seen_prompts.append(prompt)
            return fake_pw if len(seen_prompts) == 1 else None

        with AskPassSession(_pw_handler, config_dir=cfg_dir) as ap:
            with pytest.raises(SSHAuthRequiredError) as exc2:
                conn.start(askpass=ap)
        assert len(seen_prompts) >= 1 and "password" in seen_prompts[0].lower()
        assert exc2.value.auth_kind == "password"
        assert fake_pw not in conn.last_error
        assert fake_pw not in str(exc2.value)
        assert conn.closed is True
        assert list(manager.runtime_dir.glob("cm-*")) == []
        assert list(manager.runtime_dir.glob("ap-*")) == []
    finally:
        proc.terminate()
        proc.wait(timeout=5.0)


def test_real_sshd_auto_reconnect_on_master_drop_and_clean_failure_on_server_down(tmp_path: Path) -> None:
    """Killing ControlMaster mid-session auto-reconnects transparently and restores port forwards; stopping sshd fails cleanly."""
    server = start_ephemeral_sshd(tmp_path / "sshd")
    cfg_dir = tmp_path / "cfg"
    ws = tmp_path / "ws"
    remote_dir = tmp_path / "remote"
    ws.mkdir()
    remote_dir.mkdir()
    secrets = SecretStore(cfg_dir)
    manager = SSHManager(config_dir=cfg_dir, secret_store=secrets, local_workspace=ws, known_hosts=server.known_hosts)
    profile = SSHHostProfile(
        alias="dropzone", host="127.0.0.1", port=server.port, user=server.user,
        remote_dir=str(remote_dir), identity_file=str(server.user_key_encrypted),
    )
    echo_port, stop_echo, echo_thread = _start_tcp_echo_server()
    fwd_port = _free_tcp_port()
    try:
        backend = manager.prepare_connection(
            profile, session_id="s-drop", secret=server.user_key_passphrase, save_storage="session",
        )
        manager.commit_active_backend(backend, session_id="s-drop")
        manager.forward_port(fwd_port, echo_port)

        assert backend.execute("echo BEFORE_DROP").exit_code == 0
        old_conn = backend.connection
        old_master_pid = old_conn._master.pid if old_conn._master is not None else None
        assert old_master_pid is not None

        # Simulate sudden network/master drop by SIGKILLing ControlMaster and worker!
        os.kill(old_master_pid, signal.SIGKILL)
        old_conn._master.wait(timeout=5.0)
        assert not old_conn.is_alive()

        # Next execute() MUST transparently trigger _attempt_silent_reconnect(), restore worker & port forward, and succeed!
        recovered = backend.execute("echo AFTER_AUTO_RECONNECT", timeout=15)
        assert recovered.exit_code == 0, recovered.output
        assert "AFTER_AUTO_RECONNECT" in recovered.output
        assert backend.connection is not old_conn
        assert backend.connection.is_alive()
        assert not backend.disconnected

        # Port forward was restored automatically!
        with socket.create_connection(("127.0.0.1", fwd_port), timeout=5.0) as client:
            client.sendall(b"after-reconnect")
            assert client.recv(4096) == b"ECHO:after-reconnect"

        # Now stop sshd completely AND kill current ControlMaster -> next execute fails cleanly without hanging!
        server.stop()
        cur_master = backend.connection._master
        if cur_master is not None and cur_master.poll() is None:
            cur_master.kill()
            cur_master.wait(timeout=5.0)
        down_res = backend.execute("echo SHOULD_FAIL", timeout=10)
        assert down_res.exit_code != 0
        assert "disconnected" in down_res.output.lower()
        assert backend.disconnected is True
    finally:
        stop_echo.set()
        echo_thread.join(timeout=2.0)
        manager.disconnect(stop_services=False)
        server.stop()
        assert list(manager.runtime_dir.glob("cm-*")) == []
        assert list(manager.runtime_dir.glob("ap-*")) == []


def test_real_sshd_remote_init_failure_cleans_up_master_and_sockets(tmp_path: Path) -> None:
    """When remote worker initialization fails (bad remote_dir), prepare_connection closes ControlMaster and cleans sockets."""
    server = start_ephemeral_sshd(tmp_path / "sshd")
    cfg_dir = tmp_path / "cfg"
    ws = tmp_path / "ws"
    ws.mkdir()
    missing_remote = tmp_path / "definitely_does_not_exist_remote_dir"
    secrets = SecretStore(cfg_dir)
    manager = SSHManager(config_dir=cfg_dir, secret_store=secrets, local_workspace=ws, known_hosts=server.known_hosts)
    profile = SSHHostProfile(
        alias="initfail", host="127.0.0.1", port=server.port, user=server.user,
        remote_dir=str(missing_remote), identity_file=str(server.user_key_plain),
    )
    try:
        with pytest.raises(SSHError):
            manager.prepare_connection(profile, session_id="s-initfail")
        # Zero leaked cm-* or ap-* directories in private runtime dir!
        assert list(manager.runtime_dir.glob("cm-*")) == []
        assert list(manager.runtime_dir.glob("ap-*")) == []
    finally:
        manager.disconnect(stop_services=False)
        server.stop()
