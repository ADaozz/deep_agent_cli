"""Phase 7 real OpenSSH server integration matrix (remaining Section 10 scenarios)."""

from __future__ import annotations

from dataclasses import replace
import logging
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time

import pytest

from agent.secrets.store import SecretAccessError, SecretStore
from agent.ssh.askpass import AskPassSession
from agent.ssh.config import SSHHostProfile
from agent.ssh.known_hosts import _key_fingerprints
from agent.ssh.manager import SSHManager
from agent.ssh.transport import SSHAuthRequiredError, SSHConnection, SSHDisconnectedError, SSHError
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


# ---------------------------------------------------------------------------
# Phase 4 — Isolated Docker OpenSSH server: full 12-scenario real password &
#           keyboard-interactive authentication verification matrix
# ---------------------------------------------------------------------------

def _wait_tcp(port: int, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def _docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        r = subprocess.run(["docker", "info"], capture_output=True, timeout=5.0, check=False)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def test_real_sshd_password_auth_full_matrix_isolated_container(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """Real OpenSSH password & PAM keyboard-interactive 12-scenario matrix inside an isolated ephemeral container."""
    require = os.environ.get("REQUIRE_DOCKER_SSH_TEST") == "1"
    if not _docker_available():
        if require:
            pytest.fail("Docker daemon required when REQUIRE_DOCKER_SSH_TEST=1")
        pytest.skip("Docker daemon unavailable for isolated real-password sshd verification")

    pw_port = _free_tcp_port()
    kbd_port = _free_tcp_port()
    while kbd_port == pw_port:
        kbd_port = _free_tcp_port()

    user = "sshtest"
    pw_v1 = "FictionalRC1Pass!2026a"
    pw_v2 = "FictionalRC1Rotated!2026b"
    pw_wrong = "FictionalWrongPass!9999z"
    key_passphrase = "FictionalKeyPassphrase!040"
    container_name = f"da-rc1-sshd-{os.getpid()}-{time.monotonic_ns()}"

    # Generate fictional client keypair (encrypted) + unrelated decoy key on host tmp_path.
    enc_key = tmp_path / "client_enc_ed25519"
    decoy_key = tmp_path / "client_decoy_ed25519"
    subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", key_passphrase, "-f", str(enc_key), "-q"], check=True)
    subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "decoy-pass", "-f", str(decoy_key), "-q"], check=True)
    enc_pub = (tmp_path / "client_enc_ed25519.pub").read_text(encoding="utf-8").strip()

    bootstrap_script = f"""set -e
apk add --no-cache openssh-server openssh-server-pam openssh-sftp-server >/dev/null
adduser -D -s /bin/sh {user}
echo '{user}:{pw_v1}' | chpasswd
mkdir -p /home/{user}/work /home/{user}/.ssh /etc/ssh_test
printf '%s\\n' '{enc_pub}' > /home/{user}/.ssh/authorized_keys
chown -R {user}:{user} /home/{user}
chmod 700 /home/{user}/.ssh
chmod 600 /home/{user}/.ssh/authorized_keys
ssh-keygen -t ed25519 -N '' -f /etc/ssh_test/host_pw_ed25519 -q
ssh-keygen -t ed25519 -N '' -f /etc/ssh_test/host_kbd_ed25519 -q
cat >/etc/ssh_test/sshd_pw.conf <<EOF
ListenAddress 127.0.0.1
Port {pw_port}
HostKey /etc/ssh_test/host_pw_ed25519
PidFile /etc/ssh_test/sshd_pw.pid
AuthorizedKeysFile /home/{user}/.ssh/authorized_keys
PasswordAuthentication yes
KbdInteractiveAuthentication no
PubkeyAuthentication yes
UsePAM no
StrictModes no
PerSourcePenalties no
Subsystem sftp /usr/lib/ssh/sftp-server
AllowUsers {user}
EOF
cat >/etc/ssh_test/sshd_kbd.conf <<EOF
ListenAddress 127.0.0.1
Port {kbd_port}
HostKey /etc/ssh_test/host_kbd_ed25519
PidFile /etc/ssh_test/sshd_kbd.pid
PasswordAuthentication no
KbdInteractiveAuthentication yes
PubkeyAuthentication no
UsePAM yes
StrictModes no
PerSourcePenalties no
Subsystem sftp /usr/lib/ssh/sftp-server
AllowUsers {user}
EOF
/usr/sbin/sshd -f /etc/ssh_test/sshd_pw.conf
/usr/sbin/sshd.pam -f /etc/ssh_test/sshd_kbd.conf
exec sleep 300
"""
    start_proc = subprocess.run(
        [
            "docker", "run", "-d", "--rm", "--name", container_name, "--network=host",
            "python:3.12-alpine", "sh", "-lc", bootstrap_script,
        ],
        capture_output=True, text=True, timeout=60.0, check=False,
    )
    if start_proc.returncode != 0:
        if require:
            pytest.fail(f"Failed to start isolated sshd container: {start_proc.stderr}")
        pytest.skip(f"Could not start isolated sshd container: {start_proc.stderr.strip()}")

    try:
        if not (_wait_tcp(pw_port, timeout=30.0) and _wait_tcp(kbd_port, timeout=30.0)):
            logs = subprocess.run(["docker", "logs", container_name], capture_output=True, text=True, check=False)
            if require:
                pytest.fail(f"Isolated sshd did not become ready:\n{logs.stdout}\n{logs.stderr}")
            pytest.skip(f"Isolated sshd container could not install/start openssh-server: {logs.stderr.strip()}")

        cfg_dir = tmp_path / "cfg"
        ws = tmp_path / "local_ws"
        ws.mkdir()
        kh = tmp_path / "known_hosts"
        ssh_cfg = tmp_path / "ssh_config"
        ssh_cfg.write_text(
            f"Host pwtarget\n"
            f"  HostName 127.0.0.1\n"
            f"  Port {pw_port}\n"
            f"  User {user}\n"
            f"  PasswordAuthentication yes\n"
            f"  KbdInteractiveAuthentication yes\n"
            f"  PubkeyAuthentication yes\n"
            f"  IdentityAgent none\n"
            f"  IdentitiesOnly yes\n"
            f"Host kbdtarget\n"
            f"  HostName 127.0.0.1\n"
            f"  Port {kbd_port}\n"
            f"  User {user}\n"
            f"  PasswordAuthentication yes\n"
            f"  KbdInteractiveAuthentication yes\n"
            f"  PubkeyAuthentication no\n"
            f"  IdentityAgent none\n"
            f"  IdentitiesOnly yes\n",
            encoding="utf-8",
        )

        secrets = SecretStore(cfg_dir)
        manager = SSHManager(
            config_dir=cfg_dir, secret_store=secrets, local_workspace=ws,
            known_hosts=kh, ssh_config_path=ssh_cfg,
        )
        pw_profile = SSHHostProfile(
            alias="pwtarget", host="pwtarget", remote_dir=f"/home/{user}/work", source="saved",
        )
        manager.add_profile(pw_profile)

        # TOFU trust host key for pwtarget.
        st_pw = manager.check_host_key(pw_profile)
        assert st_pw.status == "unknown"
        pw_profile = manager.trust_host_key(st_pw, pw_profile)
        pw_fp = st_pw.fingerprint

        with caplog.at_level(logging.DEBUG):
            # --- Scenario 2: Wrong password -> safely rejected, zero residual sockets/procs/plaintext ---
            with pytest.raises(SSHAuthRequiredError) as wrong_exc:
                manager.prepare_connection(
                    pw_profile, session_id="s-rc1", secret=pw_wrong,
                    secret_kind="password", verified_fingerprint=pw_fp,
                )
            assert pw_wrong not in str(wrong_exc.value)
            assert list(manager.runtime_dir.glob("cm-*")) == []
            assert list(manager.runtime_dir.glob("ap-*")) == []

            # --- Scenario 1: Correct password -> REAL password login succeeds! (also saves for Scenario 3) ---
            backend = manager.prepare_connection(
                pw_profile, session_id="s-rc1", secret=pw_v1, secret_kind="password",
                save_storage="session", verified_fingerprint=pw_fp,
            )
            manager.commit_active_backend(backend, session_id="s-rc1")
            try:
                res1 = backend.execute("echo REAL_PASSWORD_LOGIN_OK && id -un")
                assert res1.exit_code == 0, res1.output
                assert "REAL_PASSWORD_LOGIN_OK" in res1.output
                assert user in res1.output
                assert pw_v1 not in res1.output

                # Check live ControlMaster process /proc/<pid>/cmdline contains ZERO password plaintext!
                master = backend.connection._master
                assert master is not None
                cmdline = Path(f"/proc/{master.pid}/cmdline").read_bytes().decode("utf-8", "replace")
                assert pw_v1 not in cmdline

                # --- Scenario 11: SFTP upload & download preserving connection identity ---
                up_src = ws / "rc1_up.txt"
                up_src.write_text("rc1-sftp-password-payload\n", encoding="utf-8")
                remote_file = f"/home/{user}/work/rc1_up.txt"
                assert backend.connection.upload_file(up_src, remote_file) == len("rc1-sftp-password-payload\n")
                dn_dst = ws / "rc1_dn.txt"
                assert backend.connection.download_file(remote_file, dn_dst) == len("rc1-sftp-password-payload\n")
                assert dn_dst.read_text(encoding="utf-8") == "rc1-sftp-password-payload\n"

                # --- Scenario 10: ControlMaster drop -> silent auto-reconnect using saved password! ---
                old_conn = backend.connection
                assert old_conn._master is not None
                os.kill(old_conn._master.pid, signal.SIGKILL)
                old_conn._master.wait(timeout=5.0)
                assert not old_conn.is_alive()
                # Also prove SFTP refuses silent fallback on dead old_conn!
                with pytest.raises(SSHDisconnectedError):
                    old_conn._run_sftp_batch("pwd\n", timeout=5.0)
                res_reconn = backend.execute("echo RECONNECTED_WITH_SAVED_PW", timeout=15)
                assert res_reconn.exit_code == 0, res_reconn.output
                assert "RECONNECTED_WITH_SAVED_PW" in res_reconn.output
                assert backend.connection is not old_conn and backend.connection.is_alive()
            finally:
                manager.disconnect(stop_services=False)

            # --- Scenario 3: Saved password auto-authenticates under bound contract ---
            saved_profile = manager.store.load()[0]["pwtarget"]
            backend_saved = manager.prepare_connection(saved_profile, session_id="s-rc1", verified_fingerprint=pw_fp)
            try:
                assert backend_saved.execute("echo SAVED_PW_AUTO_OK").exit_code == 0
            finally:
                backend_saved.close(stop_services=False)

            # --- Scenario 5: Credential rotation -> updates container password + rotate_secret -> uses new value ---
            subprocess.run(
                ["docker", "exec", container_name, "sh", "-lc", f"echo '{user}:{pw_v2}' | chpasswd"],
                check=True, capture_output=True, timeout=10.0,
            )
            cred_ref = saved_profile.default_credential_ref()
            secrets.rotate_secret(cred_ref, pw_v2, storage="session", session_id="s-rc1")
            backend_rot = manager.prepare_connection(saved_profile, session_id="s-rc1", verified_fingerprint=pw_fp)
            try:
                res_rot = backend_rot.execute("echo ROTATED_PW_OK")
                assert res_rot.exit_code == 0 and "ROTATED_PW_OK" in res_rot.output
            finally:
                backend_rot.close(stop_services=False)

            # --- Scenario 7: Auth method changed -> saved password MUST NOT be reused ---
            orig_cfg_text = ssh_cfg.read_text(encoding="utf-8")
            ssh_cfg.write_text(
                orig_cfg_text.replace("PasswordAuthentication yes", "PasswordAuthentication no", 1),
                encoding="utf-8",
            )
            with pytest.raises(SSHAuthRequiredError):
                manager.prepare_connection(saved_profile, session_id="s-rc1", verified_fingerprint=pw_fp)
            ssh_cfg.write_text(orig_cfg_text, encoding="utf-8")

            # --- Scenario 4: Credential revocation -> no longer auto-authenticates ---
            assert secrets.delete_secret(cred_ref, storage="session", session_id="s-rc1") is True
            with pytest.raises(SSHAuthRequiredError):
                manager.prepare_connection(saved_profile, session_id="s-rc1", verified_fingerprint=pw_fp)

            # Re-save pw_v2 before host key rotation test (#6).
            saved_profile = manager.store_bound_credential(
                saved_profile, pw_v2, storage="session", session_id="s-rc1", auth_kind="password",
            )

            # --- Scenario 6: Host key changed on server -> refuses to submit saved password ---
            subprocess.run(
                [
                    "docker", "exec", container_name, "sh", "-lc",
                    "kill $(cat /etc/ssh_test/sshd_pw.pid) && rm -f /etc/ssh_test/host_pw_ed25519* && "
                    "ssh-keygen -t ed25519 -N '' -f /etc/ssh_test/host_pw_ed25519 -q && "
                    "/usr/sbin/sshd -f /etc/ssh_test/sshd_pw.conf",
                ],
                check=True, capture_output=True, timeout=15.0,
            )
            assert _wait_tcp(pw_port, timeout=10.0)
            st_changed = manager.check_host_key(saved_profile)
            assert st_changed.status == "changed"
            with pytest.raises(SSHError, match="HOST KEY CHANGED"):
                manager.prepare_connection(saved_profile, session_id="s-rc1", verified_fingerprint=pw_fp)

            # Update known_hosts to the new key so Scenario 8 (private key passphrase) can verify cleanly.
            kh.write_text(st_changed.key_line + "\n", encoding="utf-8")
            new_pw_fp = st_changed.fingerprint

            # --- Scenario 8: Private key passphrase -> only unlocks the authorized key ---
            key_profile = SSHHostProfile(
                alias="keytarget", host="127.0.0.1", port=pw_port, user=user,
                remote_dir=f"/home/{user}/work", identity_file=str(enc_key),
                host_key_fingerprint=new_pw_fp, source="saved",
            )
            manager.add_profile(key_profile)
            backend_key = manager.prepare_connection(
                key_profile, session_id="s-key", secret=key_passphrase, secret_kind="passphrase",
                secret_key_path=str(enc_key), save_storage="session", verified_fingerprint=new_pw_fp,
            )
            try:
                assert backend_key.execute("echo KEY_PASSPHRASE_OK").exit_code == 0
            finally:
                backend_key.close(stop_services=False)

            saved_key_prof = manager.store.load()[0]["keytarget"]
            # Reconnect with saved passphrase succeeds for enc_key:
            backend_key2 = manager.prepare_connection(saved_key_prof, session_id="s-key", verified_fingerprint=new_pw_fp)
            try:
                assert backend_key2.execute("echo SAVED_PASSPHRASE_OK").exit_code == 0
            finally:
                backend_key2.close(stop_services=False)
            # Switching profile identity_file to decoy_key MUST refuse saved passphrase!
            wrong_key_prof = replace(saved_key_prof, identity_file=str(decoy_key))
            with pytest.raises(SecretAccessError):
                manager.prepare_connection(wrong_key_prof, session_id="s-key", verified_fingerprint=new_pw_fp)

            # --- Scenario 9: Real PAM keyboard-interactive server -> saved password NEVER auto-reused, manual works! ---
            kbd_profile = SSHHostProfile(
                alias="kbdtarget", host="kbdtarget", remote_dir=f"/home/{user}/work", source="saved",
            )
            manager.add_profile(kbd_profile)
            st_kbd = manager.check_host_key(kbd_profile)
            assert st_kbd.status == "unknown"
            kbd_profile = manager.trust_host_key(st_kbd, kbd_profile)
            kbd_fp = st_kbd.fingerprint
            # Save a password credential for kbdtarget even though server ONLY offers keyboard-interactive!
            kbd_saved = manager.store_bound_credential(
                kbd_profile, pw_v2, storage="session", session_id="s-kbd", auth_kind="password",
            )
            # Auto-connect MUST NOT submit saved password to keyboard-interactive (protocol lock rejects it!).
            with pytest.raises(SSHAuthRequiredError):
                manager.prepare_connection(kbd_saved, session_id="s-kbd", verified_fingerprint=kbd_fp)
            # Manual interactive response via prompt_secret SUCCEEDS against the real PAM keyboard-interactive server!
            seen_kbd_prompts: list[str] = []
            backend_kbd = manager.prepare_connection(
                kbd_profile,
                session_id="s-kbd-manual",
                verified_fingerprint=kbd_fp,
                prompt_secret=lambda p: (seen_kbd_prompts.append(p), pw_v2)[1],
            )
            try:
                assert len(seen_kbd_prompts) >= 1
                res_kbd = backend_kbd.execute("echo MANUAL_KBDINT_OK")
                assert res_kbd.exit_code == 0 and "MANUAL_KBDINT_OK" in res_kbd.output
            finally:
                backend_kbd.close(stop_services=False)

        # --- Scenario 12: Zero plaintext leakage in logs, ssh.json, or runtime_dir, and zero leftover sockets ---
        all_secrets = (pw_v1, pw_v2, pw_wrong, key_passphrase)
        log_blob = "\n".join(rec.getMessage() for rec in caplog.records)
        for sec in all_secrets:
            assert sec not in log_blob
        ssh_json = cfg_dir / "ssh.json"
        if ssh_json.exists():
            raw_json = ssh_json.read_text(encoding="utf-8")
            for sec in all_secrets:
                assert sec not in raw_json
        assert list(manager.runtime_dir.glob("cm-*")) == []
        assert list(manager.runtime_dir.glob("ap-*")) == []
        for p in manager.runtime_dir.rglob("*"):
            if p.is_file():
                body = p.read_text(encoding="utf-8", errors="ignore")
                for sec in all_secrets:
                    assert sec not in body
    finally:
        subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, timeout=15.0, check=False)
