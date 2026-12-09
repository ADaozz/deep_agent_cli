"""Real OpenSSH integration & unit tests for Phase 2 SSH identity binding and AskPass prompt semantics."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import socket
import subprocess
import time

import pytest

from agent.secrets.store import SecretAccessError, SecretStore
from agent.ssh.askpass import AskPassSession, classify_askpass_prompt
from agent.ssh.config import SSHHostProfile
from agent.ssh.known_hosts import _key_fingerprints, check_known_host, resolve_ssh_effective_config
from agent.ssh.manager import SSHManager
from agent.ssh.transport import SSHAuthRequiredError, SSHConnection, SSHDisconnectedError, SSHError
from tests.test_ssh_real_sshd_integration import EphemeralSSHD, start_ephemeral_sshd


def _start_sshd_with_host_keys(
    root: Path,
    *,
    port: int,
    host_keys: list[Path],
    authorized_keys: Path,
    user: str,
) -> subprocess.Popen[bytes]:
    cfg = root / f"sshd_config_{port}_{time.monotonic_ns()}"
    cfg.write_text(
        "\n".join([
            "ListenAddress 127.0.0.1",
            f"Port {port}",
            *(f"HostKey {k}" for k in host_keys),
            f"PidFile {root / f'sshd_{port}.pid'}",
            f"AuthorizedKeysFile {authorized_keys}",
            "PasswordAuthentication no",
            "KbdInteractiveAuthentication no",
            "PubkeyAuthentication yes",
            "UsePAM no",
            "StrictModes no",
            "Subsystem sftp internal-sftp",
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
                return proc
        except OSError:
            time.sleep(0.05)
    err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    proc.kill()
    proc.wait()
    raise RuntimeError(f"sshd failed on port {port}: {err}")


def _stop_proc(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


# ---------------------------------------------------------------------------
# 1. AskPass prompt classification & strict credential-kind binding
# ---------------------------------------------------------------------------

def test_classify_askpass_prompt_semantics() -> None:
    p_pw = classify_askpass_prompt("alice@10.0.0.5's password:")
    assert p_pw.kind == "password"

    p_pw2 = classify_askpass_prompt("Password:")
    assert p_pw2.kind == "password"

    p_pp = classify_askpass_prompt("Enter passphrase for key '/home/alice/.ssh/id_ed25519':")
    assert p_pp.kind == "passphrase"
    assert p_pp.key_path == "/home/alice/.ssh/id_ed25519"

    p_kbd1 = classify_askpass_prompt("(alice@10.0.0.5) Password:")
    assert p_kbd1.kind == "keyboard_interactive"

    p_kbd2 = classify_askpass_prompt("Verification code:")
    assert p_kbd2.kind == "keyboard_interactive"

    p_kbd3 = classify_askpass_prompt("One-time password (OTP):")
    assert p_kbd3.kind == "keyboard_interactive"

    p_kbd4 = classify_askpass_prompt("Enter PIN for authenticator:")
    assert p_kbd4.kind == "keyboard_interactive"

    p_host = classify_askpass_prompt("Are you sure you want to continue connecting (yes/no/[fingerprint])?")
    assert p_host.kind == "host_confirm"

    p_unk = classify_askpass_prompt("Custom security question:")
    assert p_unk.kind == "unknown"


def test_saved_passphrase_never_sent_to_password_or_other_key_or_kbdint_or_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saved private-key passphrase must never leak to remote password, other key, kbd-int, host_confirm, or unknown prompts."""
    cfg_dir = tmp_path / "cfg"
    kh = tmp_path / "known_hosts"
    key_a = tmp_path / "key_a"
    key_b = tmp_path / "key_b"
    host_key = tmp_path / "host_ed"
    subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(host_key), "-q"], check=True)
    pub_parts = (tmp_path / "host_ed.pub").read_text(encoding="utf-8").strip().split()[:2]
    kh_line = f"[127.0.0.1]:22222 {pub_parts[0]} {pub_parts[1]}"
    kh.write_text(kh_line + "\n", encoding="utf-8")
    host_fp = _key_fingerprints([kh_line])[0][0]

    secrets = SecretStore(cfg_dir)
    manager = SSHManager(config_dir=cfg_dir, secret_store=secrets, local_workspace=tmp_path, known_hosts=kh)
    profile = SSHHostProfile(
        alias="promptbox", host="127.0.0.1", port=22222, user="neo",
        identity_file=str(key_a), host_key_fingerprint=host_fp, source="saved",
    )
    resolved = manager.resolve_effective_config(profile)
    # Save passphrase specifically for key_a!
    saved = manager.store_bound_credential(
        profile, "LOCAL_KEY_A_PASSPHRASE", storage="session", session_id="s1",
        resolved=resolved, auth_kind="passphrase", key_path=str(key_a),
    )

    def _run_fake_ssh_prompt(prompt_text: str) -> tuple[str | None, Exception | None]:
        captured: list[str] = []
        fake_ssh = tmp_path / f"fake_ssh_{time.monotonic_ns()}.sh"
        fake_ssh.write_text(
            "#!/bin/sh\n"
            f"OUT=$(\"$SSH_ASKPASS\" \"{prompt_text}\")\n"
            "RC=$?\n"
            "if [ \"$RC\" = \"0\" ] && [ -n \"$OUT\" ]; then\n"
            f"  printf '%s' \"$OUT\" > {tmp_path / 'received.txt'}\n"
            "  echo 'Permission denied (publickey,password).' >&2\n"
            "  exit 255\n"
            "fi\n"
            "echo 'Permission denied (publickey,password).' >&2\n"
            "exit 255\n",
            encoding="utf-8",
        )
        fake_ssh.chmod(0o755)
        rec_file = tmp_path / "received.txt"
        rec_file.unlink(missing_ok=True)
        orig_cls = SSHConnection
        monkeypatch.setattr(
            "agent.ssh.manager.SSHConnection",
            lambda p, **kw: orig_cls(p, ssh_bin=str(fake_ssh), connect_timeout=5.0, **kw),
        )
        # Skip live ssh-keyscan in check_known_host since port 22222 is fake.
        monkeypatch.setattr("agent.ssh.known_hosts._scan_host_keys", lambda *a, **k: [])
        exc_caught: Exception | None = None
        try:
            manager.prepare_connection(saved, session_id="s1", verified_fingerprint=host_fp)
        except Exception as exc:  # noqa: BLE001
            exc_caught = exc
        val = rec_file.read_text(encoding="utf-8") if rec_file.exists() else None
        return val, exc_caught

    # 1. Exact matching passphrase prompt for key_a -> receives passphrase!
    val_ok, _ = _run_fake_ssh_prompt(f"Enter passphrase for key '{key_a}':")
    assert val_ok == "LOCAL_KEY_A_PASSPHRASE"

    # 2. Remote server password prompt -> MUST NOT leak local key passphrase!
    val_pw, exc_pw = _run_fake_ssh_prompt("neo@127.0.0.1's password:")
    assert val_pw is None
    assert isinstance(exc_pw, SecretAccessError)

    # 3. Passphrase prompt for DIFFERENT key_b -> MUST NOT send key_a's passphrase!
    val_kb, exc_kb = _run_fake_ssh_prompt(f"Enter passphrase for key '{key_b}':")
    assert val_kb is None
    assert isinstance(exc_kb, SecretAccessError)

    # 4. Keyboard-interactive challenge -> MUST NOT submit saved passphrase!
    val_ki, exc_ki = _run_fake_ssh_prompt("(neo@127.0.0.1) Verification code:")
    assert val_ki is None
    assert isinstance(exc_ki, SSHAuthRequiredError)
    assert exc_ki.auth_kind == "keyboard_interactive"

    # 5. Host key confirmation prompt -> MUST NOT submit anything!
    val_hc, exc_hc = _run_fake_ssh_prompt("Are you sure you want to continue connecting (yes/no/[fingerprint])?")
    assert val_hc is None
    assert isinstance(exc_hc, SSHAuthRequiredError)
    assert exc_hc.auth_kind == "host_confirm"

    # 6. Unknown prompt -> MUST NOT submit saved passphrase!
    val_un, exc_un = _run_fake_ssh_prompt("Enter corporate badge PIN:")
    assert val_un is None
    assert isinstance(exc_un, SSHAuthRequiredError)


# ---------------------------------------------------------------------------
# 2. Real sshd: multi-key host, key rotation, pinned known_hosts enforcement
# ---------------------------------------------------------------------------

def test_real_sshd_multi_key_pinning_and_rotation_rejection(tmp_path: Path) -> None:
    """OpenSSH must enforce the exact pinned host key before AskPass even when other keys exist in known_hosts."""
    server = start_ephemeral_sshd(tmp_path / "sshd", extra_host_keys=("rsa",))
    try:
        cfg_dir = tmp_path / "cfg"
        ws = tmp_path / "ws"
        remote_dir = tmp_path / "remote"
        ws.mkdir()
        remote_dir.mkdir()

        # Append the server's RSA host key to known_hosts too (host now has TWO trusted keys in known_hosts).
        rsa_pub_parts = (server.root / "host_extra_1_rsa.pub").read_text(encoding="utf-8").strip().split()[:2]
        rsa_line = f"[127.0.0.1]:{server.port} {rsa_pub_parts[0]} {rsa_pub_parts[1]}"
        server.known_hosts.write_text(server.host_pub_ed25519 + "\n" + rsa_line + "\n", encoding="utf-8")

        ed_fp = _key_fingerprints([server.host_pub_ed25519])[0][0]
        rsa_fp = _key_fingerprints([rsa_line])[0][0]
        assert ed_fp != rsa_fp

        secrets = SecretStore(cfg_dir)
        manager = SSHManager(config_dir=cfg_dir, secret_store=secrets, local_workspace=ws, known_hosts=server.known_hosts)

        # Bind profile specifically to RSA host key even though ed25519 is also served and trusted.
        profile_rsa = SSHHostProfile(
            alias="multikey", host="127.0.0.1", port=server.port, user=server.user,
            remote_dir=str(remote_dir), identity_file=str(server.user_key_encrypted),
            host_key_fingerprint=rsa_fp, source="saved",
        )
        backend = manager.prepare_connection(
            profile_rsa, session_id="s1", secret=server.user_key_passphrase,
            save_storage="session", verified_fingerprint=rsa_fp,
        )
        manager.commit_active_backend(backend, session_id="s1")
        try:
            assert backend.execute("echo RSA_PINNED_OK").exit_code == 0
            # Verify ephemeral pinned known_hosts ONLY contains the RSA key (not ed25519).
            assert backend.connection._pinned_known_hosts_path is not None
            pinned_text = backend.connection._pinned_known_hosts_path.read_text(encoding="utf-8")
            assert rsa_line in pinned_text
            assert server.host_pub_ed25519 not in pinned_text
        finally:
            pass

        # Now simulate key rotation: restart sshd on same port serving ONLY ed25519 (still in known_hosts!)
        # while profile/credential is bound to rsa_fp.
        server.stop()
        rotated_proc = _start_sshd_with_host_keys(
            server.root,
            port=server.port,
            host_keys=[server.host_key_ed25519],
            authorized_keys=server.root / "authorized_keys",
            user=server.user,
        )
        try:
            # Direct pinned connection MUST fail inside OpenSSH BEFORE AskPass is ever invoked!
            askpass_calls: list[str] = []
            direct_conn = SSHConnection(
                profile_rsa,
                known_hosts=server.known_hosts,
                pinned_known_hosts_lines=(rsa_line,),
                config_dir=cfg_dir,
            )
            with AskPassSession(lambda p: (askpass_calls.append(p), server.user_key_passphrase)[1], config_dir=cfg_dir) as ap:
                with pytest.raises(SSHError):
                    direct_conn.start(askpass=ap)
            assert askpass_calls == [], "AskPass must NEVER run when pinned host key does not match!"

            # Manual reconnect MUST reject because bound key rsa_fp is no longer served.
            with pytest.raises(SSHError, match="Host key fingerprint mismatch"):
                manager.prepare_reconnect(session_id="s1")

            # Silent auto-reconnect MUST refuse and return None.
            assert backend._reconnect_callback is not None
            assert backend._reconnect_callback() is None

            # Fresh prepare_connection with profile_rsa MUST also reject until re-confirmed.
            with pytest.raises(SSHError, match="Host key fingerprint mismatch"):
                manager.prepare_connection(profile_rsa, session_id="s1")
        finally:
            manager.disconnect(stop_services=False)
            _stop_proc(rotated_proc)
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# 3. Real sshd: ~/.ssh/config alias drift (HostName, Port, User, ProxyJump,
#    ProxyCommand, HostKeyAlias), TOCTOU protection, and auto-reconnect
# ---------------------------------------------------------------------------

def test_real_sshd_config_alias_drift_hostkeyalias_toctou_and_reconnect(tmp_path: Path) -> None:
    """Changes to effective HostName, Port, User, ProxyJump, ProxyCommand, or HostKeyAlias invalidate saved auth & reconnect."""
    s1 = start_ephemeral_sshd(tmp_path / "sshd1")
    s2 = start_ephemeral_sshd(tmp_path / "sshd2")
    try:
        cfg_dir = tmp_path / "cfg"
        ws = tmp_path / "ws"
        remote_dir = tmp_path / "remote"
        ws.mkdir()
        remote_dir.mkdir()

        kh = tmp_path / "known_hosts"
        ssh_cfg = tmp_path / "ssh_config"
        ssh_cfg.write_text(
            f"Host workbox\n"
            f"  HostName 127.0.0.1\n"
            f"  Port {s1.port}\n"
            f"  User {s1.user}\n"
            f"  HostKeyAlias alias-workbox\n"
            f"  IdentityFile {s1.user_key_encrypted}\n",
            encoding="utf-8",
        )

        secrets = SecretStore(cfg_dir)
        manager = SSHManager(
            config_dir=cfg_dir, secret_store=secrets, local_workspace=ws,
            known_hosts=kh, ssh_config_path=ssh_cfg,
        )
        profile = SSHHostProfile(alias="workbox", host="workbox", remote_dir=str(remote_dir), source="ssh_config")

        # 1. TOFU with HostKeyAlias writes plain alias-workbox (matching OpenSSH 9.6 lookup!).
        status = manager.check_host_key(profile)
        assert status.status == "unknown"
        assert status.lookup_host == "alias-workbox"
        assert status.key_line.startswith("alias-workbox ")
        trusted_profile = manager.trust_host_key(status, profile)

        # 2. First connect saves passphrase bound to effective config + host key + key_path.
        backend = manager.prepare_connection(
            trusted_profile, session_id="sess-cfg", secret=s1.user_key_passphrase,
            save_storage="session", verified_fingerprint=status.fingerprint,
        )
        manager.commit_active_backend(backend, session_id="sess-cfg")
        try:
            assert backend.execute("echo ALIAS_OK").exit_code == 0

            # 3. Auto-reconnect succeeds when config & host key are UNCHANGED!
            assert backend._reconnect_callback is not None
            re_conn = backend._reconnect_callback()
            assert re_conn is not None and re_conn.is_alive()
            re_conn.close()

            # 4. Mutate each critical ~/.ssh/config directive -> MUST reject credential & abort reconnect!
            mutations = [
                ("HostName", f"HostName localhost\n  Port {s1.port}\n  User {s1.user}\n  HostKeyAlias alias-workbox\n"),
                ("Port", f"HostName 127.0.0.1\n  Port {s2.port}\n  User {s1.user}\n  HostKeyAlias alias-workbox\n"),
                ("User", f"HostName 127.0.0.1\n  Port {s1.port}\n  User otheruser\n  HostKeyAlias alias-workbox\n"),
                ("ProxyJump", f"HostName 127.0.0.1\n  Port {s1.port}\n  User {s1.user}\n  HostKeyAlias alias-workbox\n  ProxyJump bastion\n"),
                ("ProxyCommand", f"HostName 127.0.0.1\n  Port {s1.port}\n  User {s1.user}\n  HostKeyAlias alias-workbox\n  ProxyCommand nc %h %p\n"),
                ("HostKeyAlias", f"HostName 127.0.0.1\n  Port {s1.port}\n  User {s1.user}\n  HostKeyAlias alias-other\n"),
            ]
            for label, body in mutations:
                ssh_cfg.write_text(
                    f"Host workbox\n  {body}  IdentityFile {s1.user_key_encrypted}\n",
                    encoding="utf-8",
                )
                with pytest.raises(SecretAccessError, match="not authorized"):
                    manager.resolve_bound_credential(
                        trusted_profile, session_id="sess-cfg",
                        auth_kind="passphrase", key_path=str(s1.user_key_encrypted),
                    )
                with pytest.raises(SSHError, match="changed since initial connection"):
                    manager.prepare_reconnect(session_id="sess-cfg")
                assert backend._reconnect_callback() is None, f"silent reconnect should fail on {label} drift"

            # 5. TOCTOU test: resolve config for s1, then mutate ssh_config to point to s2 RIGHT BEFORE conn.start()!
            ssh_cfg.write_text(
                f"Host workbox\n  HostName 127.0.0.1\n  Port {s1.port}\n  User {s1.user}\n"
                f"  HostKeyAlias alias-workbox\n  IdentityFile {s1.user_key_encrypted}\n",
                encoding="utf-8",
            )
            st_pre = manager.check_host_key(trusted_profile)
            assert st_pre.status == "trusted" and st_pre.resolved_config is not None
            # Mutate ssh_config to s2 right before conn.start() (s2 has a DIFFERENT host key, also add s2 to kh).
            s2_pub = (s2.root / "host_ed25519.pub").read_text(encoding="utf-8").strip().split()[:2]
            kh.write_text(kh.read_text(encoding="utf-8") + f"alias-workbox {s2_pub[0]} {s2_pub[1]}\n", encoding="utf-8")
            ssh_cfg.write_text(
                f"Host workbox\n  HostName 127.0.0.1\n  Port {s2.port}\n  User {s2.user}\n"
                f"  HostKeyAlias alias-workbox\n  IdentityFile {s1.user_key_encrypted}\n",
                encoding="utf-8",
            )
            # Connection built with s1's pinned resolved_config + pinned key STILL connects to s1 (ignoring TOCTOU s2 config!).
            toctou_conn = SSHConnection(
                trusted_profile,
                known_hosts=kh,
                ssh_config_path=ssh_cfg,
                pinned_known_hosts_lines=(st_pre.key_line,),
                resolved_config=st_pre.resolved_config,
                config_dir=cfg_dir,
            )
            try:
                with AskPassSession(lambda _p: s1.user_key_passphrase, config_dir=cfg_dir) as ap:
                    toctou_conn.start(askpass=ap)
                assert toctou_conn.is_alive()
                # Confirm it actually reached s1 (not s2) by checking SSH_CONNECTION port!
                out = subprocess.run(
                    ["ssh", "-S", str(toctou_conn.socket_path), "-o", "BatchMode=yes", "workbox", "echo $SSH_CONNECTION"],
                    capture_output=True, text=True, check=True,
                ).stdout.strip()
                assert str(s1.port) in out and str(s2.port) not in out
            finally:
                toctou_conn.close()
        finally:
            manager.disconnect(stop_services=False)
    finally:
        s1.stop()
        s2.stop()


# ---------------------------------------------------------------------------
# 4. RC1 Phase 2 closure: @revoked, @cert-authority, KRL, hashed/custom kh,
#    KnownHostsCommand, auth-method binding, and mux-only SFTP/worker enforcement
# ---------------------------------------------------------------------------

def test_known_hosts_revoked_cert_authority_hashed_custom_file_krl_and_command(tmp_path: Path) -> None:
    """Strict known_hosts trust semantics: @revoked, @cert-authority, RevokedHostKeys (text+KRL), hashed, custom kh, KnownHostsCommand."""
    server = start_ephemeral_sshd(tmp_path / "sshd")
    try:
        cfg_dir = tmp_path / "cfg"
        ws = tmp_path / "ws"
        remote_dir = tmp_path / "remote"
        ws.mkdir()
        remote_dir.mkdir()
        secrets = SecretStore(cfg_dir)

        pub_line = server.host_pub_ed25519
        host_fp = _key_fingerprints([pub_line])[0][0]

        # 1. @revoked entry ALONE -> NEVER trusted and NEVER unknown (no TOFU)!
        kh_rev_only = tmp_path / "kh_rev_only"
        kh_rev_only.write_text(f"@revoked {pub_line}\n", encoding="utf-8")
        st_rev1 = check_known_host("127.0.0.1", server.port, known_hosts=kh_rev_only)
        assert st_rev1.status == "changed"
        assert "REVOKED" in st_rev1.error.upper()
        mgr_rev1 = SSHManager(config_dir=cfg_dir, secret_store=secrets, local_workspace=ws, known_hosts=kh_rev_only)
        prof = SSHHostProfile(
            alias="revbox", host="127.0.0.1", port=server.port, user=server.user,
            remote_dir=str(remote_dir), identity_file=str(server.user_key_plain),
        )
        with pytest.raises(SSHError, match="(?i)revoked"):
            mgr_rev1.prepare_connection(prof, session_id="s-rev")

        # 2. @revoked alongside a plain entry for the SAME key -> revocation MUST win!
        kh_rev_both = tmp_path / "kh_rev_both"
        kh_rev_both.write_text(f"{pub_line}\n@revoked {pub_line}\n", encoding="utf-8")
        st_rev2 = check_known_host("127.0.0.1", server.port, known_hosts=kh_rev_both)
        assert st_rev2.status == "changed"
        assert "REVOKED" in st_rev2.error.upper()
        mgr_rev2 = SSHManager(config_dir=cfg_dir, secret_store=secrets, local_workspace=ws, known_hosts=kh_rev_both)
        with pytest.raises(SSHError, match="(?i)revoked"):
            mgr_rev2.prepare_connection(prof, session_id="s-rev2")

        # 3. @cert-authority entry -> fail-closed error (NEVER reinterpreted as plain host key or TOFU)!
        kh_ca = tmp_path / "kh_ca"
        kh_ca.write_text(f"@cert-authority {pub_line}\n", encoding="utf-8")
        st_ca = check_known_host("127.0.0.1", server.port, known_hosts=kh_ca)
        assert st_ca.status == "error"
        assert "@cert-authority" in st_ca.error
        mgr_ca = SSHManager(config_dir=cfg_dir, secret_store=secrets, local_workspace=ws, known_hosts=kh_ca)
        with pytest.raises(SSHError, match="@cert-authority"):
            mgr_ca.prepare_connection(prof, session_id="s-ca")

        # 4. Hashed known_hosts (|1|... generated by real ssh-keygen -H) -> trusted and real SSH connects!
        kh_hashed = tmp_path / "kh_hashed"
        kh_hashed.write_text(pub_line + "\n", encoding="utf-8")
        subprocess.run(["ssh-keygen", "-H", "-f", str(kh_hashed)], capture_output=True, check=True)
        assert kh_hashed.read_text(encoding="utf-8").startswith("|1|")
        mgr_hash = SSHManager(config_dir=cfg_dir, secret_store=secrets, local_workspace=ws, known_hosts=kh_hashed)
        st_hash = mgr_hash.check_host_key(prof)
        assert st_hash.status == "trusted" and st_hash.fingerprint == host_fp
        backend_hash = mgr_hash.prepare_connection(prof, session_id="s-hash", verified_fingerprint=host_fp)
        try:
            assert backend_hash.execute("echo HASHED_KH_OK").exit_code == 0
        finally:
            backend_hash.close(stop_services=False)

        # 5. Custom UserKnownHostsFile in ssh_config (known_hosts=None) -> honored for TOFU, check, and connect!
        custom_kh = tmp_path / "custom_user_kh"
        ssh_cfg_custom = tmp_path / "ssh_cfg_custom"
        ssh_cfg_custom.write_text(
            f"Host custombox\n"
            f"  HostName 127.0.0.1\n"
            f"  Port {server.port}\n"
            f"  User {server.user}\n"
            f"  UserKnownHostsFile {custom_kh}\n"
            f"  GlobalKnownHostsFile /dev/null\n"
            f"  IdentityFile {server.user_key_plain}\n",
            encoding="utf-8",
        )
        mgr_custom = SSHManager(
            config_dir=cfg_dir, secret_store=secrets, local_workspace=ws,
            known_hosts=None, ssh_config_path=ssh_cfg_custom,
        )
        prof_custom = SSHHostProfile(alias="custombox", host="custombox", remote_dir=str(remote_dir), source="ssh_config")
        st_unk = mgr_custom.check_host_key(prof_custom)
        assert st_unk.status == "unknown"
        trusted_custom = mgr_custom.trust_host_key(st_unk, prof_custom)
        assert custom_kh.is_file()
        assert mgr_custom.check_host_key(trusted_custom).status == "trusted"
        backend_custom = mgr_custom.prepare_connection(trusted_custom, session_id="s-custom", verified_fingerprint=host_fp)
        try:
            assert backend_custom.execute("echo CUSTOM_KH_OK").exit_code == 0
        finally:
            backend_custom.close(stop_services=False)

        # 6. KnownHostsCommand in ssh_config -> fail-closed!
        ssh_cfg_khcmd = tmp_path / "ssh_cfg_khcmd"
        ssh_cfg_khcmd.write_text(
            f"Host khcmdbox\n"
            f"  HostName 127.0.0.1\n"
            f"  Port {server.port}\n"
            f"  User {server.user}\n"
            f"  KnownHostsCommand /bin/true\n"
            f"  IdentityFile {server.user_key_plain}\n",
            encoding="utf-8",
        )
        mgr_khcmd = SSHManager(
            config_dir=cfg_dir, secret_store=secrets, local_workspace=ws,
            known_hosts=server.known_hosts, ssh_config_path=ssh_cfg_khcmd,
        )
        prof_khcmd = SSHHostProfile(alias="khcmdbox", host="khcmdbox", remote_dir=str(remote_dir), source="ssh_config")
        st_khcmd = mgr_khcmd.check_host_key(prof_khcmd)
        assert st_khcmd.status == "error" and "KnownHostsCommand" in st_khcmd.error
        with pytest.raises(SSHError, match="KnownHostsCommand"):
            mgr_khcmd.prepare_connection(prof_khcmd, session_id="s-khcmd")

        # 7. RevokedHostKeys (plain-text pubkey, binary OpenSSH KRL, and missing file) -> all fail-closed!
        rev_txt = tmp_path / "revoked_keys.pub"
        rev_txt.write_text((server.root / "host_ed25519.pub").read_text(encoding="utf-8"), encoding="utf-8")
        rev_krl = tmp_path / "revoked_keys.krl"
        subprocess.run(
            ["ssh-keygen", "-k", "-f", str(rev_krl), str(server.root / "host_ed25519.pub")],
            capture_output=True, check=True,
        )
        for label, rev_path, expected_status in (
            ("plain_rev", rev_txt, "changed"),
            ("krl_rev", rev_krl, "changed"),
            ("missing_rev", tmp_path / "does_not_exist.krl", "error"),
        ):
            cfg_rev = tmp_path / f"ssh_cfg_{label}"
            cfg_rev.write_text(
                f"Host {label}\n"
                f"  HostName 127.0.0.1\n"
                f"  Port {server.port}\n"
                f"  User {server.user}\n"
                f"  RevokedHostKeys {rev_path}\n"
                f"  IdentityFile {server.user_key_plain}\n",
                encoding="utf-8",
            )
            mgr_r = SSHManager(
                config_dir=cfg_dir, secret_store=secrets, local_workspace=ws,
                known_hosts=server.known_hosts, ssh_config_path=cfg_rev,
            )
            p_r = SSHHostProfile(alias=label, host=label, remote_dir=str(remote_dir), source="ssh_config")
            st_r = mgr_r.check_host_key(p_r)
            assert st_r.status == expected_status, f"{label}: got {st_r}"
            with pytest.raises(SSHError):
                mgr_r.prepare_connection(p_r, session_id=f"s-{label}")
    finally:
        server.stop()


def test_auth_config_drift_protocol_method_binding_and_symlink_multi_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auth directive drift invalidates saved creds; protocol-level auth options lock saved creds without breaking manual kbd-int."""
    server = start_ephemeral_sshd(tmp_path / "sshd")
    try:
        cfg_dir = tmp_path / "cfg"
        ws = tmp_path / "ws"
        remote_dir = tmp_path / "remote"
        ws.mkdir()
        remote_dir.mkdir()

        # Create a second unrelated encrypted key AND a symlink to the real encrypted key.
        other_key = tmp_path / "other_ed25519"
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "wrong-other-pass", "-f", str(other_key), "-q"], check=True)
        key_symlink = tmp_path / "key_link_ed25519"
        key_symlink.symlink_to(server.user_key_encrypted)

        kh = tmp_path / "known_hosts"
        kh.write_text(server.host_pub_ed25519 + "\n", encoding="utf-8")
        host_fp = _key_fingerprints([server.host_pub_ed25519])[0][0]

        ssh_cfg = tmp_path / "ssh_config"
        base_cfg = (
            f"Host authbox\n"
            f"  HostName 127.0.0.1\n"
            f"  Port {server.port}\n"
            f"  User {server.user}\n"
            f"  IdentityFile {other_key}\n"
            f"  IdentityFile {key_symlink}\n"
            f"  IdentitiesOnly yes\n"
            f"  IdentityAgent none\n"
            f"  PubkeyAuthentication yes\n"
            f"  PasswordAuthentication yes\n"
            f"  KbdInteractiveAuthentication yes\n"
        )
        ssh_cfg.write_text(base_cfg, encoding="utf-8")

        secrets = SecretStore(cfg_dir)
        manager = SSHManager(
            config_dir=cfg_dir, secret_store=secrets, local_workspace=ws,
            known_hosts=kh, ssh_config_path=ssh_cfg,
        )
        profile = SSHHostProfile(
            alias="authbox", host="authbox", remote_dir=str(remote_dir),
            host_key_fingerprint=host_fp, source="saved",
        )
        manager.add_profile(profile)

        # Save passphrase explicitly bound to key_symlink (which canonicalizes to server.user_key_encrypted).
        resolved_init = manager.resolve_effective_config(profile)
        saved_prof = manager.store_bound_credential(
            profile, server.user_key_passphrase, storage="session", session_id="s-auth",
            resolved=resolved_init, auth_kind="passphrase", key_path=str(key_symlink),
        )

        # 1. Connecting automatically selects key_symlink (canonicalized), binds protocol to publickey-only
        #    with IdentitiesOnly=yes + IdentityFile=<canonical>, unlocks ONLY the right key, and succeeds!
        backend = manager.prepare_connection(saved_prof, session_id="s-auth", verified_fingerprint=host_fp)
        manager.commit_active_backend(backend, session_id="s-auth")
        try:
            opts = backend.connection._base_ssh_options()
            assert "PreferredAuthentications=publickey" in opts
            assert "PasswordAuthentication=no" in opts
            assert "KbdInteractiveAuthentication=no" in opts
            assert "IdentitiesOnly=yes" in opts
            assert f"IdentityFile={server.user_key_encrypted.resolve()}" in opts
            assert backend.execute("echo MULTIKEY_SYMLINK_OK").exit_code == 0

            # 2. Mutating ANY security-relevant auth directive invalidates saved credential & blocks reconnect!
            auth_mutations = [
                ("IdentitiesOnly", base_cfg.replace("IdentitiesOnly yes", "IdentitiesOnly no")),
                ("IdentityAgent", base_cfg.replace("IdentityAgent none", "IdentityAgent /tmp/other-agent.sock")),
                ("PreferredAuthentications", base_cfg + "  PreferredAuthentications password,publickey\n"),
                ("PasswordAuthentication", base_cfg.replace("PasswordAuthentication yes", "PasswordAuthentication no")),
                ("KbdInteractiveAuthentication", base_cfg.replace("KbdInteractiveAuthentication yes", "KbdInteractiveAuthentication no")),
                ("PubkeyAuthentication", base_cfg.replace("PubkeyAuthentication yes", "PubkeyAuthentication no")),
                ("IdentityFile", base_cfg.replace(f"IdentityFile {other_key}\n", "")),
            ]
            for label, mutated_text in auth_mutations:
                ssh_cfg.write_text(mutated_text, encoding="utf-8")
                with pytest.raises(SecretAccessError, match="not authorized"):
                    manager.resolve_bound_credential(
                        saved_prof, session_id="s-auth",
                        auth_kind="passphrase", key_path=str(server.user_key_encrypted),
                    )
                with pytest.raises(SSHError, match="changed since initial connection"):
                    manager.prepare_reconnect(session_id="s-auth")
                assert backend._reconnect_callback is not None
                assert backend._reconnect_callback() is None, f"silent reconnect must abort on {label} drift"
        finally:
            manager.disconnect(stop_services=False)

        # 3. Protocol-level binding for saved password: locks KbdInteractiveAuthentication=no & PreferredAuthentications=password
        #    so a keyboard-interactive server sending "Password:" CANNOT trick OpenSSH into submitting the saved password!
        ssh_cfg.write_text(
            f"Host pwonly\n"
            f"  HostName 127.0.0.1\n"
            f"  Port {server.port}\n"
            f"  User {server.user}\n"
            f"  PasswordAuthentication yes\n"
            f"  KbdInteractiveAuthentication yes\n"
            f"  PubkeyAuthentication yes\n",
            encoding="utf-8",
        )
        pw_prof = SSHHostProfile(
            alias="pwonly", host="pwonly", remote_dir=str(remote_dir),
            host_key_fingerprint=host_fp, source="saved",
        )
        pw_resolved = manager.resolve_effective_config(pw_prof)
        pw_saved = manager.store_bound_credential(
            pw_prof, "SAVED_PW_NEVER_FOR_KBDINT", storage="session", session_id="s-pw",
            resolved=pw_resolved, auth_kind="password",
        )
        _, pw_binding = manager._resolve_connection_binding(pw_saved, verified_fingerprint=host_fp)
        plan = manager._resolve_saved_auth_plan(pw_saved, session_id="s-pw", binding=pw_binding)
        assert plan == ("password", "", "SAVED_PW_NEVER_FOR_KBDINT")
        pw_opts = manager._build_auth_method_options(
            pw_saved, binding=pw_binding, secret=None, secret_kind=None, saved_plan=plan,
        )
        assert "PreferredAuthentications=password" in pw_opts
        assert "PasswordAuthentication=yes" in pw_opts
        assert "KbdInteractiveAuthentication=no" in pw_opts
        assert "PubkeyAuthentication=no" in pw_opts

        # And if PasswordAuthentication is disabled in ssh_config, saved password is NOT eligible at all!
        ssh_cfg.write_text(
            f"Host pwonly\n"
            f"  HostName 127.0.0.1\n"
            f"  Port {server.port}\n"
            f"  User {server.user}\n"
            f"  PasswordAuthentication no\n"
            f"  KbdInteractiveAuthentication yes\n"
            f"  PubkeyAuthentication yes\n",
            encoding="utf-8",
        )
        _, pw_binding_disabled = manager._resolve_connection_binding(pw_saved, verified_fingerprint=host_fp)
        assert manager._resolve_saved_auth_plan(pw_saved, session_id="s-pw", binding=pw_binding_disabled) is None

        # 4. Manual interactive auth (no saved cred) keeps KbdInteractiveAuthentication enabled!
        fake_kbd_ssh = tmp_path / "fake_kbd_ssh.sh"
        captured_args_file = tmp_path / "kbd_args.txt"
        captured_ans_file = tmp_path / "kbd_ans.txt"
        fake_kbd_ssh.write_text(
            "#!/bin/sh\n"
            f"printf '%s\\n' \"$@\" > {captured_args_file}\n"
            "OUT=$(\"$SSH_ASKPASS\" \"(neo@127.0.0.1) Verification code:\")\n"
            f"printf '%s' \"$OUT\" > {captured_ans_file}\n"
            "echo 'Permission denied (keyboard-interactive).' >&2\n"
            "exit 255\n",
            encoding="utf-8",
        )
        fake_kbd_ssh.chmod(0o755)
        manual_prof = SSHHostProfile(
            alias="mfabox", host="pwonly", remote_dir=str(remote_dir),
            host_key_fingerprint=host_fp, source="saved",
        )
        orig_cls = SSHConnection
        monkeypatch.setattr(
            "agent.ssh.manager.SSHConnection",
            lambda p, **kw: orig_cls(p, ssh_bin=str(fake_kbd_ssh), connect_timeout=5.0, **kw),
        )
        prompts_received: list[str] = []
        with pytest.raises(SSHAuthRequiredError) as mfa_exc:
            manager.prepare_connection(
                manual_prof,
                session_id="s-mfa",
                verified_fingerprint=host_fp,
                prompt_secret=lambda p: (prompts_received.append(p), "654321")[1],
            )
        assert mfa_exc.value.auth_kind == "keyboard_interactive"
        assert prompts_received == ["(neo@127.0.0.1) Verification code:"]
        assert captured_ans_file.read_text(encoding="utf-8") == "654321"
        args_text = captured_args_file.read_text(encoding="utf-8")
        assert "KbdInteractiveAuthentication=yes" in args_text
        assert "KbdInteractiveAuthentication=no" not in args_text
    finally:
        server.stop()


def test_sftp_and_remote_worker_fail_closed_when_controlmaster_dies(tmp_path: Path) -> None:
    """SFTP and remote Worker launch MUST NOT silently open a fresh SSH connection when ControlMaster dies."""
    server = start_ephemeral_sshd(tmp_path / "sshd")
    try:
        cfg_dir = tmp_path / "cfg"
        ws = tmp_path / "ws"
        remote_dir = tmp_path / "remote"
        ws.mkdir()
        remote_dir.mkdir()
        kh = tmp_path / "known_hosts"
        ssh_cfg = tmp_path / "ssh_config"
        # Use unencrypted key so a silent fallback connection WOULD succeed if ProxyCommand=/bin/false were missing!
        ssh_cfg.write_text(
            f"Host muxbox\n"
            f"  HostName 127.0.0.1\n"
            f"  Port {server.port}\n"
            f"  User {server.user}\n"
            f"  HostKeyAlias alias-muxbox\n"
            f"  IdentityFile {server.user_key_plain}\n",
            encoding="utf-8",
        )
        secrets = SecretStore(cfg_dir)
        manager = SSHManager(
            config_dir=cfg_dir, secret_store=secrets, local_workspace=ws,
            known_hosts=kh, ssh_config_path=ssh_cfg,
        )
        profile = SSHHostProfile(alias="muxbox", host="muxbox", remote_dir=str(remote_dir), source="ssh_config")
        st = manager.check_host_key(profile)
        assert st.status == "unknown" and st.lookup_host == "alias-muxbox"
        trusted = manager.trust_host_key(st, profile)
        backend = manager.prepare_connection(trusted, session_id="s-mux", verified_fingerprint=st.fingerprint)
        try:
            # 1. While ControlMaster is LIVE, remote execute + SFTP upload/download all work through the mux socket!
            assert backend.execute("echo MUX_LIVE_OK").exit_code == 0
            local_up = ws / "mux_up.txt"
            local_up.write_text("hello-mux-sftp\n", encoding="utf-8")
            remote_up = str(remote_dir / "mux_up.txt")
            assert backend.connection.upload_file(local_up, remote_up) == len("hello-mux-sftp\n")
            local_dn = ws / "mux_dn.txt"
            assert backend.connection.download_file(remote_up, local_dn) == len("hello-mux-sftp\n")
            assert local_dn.read_text(encoding="utf-8") == "hello-mux-sftp\n"

            # Capture worker_launch_args right before killing ControlMaster (simulates exact TOCTOU race).
            worker_cmd = backend.connection.worker_launch_args(12)
            assert "ControlMaster=no" in worker_cmd
            assert "ProxyJump=none" in worker_cmd
            assert "ProxyCommand=/bin/false" in worker_cmd

            # 2. Kill ControlMaster while sshd is STILL RUNNING and accepts unencrypted pubkey!
            master = backend.connection._master
            assert master is not None
            master.kill()
            master.wait(timeout=5.0)
            assert not backend.connection.is_alive()

            # 3. Direct SFTP batch (simulating race right after is_alive() passed) MUST fail closed as SSHDisconnectedError!
            with pytest.raises(SSHDisconnectedError):
                backend.connection._run_sftp_batch("pwd\n", timeout=5.0)

            # 4. Direct worker launch cmd MUST exit non-zero immediately without spawning remote python!
            worker_proc = subprocess.run(
                worker_cmd, input=b"print('BAD')", capture_output=True, timeout=5.0, check=False,
            )
            assert worker_proc.returncode != 0
            assert b"BAD" not in worker_proc.stdout
        finally:
            backend.close(stop_services=False)
    finally:
        server.stop()
