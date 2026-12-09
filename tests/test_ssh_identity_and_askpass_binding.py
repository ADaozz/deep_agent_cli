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
from agent.ssh.askpass import (
    AskPassSession,
    _key_fingerprints,
    check_known_host,
    classify_askpass_prompt,
    resolve_ssh_effective_config,
)
from agent.ssh.config import SSHHostProfile
from agent.ssh.manager import SSHManager
from agent.ssh.transport import SSHAuthRequiredError, SSHConnection, SSHError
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
        monkeypatch.setattr("agent.ssh.askpass._scan_host_keys", lambda *a, **k: [])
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
