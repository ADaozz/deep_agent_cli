"""Phase 8 long-running stability and resource-leak verification tests."""

from __future__ import annotations

import gc
import os
from pathlib import Path
import threading
import time

import pytest

from agent.execution.backend import BubblewrapBackend, select_backend
from agent.execution.ownership import (
    reset_execution_thread_id,
    reset_root_session_id,
    set_execution_thread_id,
    set_root_session_id,
)
from agent.execution.policy import SandboxConfig
from agent.secrets.store import SecretStore
from agent.ssh.config import SSHHostProfile
from agent.ssh.manager import SSHManager
from tests.test_ssh_real_sshd_integration import start_ephemeral_sshd


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def _rss_kb() -> int:
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return 0


def _zombie_children() -> list[int]:
    """Return PIDs of any direct zombie child processes of the current process."""
    zombies: list[int] = []
    my_pid = os.getpid()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            stat_text = Path(f"/proc/{entry}/stat").read_text(encoding="utf-8")
            rparen = stat_text.rfind(")")
            fields = stat_text[rparen + 2 :].split()
            state = fields[0]
            ppid = int(fields[1])
            if ppid == my_pid and state == "Z":
                zombies.append(int(entry))
        except (OSError, IndexError, ValueError):
            continue
    return zombies


@pytest.mark.sandbox
def test_long_running_soak_zero_fd_thread_socket_zombie_registry_and_retired_secret_leaks(
    tmp_path: Path,
) -> None:
    """Multi-cycle soak across real bwrap, interactive cancels, secret rotations, and real sshd leaks zero resources."""
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg_dir = tmp_path / "cfg"
    remote_dir = tmp_path / "remote"
    remote_dir.mkdir()

    sel = select_backend(SandboxConfig(workspace=ws, mode="restricted", protected_config_dir=cfg_dir))
    backend = sel.backend
    assert isinstance(backend.executor, BubblewrapBackend)
    store = SecretStore(cfg_dir, environ={})
    backend.set_secret_provider(
        lambda sid, refs: store.resolve_sandbox_secrets(refs, session_id=sid),
        lambda: store.redaction_refs(session_id="soak-sess"),
        (store.acquire_redaction_hold, store.release_redaction_hold),
    )

    server = start_ephemeral_sshd(tmp_path / "sshd")
    ssh_mgr = SSHManager(
        config_dir=cfg_dir,
        secret_store=store,
        local_workspace=ws,
        known_hosts=server.known_hosts,
    )
    ssh_profile = SSHHostProfile(
        alias="soakssh",
        host="127.0.0.1",
        port=server.port,
        user=server.user,
        remote_dir=str(remote_dir),
        identity_file=str(server.user_key_encrypted),
    )

    t_tok = set_execution_thread_id("soak-sess")
    r_tok = set_root_session_id("soak-sess")
    try:
        # Warm up 1 cycle before capturing baseline metrics so one-time caches/pools are excluded.
        store.set_secret("SOAK_TOK", "soak_init_val_00000000", scope="sandbox", storage="session", session_id="soak-sess")
        assert backend.execute("echo warm", timeout=10, secret_refs=["SOAK_TOK"]).exit_code == 0
        ssh_b = ssh_mgr.prepare_connection(
            ssh_profile, session_id="soak-sess", secret=server.user_key_passphrase, save_storage="session",
        )
        ssh_mgr.commit_active_backend(ssh_b, session_id="soak-sess")
        assert ssh_b.execute("echo ssh_warm", timeout=10).exit_code == 0
        ssh_mgr.disconnect(stop_services=False)

        gc.collect()
        fd_before = _open_fd_count()
        threads_before = threading.active_count()
        rss_before_kb = _rss_kb()

        # Run 30 local bwrap cycles (sync + yielded interactive cancel + secret rotate/revoke)
        for i in range(30):
            secret_val = f"soak_secret_cycle_{i:03d}_xyz987654"
            store.set_secret(
                "SOAK_TOK", secret_val, scope="sandbox", storage="session",
                session_id="soak-sess", overwrite=True,
            )
            r_sync = backend.execute(f'printf "C{i}:%s" "$SOAK_TOK"', timeout=10, secret_refs=["SOAK_TOK"])
            assert r_sync.exit_code == 0, r_sync.output
            assert secret_val not in r_sync.output and "$SOAK_TOK" in r_sync.output

            # Every 3rd cycle: yielded interactive command + write_stdin + cancel + secret delete
            if i % 3 == 0:
                r_int = backend.execute("cat", stdin_mode="pipe", yield_time=0.05, timeout=10, secret_refs=["SOAK_TOK"])
                assert r_int.running and r_int.execution_id
                r_echo = backend.write_stdin(r_int.execution_id, chars=f"ping-{i}\n", yield_time=0.15)
                assert f"ping-{i}" in r_echo.output
                r_cancel = backend.write_stdin(r_int.execution_id, action="cancel", yield_time=1.0)
                assert not r_cancel.running
                store.delete_secret("SOAK_TOK", session_id="soak-sess")

        # Run 6 full SSH connect -> exec -> disconnect cycles against ephemeral sshd
        for j in range(6):
            sb = ssh_mgr.prepare_connection(
                ssh_profile, session_id="soak-sess", secret=server.user_key_passphrase, save_storage="session",
            )
            ssh_mgr.commit_active_backend(sb, session_id="soak-sess")
            r_ssh = sb.execute(f"echo ssh_cycle_{j}", timeout=10)
            assert r_ssh.exit_code == 0 and f"ssh_cycle_{j}" in r_ssh.output
            ssh_mgr.disconnect(stop_services=False)

        # Allow brief settle for daemon thread exit and reaping
        time.sleep(0.2)
        gc.collect()

        fd_after = _open_fd_count()
        threads_after = threading.active_count()
        rss_after_kb = _rss_kb()
        rss_growth_mb = (rss_after_kb - rss_before_kb) / 1024.0

        # 1. ExecutionRegistry must have zero active/leaked entries
        assert backend.list_active_executions("soak-sess") == []
        assert len(backend.executor.pool.executions._items) == 0
        print(
            f"\n[SOAK] 30 bwrap + 10 yield/cancel + 6 SSH cycles: "
            f"FD {fd_before}->{fd_after} (delta {fd_after - fd_before}), "
            f"threads {threads_before}->{threads_after} (delta {threads_after - threads_before}), "
            f"RSS {rss_before_kb / 1024:.1f}->{rss_after_kb / 1024:.1f} MiB (delta {rss_growth_mb:+.2f} MiB), "
            f"retired_refs={store.retired_count}, zombies={len(_zombie_children())}"
        )

        # 2. Retired secret redaction refs must be fully reclaimed (bounded memory)
        assert store.retired_count == 0

        # 3. Runtime dir must have zero stale ControlMaster / AskPass sockets or temp dirs
        assert list(ssh_mgr.runtime_dir.glob("cm-*")) == []
        assert list(ssh_mgr.runtime_dir.glob("ap-*")) == []

        # 4. Zero zombie child processes
        assert _zombie_children() == []

        # 5. Open FD delta & thread delta bounded (allow tiny +/-2 jitter from interpreter internals)
        assert fd_after - fd_before <= 4, f"FD leak detected: before={fd_before}, after={fd_after}"
        assert threads_after - threads_before <= 2, f"Thread leak detected: before={threads_before}, after={threads_after}"

        # 6. RSS growth strictly bounded (< 32 MiB across 30 bwrap + 6 SSH cycles)
        assert rss_growth_mb < 32.0, f"Unexpected RSS growth: {rss_growth_mb:.2f} MiB"
    finally:
        reset_root_session_id(r_tok)
        reset_execution_thread_id(t_tok)
        assert backend.executor.pool.shutdown("soak done") is True
        ssh_mgr.disconnect(stop_services=False)
        server.stop()


def test_environment_cache_is_bounded_across_many_sessions(tmp_path: Path) -> None:
    """EnvironmentCache bounds per-session entries so long-lived multi-session runners cannot grow unbounded."""
    from agent.execution.environment import EnvironmentCache
    from agent.runtime.permissions import PermissionMode

    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = SandboxConfig(workspace=ws, mode="restricted")
    cache = EnvironmentCache()
    for i in range(120):
        cache.ensure(f"sess-{i}", cfg, PermissionMode.ASK, probe=lambda: "os=Linux\nkernel=6\narch=x86_64\n")
    assert len(cache._entries) == EnvironmentCache._MAX_ENTRIES
    assert "sess-0" not in cache._entries
    assert "sess-119" in cache._entries
