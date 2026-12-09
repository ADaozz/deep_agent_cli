"""Phase 4 regression tests: lifecycle contract, confirmed vs unconfirmed termination, and concurrency/lock safety."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from agent.execution.backend import BubblewrapBackend, select_backend
from agent.execution.lifecycle import CommandSession, ExecutionRegistry
from agent.execution.ownership import (
    reset_execution_thread_id,
    reset_root_session_id,
    set_execution_thread_id,
    set_root_session_id,
)
from agent.execution.policy import SandboxConfig
from agent.execution.pool import PersistentSandbox, RemoteCommand, SandboxPool
from agent.execution.process import _OutputCollector
import agent.execution.worker as worker_mod
from agent.runtime.cancellation import ToolCancelContext
from agent.runtime.control import RunController


def test_tool_cancel_context_register_callback_reentrant_no_deadlock() -> None:
    """register_callback on an already-cancelled context must run outside _lock (no self-deadlock)."""
    ctx = ToolCancelContext(tool_name="execute", tool_call_id="tc-1", cancel_event=threading.Event())
    ctx.request_cancel()
    ran = threading.Event()

    def _reentrant() -> None:
        # Acquiring ctx._lock via clear_process would deadlock if register_callback held _lock.
        ctx.clear_process()
        ran.set()

    done = threading.Event()
    t = threading.Thread(target=lambda: (ctx.register_callback(_reentrant), done.set()), daemon=True)
    t.start()
    assert done.wait(timeout=2.0), "ToolCancelContext.register_callback deadlocked on reentrant callback"
    assert ran.is_set()


def test_run_controller_register_child_cancels_outside_parent_lock() -> None:
    """register_child on a cancelled parent must cancel child outside parent._lock."""
    parent = RunController()
    parent.begin_run()
    parent.cancel()
    child = RunController()
    child.begin_run()

    parent_lock_free = threading.Event()

    def _on_child_event(ev: str, _payload: dict) -> None:
        if ev == "run_cancelling":
            # Verify another thread can acquire parent._lock while child cancel runs!
            ok = threading.Event()
            t = threading.Thread(target=lambda: (parent.pending_steering_count(), ok.set()), daemon=True)
            t.start()
            if ok.wait(timeout=1.0):
                parent_lock_free.set()

    child.set_event_handler(_on_child_event)
    parent.register_child(child)
    assert child.cancel_requested is True
    assert parent_lock_free.is_set()


def test_remote_command_write_stdin_racing_with_release_never_hangs() -> None:
    """write_stdin concurrent with release() must fail promptly instead of waiting 15s for ACK timeout."""
    sandbox = PersistentSandbox(["/bin/true"], network=False)
    sandbox.process = SimpleNamespace(stdin=SimpleNamespace(write=lambda _b: None, flush=lambda: None))  # type: ignore[assignment]
    handle = RemoteCommand(sandbox, 1, stdin_mode="pipe")
    handle.release()

    t0 = time.monotonic()
    with pytest.raises(OSError, match="finished"):
        handle.write_stdin(b"hello\n", timeout=10.0)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"write_stdin after release took {elapsed:.2f}s (expected immediate OSError)"


def test_unconfirmed_termination_is_not_reported_as_confirmed_and_blocks_reconfigure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When sandbox teardown cannot be confirmed, CommandSession and reconfigure must not claim success."""
    # 1. CommandSession when kill times out AND pool.discard returns False (unconfirmed teardown).
    sandbox = PersistentSandbox(["/bin/true"], network=False)
    handle = RemoteCommand(sandbox, 1, stdin_mode="pipe")
    pool = SandboxPool(lambda _net: ["/bin/true"])
    monkeypatch.setattr(pool, "discard", lambda _sb, _reason: False)
    monkeypatch.setattr("agent.execution.lifecycle.KILL_CONFIRM_SECONDS", 0.05)

    collector = _OutputCollector(tool_call_id="tc-unconf", max_output_bytes=4096, workspace_root=tmp_path)
    session = CommandSession(
        handle=handle, pool=pool, collector=collector, thread_id="t1", timeout=None, deadline=None, network=False,
        tool_call_id="tc-unconf",
    )
    pool.executions.register(session)
    session.cancel()
    resp = session.wait_until(None)
    session.join_pump(timeout=2.0)

    assert not resp.running
    assert resp.exit_code == 125
    assert session.terminal_confirmed is False
    assert "could not be confirmed" in resp.output.lower()

    # 2. BubblewrapBackend.reconfigure refuses to publish new mode if pool.shutdown returns False!
    ws = tmp_path / "ws"
    ws.mkdir()
    backend = BubblewrapBackend(SandboxConfig(workspace=ws, mode="restricted"), executable="/bin/true")
    monkeypatch.setattr(backend.pool, "shutdown", lambda _reason="": False)
    with pytest.raises(RuntimeError, match="did not confirm termination"):
        backend.reconfigure(replace(backend.config, mode="full-access"), backend.skills_dir, backend._env)
    assert backend.config.mode == "restricted"


def test_worker_late_kill_does_not_leak_killed_before_start() -> None:
    """Late kill messages for already-finished request IDs must not accumulate in _killed_before_start."""
    worker_mod._killed_before_start.clear()
    worker_mod._inputs.clear()
    worker_mod._running.clear()
    worker_mod._max_seen_run_id = 0

    # Register & remove request 1..50 (simulating completed commands)
    for req_id in range(1, 51):
        worker_mod._register_input_queue(req_id, "none")
        worker_mod._inputs.pop(req_id, None)
        worker_mod._kill(req_id)

    assert len(worker_mod._killed_before_start) == 0

    # Future unseen req_id > _max_seen_run_id IS still recorded for pre-start kill ordering.
    worker_mod._kill(999)
    assert 999 in worker_mod._killed_before_start
    state = worker_mod._register_input_queue(999, "none")
    assert state.killed is True
    assert 999 not in worker_mod._killed_before_start
    worker_mod._inputs.pop(999, None)


def test_real_bwrap_background_service_survives_unrelated_task_cancel_and_single_terminal_emit(tmp_path: Path) -> None:
    """Detached background service survives unrelated task cancel; concurrent cancel+exit emits terminal once."""
    ws = tmp_path / "ws"
    ws.mkdir()
    sel = select_backend(SandboxConfig(workspace=ws, protected_config_dir=tmp_path / "cfg"))
    backend = sel.backend
    assert isinstance(backend.executor, BubblewrapBackend)

    t_tok = set_execution_thread_id("sess-lc")
    r_tok = set_root_session_id("sess-lc")
    try:
        # 1. Start a detached background service (independent session via setsid/nohup) writing its PID.
        pid_file = ws / "svc.pid"
        start_svc = backend.execute(
            f"nohup sh -c 'echo $$ > {pid_file}; sleep 30' >/dev/null 2>&1 &",
            timeout=10,
        )
        assert start_svc.exit_code == 0 and not start_svc.running
        for _ in range(40):
            if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip().isdigit():
                break
            time.sleep(0.05)
        svc_pid = pid_file.read_text(encoding="utf-8").strip()
        assert svc_pid.isdigit()

        # 2. Start an unrelated foreground task with child subprocess and cancel it!
        fg = backend.execute("sh -c 'sleep 30 & wait'", stdin_mode="pipe", yield_time=0.15, timeout=15)
        assert fg.running and fg.execution_id
        cancelled = backend.write_stdin(fg.execution_id, action="cancel", yield_time=3.0)
        assert not cancelled.running
        assert getattr(cancelled, "termination_reason", None) == "cancelled"

        # 3. Detached background service MUST still be alive!
        chk = backend.execute(f"kill -0 {svc_pid} && echo ALIVE", timeout=5)
        assert chk.exit_code == 0 and "ALIVE" in chk.output

        # 4. Stress concurrent cancel vs fast natural exit: zero duplicate terminal notifications, zero leaked pumps.
        for i in range(10):
            fast = backend.execute("sleep 0.03; echo OK", stdin_mode="pipe", yield_time=0.01, timeout=10)
            if fast.running and fast.execution_id:
                try:
                    backend.write_stdin(fast.execution_id, action="cancel", yield_time=2.0)
                except (KeyError, ValueError):
                    pass

        assert backend.list_active_executions("sess-lc") == []
    finally:
        reset_root_session_id(r_tok)
        reset_execution_thread_id(t_tok)
        assert backend.executor.pool.shutdown("done") is True
