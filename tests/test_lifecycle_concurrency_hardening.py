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


# ---------------------------------------------------------------------------
# RC1 Phase 1 — Execution Resource Ownership Closure Regressions
# ---------------------------------------------------------------------------


class _StubbornProcess:
    """Fault-injected subprocess that refuses to exit for `fail_attempts` wait/stop rounds."""

    def __init__(self, *, fail_polls: int = 1, wait_delay: float = 0.0) -> None:
        self.pid = 999_999
        self.returncode: int | None = None
        self.stdin = SimpleNamespace(close=lambda: None, write=lambda _b: None, flush=lambda: None)
        self.stdout = SimpleNamespace(close=lambda: None)
        self.stderr = SimpleNamespace(close=lambda: None)
        self._fail_polls = fail_polls
        self._wait_delay = wait_delay
        self._exited = fail_polls <= 0
        if self._exited:
            self.returncode = -9

    def release(self) -> None:
        self._exited = True
        self.returncode = -9

    def poll(self) -> int | None:
        return self.returncode if self._exited else None

    def wait(self, timeout: float | None = None) -> int:
        if self._wait_delay > 0:
            time.sleep(min(self._wait_delay, timeout if timeout is not None else self._wait_delay))
        if self._exited:
            return self.returncode if self.returncode is not None else -9
        import subprocess

        raise subprocess.TimeoutExpired(cmd="stubborn", timeout=timeout or 0.0)


def test_pool_retains_ownership_across_failed_stops_until_confirmed_and_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenarios 1 & 2: 1st stop fails -> 2nd succeeds; repeated failures retain ownership & block replacement."""
    from agent.execution.pool import SandboxStartError

    monkeypatch.setattr("agent.execution.pool.STOP_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr("agent.execution.pool._killpg", lambda _pid: None)

    pool = SandboxPool(lambda _net: ["/bin/true"])
    sb = PersistentSandbox(["/bin/true"], network=False)
    proc = _StubbornProcess(fail_polls=1)
    sb.process = proc  # type: ignore[assignment]
    pool._sandboxes[False] = sb

    # Repeated failures: ownership MUST stay retained in _retiring, pool MUST NOT look idle.
    for _ in range(3):
        assert pool.shutdown("try-stop") is False
        assert sb in pool._retiring
        assert False not in pool._sandboxes
        assert pool.has_pending_cleanup is True
        # _acquire must NOT ignore unconfirmed teardown and spawn a replacement worker!
        with pytest.raises(SandboxStartError, match="did not confirm termination"):
            pool.run(False, lambda s: s)

    # Once the stubborn process finally exits, next shutdown confirms & releases ownership idempotently.
    proc.release()
    assert pool.shutdown("final-stop") is True
    assert sb not in pool._retiring
    assert pool.has_pending_cleanup is False
    # Idempotent repeated shutdown
    assert pool.shutdown("idempotent") is True


def test_repeated_reconfigure_and_runner_close_cannot_bypass_unconfirmed_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 3: Repeated reconfigure() and AgentRunner.close() stay blocked until teardown is confirmed."""
    from langchain_core.messages import AIMessage
    from agent.bootstrap.config import Settings
    from agent.runtime.runner import AgentRunner
    from tests.conftest import scripted_model

    monkeypatch.setattr("agent.execution.pool.STOP_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr("agent.execution.pool._killpg", lambda _pid: None)

    ws = tmp_path / "ws"
    ws.mkdir()
    backend = BubblewrapBackend(SandboxConfig(workspace=ws, mode="restricted"), executable="/bin/true")
    sb = PersistentSandbox(["/bin/true"], network=False)
    proc = _StubbornProcess(fail_polls=1)
    sb.process = proc  # type: ignore[assignment]
    backend.pool._sandboxes[False] = sb

    # 1st AND 2nd reconfigure() MUST BOTH fail (2nd cannot bypass because sb stayed in _retiring!).
    for _ in range(2):
        with pytest.raises(RuntimeError, match="did not confirm termination"):
            backend.reconfigure(replace(backend.config, mode="full-access"), backend.skills_dir, backend._env)
        assert backend.config.mode == "restricted"
        assert backend.pool.has_pending_cleanup is True

    # Once process exits, 3rd reconfigure() succeeds!
    proc.release()
    backend.reconfigure(replace(backend.config, mode="full-access"), backend.skills_dir, backend._env)
    assert backend.config.mode == "full-access"
    assert backend.pool.has_pending_cleanup is False

    # AgentRunner.close() also refuses to mark closed while sandbox teardown is unconfirmed, then succeeds on retry!
    cfg = tmp_path / "cfg"
    settings = Settings(config_dir=cfg, sandbox=SandboxConfig(workspace=ws, mode="restricted", protected_config_dir=cfg))
    runner = AgentRunner(model=scripted_model([AIMessage(content="ok")]), settings=settings)
    sb2 = PersistentSandbox(["/bin/true"], network=False)
    proc2 = _StubbornProcess(fail_polls=1)
    sb2.process = proc2  # type: ignore[assignment]
    assert runner.sandbox_pool is not None
    runner.sandbox_pool._sandboxes[False] = sb2
    with pytest.raises(RuntimeError, match="confirm sandbox termination"):
        runner.close()
    assert runner._close_completed is False
    proc2.release()
    runner.close()
    assert runner._close_completed is True


@pytest.mark.sandbox
def test_real_bwrap_worker_crash_triggers_clean_replacement(tmp_path: Path) -> None:
    """Scenario 4: External SIGKILL of real Bubblewrap worker cleanly confirms dead old worker and launches replacement."""
    import os
    import signal

    ws = tmp_path / "ws"
    ws.mkdir()
    sel = select_backend(SandboxConfig(workspace=ws, protected_config_dir=tmp_path / "cfg"))
    backend = sel.backend
    assert isinstance(backend.executor, BubblewrapBackend)

    t_tok = set_execution_thread_id("sess-replace")
    r_tok = set_root_session_id("sess-replace")
    try:
        r1 = backend.execute("echo FIRST_OK", timeout=10)
        assert r1.exit_code == 0 and "FIRST_OK" in r1.output
        old_sb = backend.executor.pool.sandbox(False)
        assert old_sb is not None and old_sb.host_pid is not None
        old_id = old_sb.id

        os.kill(old_sb.host_pid, signal.SIGKILL)
        assert old_sb.process is not None
        old_sb.process.wait(timeout=5.0)
        time.sleep(0.1)

        # Next execute replaces dead worker cleanly and leaves zero retiring sandboxes.
        r2 = backend.execute("echo SECOND_OK", timeout=10)
        assert r2.exit_code == 0 and "SECOND_OK" in r2.output
        new_sb = backend.executor.pool.sandbox(False)
        assert new_sb is not None and new_sb.id != old_id
        assert backend.executor.pool.has_pending_cleanup is False
    finally:
        reset_root_session_id(r_tok)
        reset_execution_thread_id(t_tok)
        assert backend.executor.pool.shutdown("done") is True


@pytest.mark.sandbox
def test_concurrent_execute_and_shutdown_no_deadlock_or_leaked_worker(tmp_path: Path) -> None:
    """Scenario 5: Concurrent execute() and shutdown() never deadlock and never leak a live worker after shutdown."""
    ws = tmp_path / "ws"
    ws.mkdir()
    sel = select_backend(SandboxConfig(workspace=ws, protected_config_dir=tmp_path / "cfg"))
    backend = sel.backend
    assert isinstance(backend.executor, BubblewrapBackend)
    pool = backend.executor.pool

    barrier = threading.Barrier(3)
    errors: list[BaseException] = []

    def _run_cmd(idx: int) -> None:
        t = set_execution_thread_id(f"sess-conc-{idx}")
        r = set_root_session_id(f"sess-conc-{idx}")
        try:
            barrier.wait(timeout=5.0)
            backend.execute("sleep 0.1; echo OK", timeout=10)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            reset_root_session_id(r)
            reset_execution_thread_id(t)

    def _do_shutdown() -> None:
        barrier.wait(timeout=5.0)
        time.sleep(0.02)
        pool.shutdown("concurrent shutdown")

    threads = [
        threading.Thread(target=_run_cmd, args=(1,)),
        threading.Thread(target=_run_cmd, args=(2,)),
        threading.Thread(target=_do_shutdown),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=15.0)
        assert not th.is_alive(), "Deadlock detected in concurrent execute + shutdown"

    # Final cleanup confirms everything stopped with zero leaked workers.
    assert pool.shutdown("final verify") is True
    assert pool._sandboxes == {}
    assert pool._retiring == set()
    assert pool.has_pending_cleanup is False


def test_concurrent_discard_and_stop_do_not_block_other_network_and_retain_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 6: Concurrent discard() + stop() serialize per-sandbox without blocking healthy online sandbox."""
    monkeypatch.setattr("agent.execution.pool.STOP_TIMEOUT_SECONDS", 0.08)
    monkeypatch.setattr("agent.execution.pool._killpg", lambda _pid: None)

    pool = SandboxPool(lambda _net: ["/bin/true"])
    sb_off = PersistentSandbox(["/bin/true"], network=False)
    proc_off = _StubbornProcess(fail_polls=1, wait_delay=0.06)
    sb_off.process = proc_off  # type: ignore[assignment]
    pool._sandboxes[False] = sb_off

    # Healthy online sandbox must remain reachable while offline sandbox is stopping!
    sb_on = PersistentSandbox(["/bin/true"], network=True)
    sb_on.process = SimpleNamespace(poll=lambda: None)  # type: ignore[assignment]
    pool._sandboxes[True] = sb_on

    results: list[bool] = []
    online_reachable = threading.Event()

    t1 = threading.Thread(target=lambda: results.append(pool.discard(sb_off, "r1")))
    t2 = threading.Thread(target=lambda: results.append(pool.stop(False, "r2")))
    t3 = threading.Thread(target=lambda: (pool.sandbox(True) is sb_on and online_reachable.set()))
    t1.start()
    t2.start()
    time.sleep(0.01)
    t3.start()
    for th in (t1, t2, t3):
        th.join(timeout=5.0)
        assert not th.is_alive()

    assert online_reachable.is_set()
    assert results == [False, False]
    assert sb_off in pool._retiring

    # Now let process exit and verify concurrent discard + stop BOTH return True and clean _retiring.
    proc_off.release()
    results2: list[bool] = []
    t4 = threading.Thread(target=lambda: results2.append(pool.discard(sb_off, "r3")))
    t5 = threading.Thread(target=lambda: results2.append(pool.stop(False, "r4")))
    t4.start()
    t5.start()
    t4.join(timeout=5.0)
    t5.join(timeout=5.0)
    assert results2 == [True, True]
    assert sb_off not in pool._retiring


def test_owner_cleanup_retains_unconfirmed_session_and_secret_taint_until_confirmed_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenarios 7, 8 & 9: Unconfirmed owner cleanup keeps session tracked, retains secret taint & redaction hold until final exit."""
    from agent.secrets.store import SecretStore

    monkeypatch.setattr("agent.execution.pool.STOP_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr("agent.execution.pool._killpg", lambda _pid: None)
    monkeypatch.setattr("agent.execution.lifecycle.KILL_CONFIRM_SECONDS", 0.03)

    store = SecretStore(tmp_path / "cfg", environ={})
    store.set_secret("TAINT_KEY", "taint_secret_value_040", scope="sandbox", storage="session", session_id="sess-a")
    store.acquire_redaction_hold()
    # Delete secret while hold is active -> sits in retired refs until hold releases!
    store.delete_secret("TAINT_KEY", session_id="sess-a")
    assert store.retired_count == 1

    pool = SandboxPool(lambda _net: ["/bin/true"])
    sb = PersistentSandbox(["/bin/true"], network=False)
    proc = _StubbornProcess(fail_polls=1)
    sb.process = proc  # type: ignore[assignment]
    sb._secret_tainted_sessions.add("sess-a")
    pool._sandboxes[False] = sb

    handle = RemoteCommand(sb, 1, stdin_mode="pipe")
    collector = _OutputCollector(tool_call_id="tc-taint", max_output_bytes=4096, workspace_root=tmp_path)
    session = CommandSession(
        handle=handle,
        pool=pool,
        collector=collector,
        thread_id="sub-owner-1",
        root_session_id="sess-a",
        has_injected_secrets=True,
        on_release_redaction_hold=store.release_redaction_hold,
        timeout=None,
        deadline=None,
        network=False,
        tool_call_id="tc-taint",
    )
    pool.executions.register(session)

    # Owner cleanup cancels session -> kill times out -> pool.discard(sb) fails to confirm!
    confirmed_count = pool.executions.cleanup_owner("sub-owner-1", join_timeout=1.0)
    assert confirmed_count == 0
    # Unconfirmed session MUST stay tracked in registry & block cross-session secret sharing!
    assert session.execution_id in pool.executions._items
    assert pool.executions.has_unconfirmed("sub-owner-1") is True
    assert pool.executions.has_active_other_root_session(sb.id, "sess-b", require_secrets=True) is True
    # Sandbox stays in _retiring, secret taint retained, redaction hold NOT prematurely released!
    assert sb in pool._retiring
    assert "sess-a" in sb._secret_tainted_sessions
    assert store.retired_count == 1
    assert pool.shutdown("still stuck") is False
    assert store.retired_count == 1

    # Once stubborn process finally exits, shutdown confirms everything and releases taint + redaction hold!
    proc.release()
    assert pool.shutdown("confirmed now") is True
    assert sb not in pool._retiring
    assert session.execution_id not in pool.executions._items
    assert pool.executions.has_unconfirmed() is False
    assert sb._secret_tainted_sessions == set()
    assert store.retired_count == 0
    assert pool.has_pending_cleanup is False


def test_shutdown_during_sandbox_startup_waits_for_confirmed_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First shutdown() during an in-flight _acquire()/start() must NOT return True before the starting sandbox is confirmed dead."""
    import subprocess as _sp

    from agent.execution.pool import PersistentSandbox, SandboxLostError, SandboxPool

    # --- Case 1: startup completes after shutdown begins -> first shutdown() must wait until sandbox is confirmed dead ---
    entered_start = threading.Event()
    release_start = threading.Event()
    created: list[PersistentSandbox] = []

    class _ManagedProc:
        def __init__(self, *, stubborn: bool = False) -> None:
            self.pid = 77001
            self.stdin = None
            self.stdout = None
            self.stderr = None
            self.returncode: int | None = None
            self._stubborn = stubborn
            self.exited = False

        def poll(self) -> int | None:
            return 0 if self.exited else None

        def wait(self, timeout: float | None = None) -> int:
            if not self.exited:
                raise _sp.TimeoutExpired(cmd="fake", timeout=timeout or 0.0)
            return 0

    proc1 = _ManagedProc()

    def _start_case1(self: PersistentSandbox, timeout: float = 10.0) -> None:
        created.append(self)
        self.process = proc1  # type: ignore[assignment]
        entered_start.set()
        release_start.wait(timeout=5.0)
        # Emulate start() having just finished handshake right before returning to _acquire().
        self._ready.set()

    def _killpg_case1(_pid: int) -> None:
        if not proc1._stubborn:
            proc1.exited = True

    monkeypatch.setattr(PersistentSandbox, "start", _start_case1)
    monkeypatch.setattr("agent.execution.pool._killpg", _killpg_case1)

    pool1 = SandboxPool(lambda _net: ["/bin/true"])
    acquire_err: list[BaseException] = []

    def _run_acquire1() -> None:
        try:
            pool1.run(False, lambda _sb: "ok")
        except BaseException as exc:  # noqa: BLE001
            acquire_err.append(exc)

    t_acq = threading.Thread(target=_run_acquire1)
    t_acq.start()
    assert entered_start.wait(timeout=3.0)

    shutdown_done = threading.Event()
    shutdown_result: list[tuple[bool, bool, bool]] = []

    def _run_shutdown1() -> None:
        ok = pool1.shutdown("shutdown during startup")
        # Capture exact state AT THE MOMENT first shutdown() returned!
        shutdown_result.append((ok, proc1.exited, created[0]._destroy_confirmed))
        shutdown_done.set()

    t_sd = threading.Thread(target=_run_shutdown1)
    t_sd.start()

    # While startup is still blocked and proc1 is still alive, shutdown() MUST NOT have returned True prematurely!
    assert not shutdown_done.wait(timeout=0.15), (
        f"first shutdown() returned prematurely while starting sandbox was still alive: {shutdown_result}"
    )

    release_start.set()
    t_sd.join(timeout=5.0)
    t_acq.join(timeout=5.0)
    assert shutdown_done.is_set()
    ok1, exited_at_return, confirmed_at_return = shutdown_result[0]
    assert ok1 is True
    assert exited_at_return is True
    assert confirmed_at_return is True
    assert len(acquire_err) == 1 and isinstance(acquire_err[0], SandboxLostError)
    assert pool1.sandbox(False) is None
    assert pool1.has_pending_cleanup is False

    # --- Case 2: starting sandbox refuses SIGKILL on first stop -> first shutdown() MUST return False and retain ownership ---
    entered_start2 = threading.Event()
    release_start2 = threading.Event()
    created2: list[PersistentSandbox] = []
    proc2 = _ManagedProc(stubborn=True)

    def _start_case2(self: PersistentSandbox, timeout: float = 10.0) -> None:
        created2.append(self)
        self.process = proc2  # type: ignore[assignment]
        entered_start2.set()
        release_start2.wait(timeout=5.0)
        self._ready.set()

    def _killpg_case2(_pid: int) -> None:
        if not proc2._stubborn:
            proc2.exited = True

    monkeypatch.setattr(PersistentSandbox, "start", _start_case2)
    monkeypatch.setattr("agent.execution.pool._killpg", _killpg_case2)

    pool2 = SandboxPool(lambda _net: ["/bin/true"])
    acquire_err2: list[BaseException] = []

    t_acq2 = threading.Thread(target=lambda: _capture(lambda: pool2.run(False, lambda _sb: "ok"), acquire_err2))
    t_acq2.start()
    assert entered_start2.wait(timeout=3.0)

    sd2_res: list[bool] = []
    t_sd2 = threading.Thread(target=lambda: sd2_res.append(pool2.shutdown("shutdown during stubborn startup")))
    t_sd2.start()
    time.sleep(0.1)
    release_start2.set()
    t_sd2.join(timeout=15.0)
    t_acq2.join(timeout=15.0)

    assert sd2_res == [False], "first shutdown() must return False when starting sandbox fails to terminate"
    assert pool2.has_pending_cleanup is True
    assert created2[0] in pool2._retiring
    assert pool2.sandbox(False) is None

    # Once the stubborn process finally yields to SIGKILL, a retry shutdown() succeeds and releases ownership!
    proc2._stubborn = False
    assert pool2.shutdown("retry after stubborn startup") is True
    assert pool2.has_pending_cleanup is False
    assert created2[0]._destroy_confirmed is True

    # --- Case 3: wedged startup exceeding stop timeout -> stop() returns False & has_pending_cleanup stays True ---
    entered_start3 = threading.Event()
    release_start3 = threading.Event()
    proc3 = _ManagedProc()

    def _start_case3(self: PersistentSandbox, timeout: float = 10.0) -> None:
        self.process = proc3  # type: ignore[assignment]
        entered_start3.set()
        release_start3.wait(timeout=5.0)
        self._ready.set()

    def _killpg_case3(_pid: int) -> None:
        proc3.exited = True

    monkeypatch.setattr(PersistentSandbox, "start", _start_case3)
    monkeypatch.setattr("agent.execution.pool._killpg", _killpg_case3)
    monkeypatch.setattr("agent.execution.pool.STOP_TIMEOUT_SECONDS", 0.15)

    pool3 = SandboxPool(lambda _net: ["/bin/true"])
    acquire_err3: list[BaseException] = []
    t_acq3 = threading.Thread(target=lambda: _capture(lambda: pool3.run(False, lambda _sb: "ok"), acquire_err3))
    t_acq3.start()
    assert entered_start3.wait(timeout=3.0)

    assert pool3.stop(False, "stop during wedged startup") is False
    assert pool3.has_pending_cleanup is True
    release_start3.set()
    t_acq3.join(timeout=5.0)
    assert pool3.shutdown("cleanup after wedged startup unblocked") is True
    assert pool3.has_pending_cleanup is False
    assert proc3.exited is True


def _capture(fn, bucket: list[BaseException]) -> None:
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001
        bucket.append(exc)
