"""Phase 7 real system-level Local Execution integration matrix (Linux + Bubblewrap)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time

from langchain_core.messages import AIMessage, ToolMessage
import pytest

from agent.bootstrap.config import Settings
from agent.execution.backend import BubblewrapBackend, select_backend
from agent.execution.filesystem import WorkspaceCompositeBackend
from agent.execution.network import reset_execute_network, set_execute_network
from agent.execution.ownership import (
    reset_execution_thread_id,
    reset_root_session_id,
    set_execution_thread_id,
    set_root_session_id,
)
from agent.execution.policy import SandboxConfig
from agent.runtime.runner import AgentRunner
from agent.secrets.store import SecretStore
from tests.conftest import scripted_model


def _open_local_backend(
    workspace: Path, *, mode: str = "restricted", config_dir: Path | None = None,
) -> WorkspaceCompositeBackend:
    workspace.mkdir(parents=True, exist_ok=True)
    cfg = SandboxConfig(workspace=workspace, mode=mode, protected_config_dir=config_dir)
    sel = select_backend(cfg)
    assert isinstance(sel.backend, WorkspaceCompositeBackend)
    return sel.backend


def _close_local_backend(backend: WorkspaceCompositeBackend) -> None:
    if isinstance(backend.executor, BubblewrapBackend):
        assert backend.executor.pool.shutdown("phase7 test done") is True


@pytest.mark.sandbox
@pytest.mark.parametrize("mode", ["restricted", "full-access"])
def test_real_bwrap_restricted_and_full_access_with_online_and_offline_workers(
    tmp_path: Path, mode: str,
) -> None:
    """Verify restricted vs full-access filesystem boundary and online vs offline worker namespace split."""
    ws = tmp_path / "ws"
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "config.yaml").write_text("secret: keep-out\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("before", encoding="utf-8")

    backend = _open_local_backend(ws, mode=mode, config_dir=cfg_dir)
    t_tok = set_execution_thread_id("sess-modes")
    r_tok = set_root_session_id("sess-modes")
    try:
        # Offline worker vs online worker have distinct network namespaces and share workspace files.
        tok_off = set_execute_network(False)
        try:
            r_off = backend.execute(
                "echo from-offline > shared.txt && readlink /proc/self/ns/net", timeout=10,
            )
            assert r_off.exit_code == 0, r_off.output
            off_ns = r_off.output.strip().splitlines()[-1]

            # Config dir MUST be masked in BOTH restricted and full-access.
            r_cfg = backend.execute(f"cat {cfg_dir / 'config.yaml'}", timeout=10)
            assert r_cfg.exit_code != 0 and "keep-out" not in r_cfg.output

            # Writing outside workspace: isolated from host in restricted, writes real host path in full-access.
            r_out = backend.execute(f"echo after > {outside}", timeout=10)
            if mode == "restricted":
                assert outside.read_text(encoding="utf-8") == "before"
                r_sys = backend.execute("touch /usr/cannot_write_restricted", timeout=10)
                assert r_sys.exit_code != 0
            else:
                assert r_out.exit_code == 0
                assert outside.read_text(encoding="utf-8").strip() == "after"
        finally:
            reset_execute_network(tok_off)

        tok_on = set_execute_network(True)
        try:
            r_on = backend.execute(
                "cat shared.txt && readlink /proc/self/ns/net", timeout=10,
            )
            assert r_on.exit_code == 0, r_on.output
            lines = r_on.output.strip().splitlines()
            assert "from-offline" in lines[0]
            on_ns = lines[-1]
            assert on_ns != off_ns, "online and offline workers must use separate network namespaces"
        finally:
            reset_execute_network(tok_on)
    finally:
        reset_root_session_id(r_tok)
        reset_execution_thread_id(t_tok)
        _close_local_backend(backend)


@pytest.mark.sandbox
def test_real_bwrap_non_interactive_pipe_and_pty_modes(tmp_path: Path) -> None:
    """Verify non-interactive (none), PIPE (write + EOF close), and PTY (interactive + Ctrl+C + resize)."""
    backend = _open_local_backend(tmp_path / "ws")
    t_tok = set_execution_thread_id("sess-io")
    r_tok = set_root_session_id("sess-io")
    try:
        # 1. Non-interactive (stdin_mode="none"): reading stdin gets immediate EOF.
        r_none = backend.execute("cat; echo EOF_OK", stdin_mode="none", timeout=10)
        assert r_none.exit_code == 0 and "EOF_OK" in r_none.output

        # 2. PIPE mode: interactive line I/O + explicit stdin close -> clean exit 0.
        r_pipe = backend.execute("cat", stdin_mode="pipe", yield_time=0.05, timeout=15)
        assert r_pipe.running and r_pipe.execution_id
        r_p1 = backend.write_stdin(r_pipe.execution_id, chars="pipe-msg\n", yield_time=0.2)
        assert "pipe-msg" in r_p1.output
        r_p2 = backend.write_stdin(r_pipe.execution_id, action="close", yield_time=1.0)
        assert not r_p2.running and r_p2.exit_code == 0

        # 3. PTY mode: isatty() is True, resize works, and \x03 (Ctrl+C) interrupts cleanly.
        pty_cmd = (
            "python3 -u -c 'import sys, time; "
            "print(\"TTY=\" + str(sys.stdin.isatty()), flush=True); "
            "time.sleep(30)'"
        )
        r_pty = backend.execute(pty_cmd, stdin_mode="pty", yield_time=0.4, timeout=15)
        assert r_pty.running and r_pty.execution_id
        out = r_pty.output
        for _ in range(10):
            if "TTY=True" in out:
                break
            poll = backend.write_stdin(r_pty.execution_id, chars="", yield_time=0.1)
            out += poll.output
        assert "TTY=True" in out
        backend.resize_execution(r_pty.execution_id, 30, 100, thread_id="sess-io")
        r_int = backend.write_stdin(r_pty.execution_id, chars="\x03", yield_time=1.5)
        assert not r_int.running
        assert r_int.exit_code != 0
    finally:
        reset_root_session_id(r_tok)
        reset_execution_thread_id(t_tok)
        _close_local_backend(backend)


@pytest.mark.sandbox
def test_real_bwrap_concurrent_commands_and_alternating_sessions(tmp_path: Path) -> None:
    """Verify multi-command concurrency in one session and clean alternating execution across sessions."""
    backend = _open_local_backend(tmp_path / "ws")
    store = SecretStore(tmp_path / "cfg", environ={})
    store.set_secret("SESS_A_KEY", "secret_for_sess_a_12345", scope="sandbox", storage="session", session_id="sess-a")
    backend.set_secret_provider(
        lambda sid, refs: store.resolve_sandbox_secrets(refs, session_id=sid),
        lambda: store.redaction_refs(),
        (store.acquire_redaction_hold, store.release_redaction_hold),
    )
    try:
        # 1. Four concurrent commands in the same session: zero output cross-talk.
        def _run_cmd(idx: int) -> tuple[int, int | None, str]:
            t = set_execution_thread_id("sess-conc")
            r = set_root_session_id("sess-conc")
            try:
                resp = backend.execute(
                    f"python3 -c 'import time; time.sleep(0.05); print(\"WORKER_OUT_{idx}\")'",
                    timeout=10,
                )
                return idx, resp.exit_code, resp.output
            finally:
                reset_root_session_id(r)
                reset_execution_thread_id(t)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_run_cmd, range(4)))
        for idx, code, out in results:
            assert code == 0, out
            assert f"WORKER_OUT_{idx}" in out
            for other in range(4):
                if other != idx:
                    assert f"WORKER_OUT_{other}" not in out

        # 2. Alternating sessions: sess-a uses a secret and exits cleanly -> sess-b runs cleanly!
        for cycle in range(3):
            ta, ra = set_execution_thread_id("sess-a"), set_root_session_id("sess-a")
            try:
                ra_res = backend.execute(
                    f"printf 'A{cycle}:%s' \"$SESS_A_KEY\"", timeout=10, secret_refs=["SESS_A_KEY"],
                )
                assert ra_res.exit_code == 0, ra_res.output
                assert f"A{cycle}:$SESS_A_KEY" in ra_res.output
                assert "secret_for_sess_a_12345" not in ra_res.output
            finally:
                reset_root_session_id(ra)
                reset_execution_thread_id(ta)

            tb, rb = set_execution_thread_id("sess-b"), set_root_session_id("sess-b")
            try:
                rb_res = backend.execute(f"echo B{cycle}:$SESS_A_KEY", timeout=10)
                assert rb_res.exit_code == 0, rb_res.output
                assert f"B{cycle}:" in rb_res.output
                assert "secret_for_sess_a_12345" not in rb_res.output
            finally:
                reset_root_session_id(rb)
                reset_execution_thread_id(tb)
    finally:
        _close_local_backend(backend)


@pytest.mark.sandbox
def test_real_bwrap_background_service_survives_and_dynamic_secret_rotate_revoke(tmp_path: Path) -> None:
    """Detached background service survives subsequent commands; rotating/revoking a secret keeps active output redacted."""
    ws = tmp_path / "ws"
    backend = _open_local_backend(ws)
    store = SecretStore(tmp_path / "cfg", environ={})
    val_v1 = "dynamic_secret_v1_alpha99"
    val_v2 = "dynamic_secret_v2_bravo88"
    store.set_secret("DYN_TOK", val_v1, scope="sandbox", storage="session", session_id="sess-dyn")
    backend.set_secret_provider(
        lambda sid, refs: store.resolve_sandbox_secrets(refs, session_id=sid),
        lambda: store.redaction_refs(session_id="sess-dyn"),
        (store.acquire_redaction_hold, store.release_redaction_hold),
    )
    t_tok = set_execution_thread_id("sess-dyn")
    r_tok = set_root_session_id("sess-dyn")
    try:
        # 1. Start a detached background service (marker loop) inside the worker and verify it stays alive across calls.
        svc_pid_file = ws / "svc.pid"
        start_svc = backend.execute(
            "nohup python3 -c 'import os, time; open(\"svc.pid\", \"w\").write(str(os.getpid())); time.sleep(30)' "
            "</dev/null >/dev/null 2>&1 &",
            timeout=10,
        )
        assert start_svc.exit_code == 0, start_svc.output
        for _ in range(40):
            if svc_pid_file.exists() and svc_pid_file.read_text(encoding="utf-8").strip():
                break
            time.sleep(0.05)
        svc_pid = svc_pid_file.read_text(encoding="utf-8").strip()
        assert svc_pid.isdigit()

        check_alive = backend.execute(f"kill -0 {svc_pid} && echo SVC_ALIVE", timeout=10)
        assert check_alive.exit_code == 0 and "SVC_ALIVE" in check_alive.output

        # 2. Launch an interactive process holding DYN_TOK (v1).
        cmd = (
            "python3 -u -c 'import os, sys; "
            "print(\"READY\", flush=True); "
            "line = sys.stdin.readline(); "
            "print(\"AFTER=\" + os.environ[\"DYN_TOK\"], flush=True)'"
        )
        running = backend.execute(cmd, stdin_mode="pipe", yield_time=0.3, timeout=15, secret_refs=["DYN_TOK"])
        assert running.running and running.execution_id

        # Rotate DYN_TOK -> v2 while process is still running, then verify new commands get v2.
        store.rotate_secret("DYN_TOK", val_v2, session_id="sess-dyn")
        r_v2 = backend.execute('printf "V2=%s" "$DYN_TOK"', timeout=10, secret_refs=["DYN_TOK"])
        assert r_v2.exit_code == 0 and "V2=$DYN_TOK" in r_v2.output and val_v2 not in r_v2.output

        # Revoke (delete) DYN_TOK while interactive process is STILL running!
        assert store.delete_secret("DYN_TOK", session_id="sess-dyn") is True

        # New command requesting revoked DYN_TOK MUST fail closed immediately!
        r_revoked = backend.execute('echo "$DYN_TOK"', timeout=10, secret_refs=["DYN_TOK"])
        assert r_revoked.exit_code != 0

        # Trigger remaining output from the still-running process -> v1 MUST STILL BE REDACTED!
        fin = backend.write_stdin(running.execution_id, chars="go\n", yield_time=1.0)
        assert not fin.running and fin.exit_code == 0
        assert val_v1 not in fin.output
        assert "$DYN_TOK" in fin.output

        # While svc_pid is still alive in the PID namespace, retired redaction hold is intentionally deferred!
        assert store.retired_count > 0

        # Clean up background service and close sandbox -> deferred redaction holds release & retired refs reclaim!
        backend.execute(f"kill {svc_pid} 2>/dev/null || true", timeout=10)
    finally:
        reset_root_session_id(r_tok)
        reset_execution_thread_id(t_tok)
        _close_local_backend(backend)
    assert store.retired_count == 0


@pytest.mark.sandbox
def test_real_bwrap_main_agent_and_subagent_concurrent_execution_and_cancel(tmp_path: Path) -> None:
    """Main Agent and background SubAgent run real bwrap commands concurrently; SubAgent cancel keeps main healthy."""
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = tmp_path / "cfg"
    settings = Settings(
        config_dir=cfg,
        resolved_deepseek_api_key="test-key",
        sandbox=SandboxConfig(workspace=ws, mode="restricted", protected_config_dir=cfg),
    )

    from langchain_core.language_models import BaseChatModel
    from langchain_core.outputs import ChatGeneration, ChatResult

    class _ConcurrentModel(BaseChatModel):
        calls: int = 0
        bg_id: str = ""

        def bind_tools(self, tools, **kwargs):  # type: ignore[override]
            return self

        @property
        def _llm_type(self) -> str:
            return "phase7-concurrent"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            # Detect whether this is the subagent turn by inspecting user message
            is_sub = any(getattr(m, "content", "") == "sleep in real bwrap" for m in messages)
            if is_sub:
                if any(isinstance(m, ToolMessage) for m in messages):
                    return ChatResult(generations=[ChatGeneration(message=AIMessage(content="sub-done"))])
                return ChatResult(generations=[ChatGeneration(message=AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "sub-exec", "name": "execute",
                        "args": {"command": "echo SUB_STARTED > sub.txt && sleep 20", "timeout": 25},
                    }],
                ))])

            # Main agent flow: start background subagent -> run own real bwrap cmd -> cancel subagent -> finish
            self.calls += 1
            if self.calls == 1:
                return ChatResult(generations=[ChatGeneration(message=AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "launch-bg", "name": "start_task",
                        "args": {"description": "sleep in real bwrap", "background": True},
                    }],
                ))])
            if self.calls == 2:
                for m in reversed(messages):
                    if isinstance(m, ToolMessage) and isinstance(m.artifact, dict) and m.artifact.get("run_id"):
                        self.bg_id = str(m.artifact["run_id"])
                        break
                # Run main agent command while subagent is executing inside bwrap!
                return ChatResult(generations=[ChatGeneration(message=AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "main-exec", "name": "execute",
                        "args": {"command": "echo MAIN_CONCURRENT_OK > main.txt && echo MAIN_CONCURRENT_OK"},
                    }],
                ))])
            if self.calls == 3:
                return ChatResult(generations=[ChatGeneration(message=AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "cancel-bg", "name": "cancel_task",
                        "args": {"run_id": self.bg_id},
                    }],
                ))])
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="both-ok"))])

    runner = AgentRunner(model=_ConcurrentModel(), settings=settings)
    try:
        runner.request_permission_change("allow")
        assert runner.apply_pending_config_if_idle()
        res = runner.invoke("run concurrent main and subagent")
        assert res.status == "completed" and res.output == "both-ok"
        assert (ws / "main.txt").read_text(encoding="utf-8").strip() == "MAIN_CONCURRENT_OK"
        # Wait briefly for cancelled subagent to finish reaping.
        assert runner.tasks.drop(wait=5.0) is True
        assert runner.tasks.background_count == 0
    finally:
        runner.close()
