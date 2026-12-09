"""Practical end-to-end performance benchmark covering all 9 runtime categories (cold vs warm).

Run:
    .venv/bin/python tests/bench_e2e.py --save /tmp/e2e-perf-0.4.0.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _fd_count() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return -1


def bench_cli_startup() -> dict[str, float]:
    """1. CLI Startup: subprocess --version (cold CLI entrypoint) and first-interactive CliApplication init."""
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-m", "agent.cli.main", "--version"], capture_output=True, check=True)
    cli_version_ms = (time.perf_counter() - t0) * 1000.0

    from deepagents.backends import StateBackend
    from langchain_core.messages import AIMessage
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from agent.cli.app import CliApplication
    from agent.runtime.runner import AgentRunner
    from tests.conftest import scripted_model

    t1 = time.perf_counter()
    runner = AgentRunner(model=scripted_model([AIMessage(content="ok")]), backend=StateBackend())
    try:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            _ = app._footer_text()
    finally:
        runner.close()
    first_interactive_ms = (time.perf_counter() - t1) * 1000.0
    return {
        "cli_cold_version_ms": round(cli_version_ms, 2),
        "cli_first_interactive_ready_ms": round(first_interactive_ms, 2),
    }


def bench_execution_and_streaming() -> dict[str, float]:
    """2 & 3. Execution (cold worker, warm worker, command launch) & Streaming (TTFO, throughput, backpressure)."""
    from agent.execution.backend import select_backend
    from agent.execution.ownership import (
        reset_execution_thread_id,
        reset_root_session_id,
        set_execution_thread_id,
        set_root_session_id,
    )
    from agent.execution.policy import SandboxConfig
    from agent.runtime.cancellation import _OUTPUT_EMITTER, set_output_emitter

    with tempfile.TemporaryDirectory(prefix="da-bench-exec-") as tmp:
        ws = Path(tmp) / "ws"
        ws.mkdir()
        sel = select_backend(SandboxConfig(workspace=ws, mode="restricted", protected_config_dir=Path(tmp) / "cfg"))
        backend = sel.backend
        t_tok = set_execution_thread_id("bench-exec")
        r_tok = set_root_session_id("bench-exec")
        try:
            # Cold worker + first command
            t0 = time.perf_counter()
            r0 = backend.execute("echo cold_ok", timeout=15)
            cold_worker_ms = (time.perf_counter() - t0) * 1000.0
            assert r0.exit_code == 0

            # Warm worker command launch latency (median of 10)
            warm_samples: list[float] = []
            for _ in range(10):
                ts = time.perf_counter()
                rw = backend.execute("echo warm_ok", timeout=10)
                warm_samples.append((time.perf_counter() - ts) * 1000.0)
                assert rw.exit_code == 0
            warm_samples.sort()
            warm_median_ms = warm_samples[len(warm_samples) // 2]

            # Streaming: Time-to-First-Output (TTFO)
            ttfo_holder: list[float] = []
            t_start = time.perf_counter()

            def _emit(_tc_id: str, chunk: str = "", *_args: Any, **_kwargs: Any) -> None:
                if chunk and not ttfo_holder:
                    ttfo_holder.append((time.perf_counter() - t_start) * 1000.0)

            emit_tok = set_output_emitter(_emit)
            try:
                r_ttfo = backend.execute("python3 -u -c 'print(\"FIRST\", flush=True)'", timeout=10)
            finally:
                _OUTPUT_EMITTER.reset(emit_tok)
            assert r_ttfo.exit_code == 0
            ttfo_ms = ttfo_holder[0] if ttfo_holder else (time.perf_counter() - t_start) * 1000.0

            # Streaming throughput & output backpressure truncation (4 MiB stdout -> 100 KiB cap)
            t_bp = time.perf_counter()
            r_bp = backend.execute(
                "python3 -c 'import sys; line = b\"0123456789\" * 10 + b\"\\n\"; "
                "sys.stdout.buffer.write(line * 40000)'",
                timeout=20,
            )
            bp_sec = time.perf_counter() - t_bp
            assert r_bp.exit_code == 0 and r_bp.truncated is True
            throughput_mb_s = (40000 * 101 / (1024 * 1024)) / max(bp_sec, 1e-6)
        finally:
            reset_root_session_id(r_tok)
            reset_execution_thread_id(t_tok)
            backend.executor.pool.shutdown("bench done")

    return {
        "exec_cold_worker_first_cmd_ms": round(cold_worker_ms, 2),
        "exec_warm_cmd_median_ms": round(warm_median_ms, 2),
        "stream_ttfo_ms": round(ttfo_ms, 2),
        "stream_4mb_backpressure_ms": round(bp_sec * 1000.0, 2),
        "stream_4mb_throughput_mb_s": round(throughput_mb_s, 2),
    }


def bench_tui() -> dict[str, float]:
    """4. TUI: 1,200-block long transcript scroll, collapse/expand, and window resize."""
    from agent.cli.rendering import TranscriptRenderer
    from agent.cli.state import CliState, ToolBlock
    from agent.cli.theme import DEFAULT_THEME

    state = CliState()
    for i in range(1200):
        state.blocks.append(
            ToolBlock(
                tool_call_id=f"tc-{i}",
                name="execute",
                arguments={"command": f"echo line-{i}"},
                output="\n".join(f"output {i}:{j}" for j in range(12)),
                status="completed",
                exit_code=0,
            )
        )
    renderer = TranscriptRenderer(theme=DEFAULT_THEME, show_header=False)

    t0 = time.perf_counter()
    doc = renderer.render_document(state, width=120, lazy=True)
    doc.ensure_viewport(max(0, doc.line_count - 40), 40)
    cold_render_ms = (time.perf_counter() - t0) * 1000.0

    # Scroll 20 viewport steps across long transcript
    t1 = time.perf_counter()
    step = max(1, doc.line_count // 20)
    for row in range(0, doc.line_count, step):
        doc.ensure_viewport(row, 40)
    scroll_20_ms = (time.perf_counter() - t1) * 1000.0

    # Collapse/expand toggle
    t2 = time.perf_counter()
    state.toggle_card("card:tc-600")
    d_col = renderer.render_document(state, width=120, lazy=True)
    d_col.ensure_viewport(max(0, d_col.line_count - 40), 40)
    state.toggle_card("card:tc-600")
    d_exp = renderer.render_document(state, width=120, lazy=True)
    d_exp.ensure_viewport(max(0, d_exp.line_count - 40), 40)
    toggle_ms = (time.perf_counter() - t2) * 1000.0 / 2.0

    # Window resize (120 -> 80 -> 160)
    t3 = time.perf_counter()
    for w in (80, 160, 100):
        dr = renderer.render_document(state, width=w, lazy=True)
        dr.ensure_viewport(max(0, dr.line_count - 30), 30)
    resize_avg_ms = (time.perf_counter() - t3) * 1000.0 / 3.0

    return {
        "tui_1200_blocks_cold_lazy_ms": round(cold_render_ms, 2),
        "tui_1200_blocks_scroll_20_steps_ms": round(scroll_20_ms, 2),
        "tui_collapse_expand_avg_ms": round(toggle_ms, 2),
        "tui_resize_avg_ms": round(resize_avg_ms, 2),
    }


def bench_subagents() -> dict[str, float]:
    """6. SubAgents: concurrent task throughput (4 parallel tasks) and cancel latency."""
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from agent.bootstrap.config import Settings
    from agent.execution.policy import SandboxConfig
    from agent.runtime.runner import AgentRunner

    with tempfile.TemporaryDirectory(prefix="da-bench-sub-") as tmp:
        ws = Path(tmp) / "ws"
        ws.mkdir()
        cfg = Path(tmp) / "cfg"
        settings = Settings(
            config_dir=cfg,
            resolved_deepseek_api_key="bench-key",
            sandbox=SandboxConfig(workspace=ws, mode="restricted", protected_config_dir=cfg),
        )

        class _BenchSubModel(BaseChatModel):
            step: int = 0
            cancel_id: str = ""

            def bind_tools(self, tools, **kwargs):  # type: ignore[override]
                return self

            @property
            def _llm_type(self) -> str:
                return "bench-sub"

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                for m in messages:
                    txt = str(getattr(m, "content", ""))
                    if txt.startswith("fast-task-"):
                        if any(isinstance(x, ToolMessage) for x in messages):
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"done-{txt}"))])
                        return ChatResult(generations=[ChatGeneration(message=AIMessage(
                            content="",
                            tool_calls=[{"id": f"e-{txt}", "name": "execute", "args": {"command": f"echo {txt}"}}],
                        ))])
                    if txt == "cancel-target":
                        if any(isinstance(x, ToolMessage) for x in messages):
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="cancelled"))])
                        return ChatResult(generations=[ChatGeneration(message=AIMessage(
                            content="",
                            tool_calls=[{"id": "e-sleep", "name": "execute", "args": {"command": "sleep 20", "timeout": 25}}],
                        ))])
                self.step += 1
                if self.step == 1:
                    return ChatResult(generations=[ChatGeneration(message=AIMessage(
                        content="",
                        tool_calls=[
                            {"id": f"t-{i}", "name": "start_task", "args": {"description": f"fast-task-{i}", "background": False}}
                            for i in range(4)
                        ],
                    ))])
                if self.step == 2:
                    return ChatResult(generations=[ChatGeneration(message=AIMessage(content="throughput-done"))])
                if self.step == 3:
                    return ChatResult(generations=[ChatGeneration(message=AIMessage(
                        content="",
                        tool_calls=[{"id": "bg-c", "name": "start_task", "args": {"description": "cancel-target", "background": True}}],
                    ))])
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="bg-launched"))])

        runner = AgentRunner(model=_BenchSubModel(), settings=settings)
        try:
            runner.request_permission_change("allow")
            assert runner.apply_pending_config_if_idle()

            t0 = time.perf_counter()
            res = runner.invoke("run 4 parallel subagents")
            batch_ms = (time.perf_counter() - t0) * 1000.0
            assert res.status == "completed"

            res2 = runner.invoke("launch cancellable background subagent")
            assert res2.status == "completed"
            time.sleep(0.15)
            t1 = time.perf_counter()
            assert runner.tasks.drop(wait=10.0) is True
            cancel_ms = (time.perf_counter() - t1) * 1000.0
        finally:
            runner.close()

    return {
        "subagent_4_parallel_bwrap_ms": round(batch_ms, 2),
        "subagent_cancel_drain_ms": round(cancel_ms, 2),
    }


def bench_mcp() -> dict[str, float]:
    """7. MCP: cold connect, warm reconnect/refresh, and real local HTTP MCP server call latency."""
    from agent.mcp.config import MCPServerConfig
    from agent.mcp.manager import MCPManager
    from tests.mcp_fixture import HttpFixture

    fixture = HttpFixture()
    try:
        with tempfile.TemporaryDirectory(prefix="da-bench-mcp-") as tmp:
            mgr = MCPManager(Path(tmp) / "mcp.json")
            srv = MCPServerConfig(name="local", transport="streamable_http", url=fixture.url)
            try:
                t0 = time.perf_counter()
                res_cold = mgr.add(srv)
                cold_connect_ms = (time.perf_counter() - t0) * 1000.0
                assert res_cold.ok, res_cold.message

                t1 = time.perf_counter()
                res_warm = mgr.test("local")
                warm_connect_ms = (time.perf_counter() - t1) * 1000.0
                assert res_warm.ok, res_warm.message

                _, tools = mgr.snapshot()
                echo_tool = next(t for t in tools if t.name == "mcp__local__echo")
                call_samples: list[float] = []
                for i in range(10):
                    tc = time.perf_counter()
                    out = echo_tool.invoke({"text": f"ping-{i}"})
                    call_samples.append((time.perf_counter() - tc) * 1000.0)
                    assert f"ping-{i}" in str(out)
                call_samples.sort()
                call_median_ms = call_samples[len(call_samples) // 2]
            finally:
                mgr.close()
    finally:
        fixture.close()

    return {
        "mcp_cold_connect_ms": round(cold_connect_ms, 2),
        "mcp_warm_test_connect_ms": round(warm_connect_ms, 2),
        "mcp_real_call_median_ms": round(call_median_ms, 2),
    }


def bench_ssh() -> dict[str, float]:
    """8. SSH: initial connect (ephemeral sshd), manual reconnect, and warm remote command latency."""
    from agent.secrets.store import SecretStore
    from agent.ssh.config import SSHHostProfile
    from agent.ssh.manager import SSHManager
    from tests.test_ssh_real_sshd_integration import start_ephemeral_sshd

    with tempfile.TemporaryDirectory(prefix="da-bench-ssh-") as tmp:
        root = Path(tmp)
        server = start_ephemeral_sshd(root / "sshd")
        cfg_dir = root / "cfg"
        ws = root / "ws"
        remote_dir = root / "remote"
        ws.mkdir()
        remote_dir.mkdir()
        store = SecretStore(cfg_dir)
        mgr = SSHManager(config_dir=cfg_dir, secret_store=store, local_workspace=ws, known_hosts=server.known_hosts)
        profile = SSHHostProfile(
            alias="benchssh", host="127.0.0.1", port=server.port, user=server.user,
            remote_dir=str(remote_dir), identity_file=str(server.user_key_encrypted),
        )
        try:
            t0 = time.perf_counter()
            backend = mgr.prepare_connection(
                profile, session_id="s-bench", secret=server.user_key_passphrase, save_storage="session",
            )
            mgr.commit_active_backend(backend, session_id="s-bench")
            initial_connect_ms = (time.perf_counter() - t0) * 1000.0

            # Warm remote command latency (median of 10)
            cmd_samples: list[float] = []
            for _ in range(10):
                tc = time.perf_counter()
                r = backend.execute("echo ssh_warm_ok", timeout=10)
                cmd_samples.append((time.perf_counter() - tc) * 1000.0)
                assert r.exit_code == 0
            cmd_samples.sort()
            warm_cmd_median_ms = cmd_samples[len(cmd_samples) // 2]

            # Reconnect latency
            t1 = time.perf_counter()
            reconn = mgr.prepare_reconnect(session_id="s-bench")
            old = mgr.commit_active_backend(reconn, session_id="s-bench")
            reconnect_ms = (time.perf_counter() - t1) * 1000.0
            if old is not None:
                old.close(stop_services=False)
        finally:
            mgr.disconnect(stop_services=False)
            server.stop()

    return {
        "ssh_initial_connect_ms": round(initial_connect_ms, 2),
        "ssh_reconnect_ms": round(reconnect_ms, 2),
        "ssh_warm_remote_cmd_median_ms": round(warm_cmd_median_ms, 2),
    }


def bench_secrets() -> dict[str, float]:
    """9. Secrets: on-demand resolve_sandbox_secrets (cold persistent decrypt vs warm cache) & streaming redaction."""
    from agent.redaction import StreamingSecretRedactor
    from agent.secrets.store import SecretStore

    with tempfile.TemporaryDirectory(prefix="da-bench-sec-") as tmp:
        cfg_dir = Path(tmp) / "cfg"
        store1 = SecretStore(cfg_dir, environ={})
        for i in range(25):
            store1.set_secret(
                f"SEC_{i:02d}", f"secret_payload_value_{i:02d}_abcdef987654",
                scope="sandbox", storage="persistent",
            )
        # Cold store instance: decrypts encrypted records from disk
        store_cold = SecretStore(cfg_dir, environ={})
        t0 = time.perf_counter()
        resolved_cold = store_cold.resolve_sandbox_secrets(["SEC_05", "SEC_15"], session_id="s1")
        cold_resolve_ms = (time.perf_counter() - t0) * 1000.0
        assert len(resolved_cold) == 2

        # Warm cache resolve (average over 200 lookups)
        t1 = time.perf_counter()
        for _ in range(200):
            resolved_warm = store_cold.resolve_sandbox_secrets(["SEC_05", "SEC_15"], session_id="s1")
            assert len(resolved_warm) == 2
        warm_resolve_ms = (time.perf_counter() - t1) * 1000.0 / 200.0

        # Streaming redaction correctness + latency on 256 KB stream with split-boundary secrets
        refs = store_cold.redaction_refs(session_id="s1")
        secret_sample = resolved_cold["SEC_05"]
        stream = ("log entry ok status=200 latency=1.2ms\n" * 6500) + f"token={secret_sample}\n"
        t2 = time.perf_counter()
        red = StreamingSecretRedactor(lambda: refs)
        parts = [red.feed(stream[i : i + 32]) for i in range(0, len(stream), 32)]
        parts.append(red.flush())
        redacted = "".join(parts)
        redact_256kb_ms = (time.perf_counter() - t2) * 1000.0
        assert secret_sample not in redacted and "$SEC_05" in redacted

    return {
        "secrets_cold_resolve_2_of_25_ms": round(cold_resolve_ms, 3),
        "secrets_warm_resolve_2_of_25_ms": round(warm_resolve_ms, 4),
        "secrets_stream_redact_256kb_ms": round(redact_256kb_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end 9-category performance benchmark")
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args()

    gc.collect()
    rss_start = _rss_mb()
    fd_start = _fd_count()
    threads_start = threading.active_count()

    results: dict[str, Any] = {}
    results.update(bench_cli_startup())
    results.update(bench_execution_and_streaming())
    results.update(bench_tui())
    results.update(bench_subagents())
    results.update(bench_mcp())
    results.update(bench_ssh())
    results.update(bench_secrets())

    gc.collect()
    results["runtime_rss_start_mb"] = round(rss_start, 2)
    results["runtime_rss_end_mb"] = round(_rss_mb(), 2)
    results["runtime_fd_start"] = fd_start
    results["runtime_fd_end"] = _fd_count()
    results["runtime_threads_start"] = threads_start
    results["runtime_threads_end"] = threading.active_count()

    print(f"{'Metric':<42} {'Value':>12}")
    print("-" * 56)
    for k, v in results.items():
        print(f"{k:<42} {v:>12}")

    if args.save is not None:
        args.save.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved E2E benchmark snapshot to {args.save}")


if __name__ == "__main__":
    main()
