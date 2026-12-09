"""Reproducible performance benchmark suite for deep_agent_cli hot paths.

Run:
    .venv/bin/python tests/bench_perf.py --save /path/to/baseline.json
    .venv/bin/python tests/bench_perf.py --compare /path/to/baseline.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any


def _time_ms(fn, *, repeats: int = 1) -> float:
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / max(1, repeats)


def bench_cold_import_cli_main() -> float:
    """Measure cold subprocess `import agent.cli.main` latency (ms)."""
    def run() -> None:
        proc = subprocess.run(
            [sys.executable, "-c", "import agent.cli.main"],
            capture_output=True,
            text=True,
            check=True,
        )
        del proc

    # Take best of 2 to reduce OS page-cache noise.
    return min(_time_ms(run), _time_ms(run))


def bench_cold_import_catalog() -> float:
    """Measure cold subprocess `import agent.tools.catalog` latency (ms)."""
    def run() -> None:
        subprocess.run(
            [sys.executable, "-c", "import agent.tools.catalog"],
            capture_output=True,
            text=True,
            check=True,
        )

    return min(_time_ms(run), _time_ms(run))


def bench_streaming_redaction() -> float:
    """100 secrets across 124 KB streamed in 16B chunks (ms)."""
    from agent.redaction import SecretRef, StreamingSecretRedactor

    refs = tuple(
        SecretRef(
            f"$SECRET_{i}",
            f"sec{i:02d}_{chr(65 + i % 26)}{chr(97 + (i * 7) % 26)}-token-value-{i:04d}-xyz987654321",
        )
        for i in range(100)
    )
    payload = (
        'normal log line with some code and json payload {"a": 1, "b": "hello"}\n' * 1800
        + refs[50].value
        + "\n"
    )
    chunks = [payload[i : i + 16] for i in range(0, len(payload), 16)]

    def run() -> None:
        redactor = StreamingSecretRedactor(lambda: refs)
        out = [redactor.feed(c) for c in chunks]
        out.append(redactor.flush())
        assert "$SECRET_50" in "".join(out)

    return _time_ms(run, repeats=1)


def bench_output_truncation_stream() -> float:
    """2 MiB line-buffered output through _OutputCollector past 100 KiB limit with 20 secrets (ms)."""
    from agent.execution.process import _OutputCollector
    from agent.redaction import SecretRef

    refs = tuple(SecretRef(f"$S_{i}", f"tok_{i:02d}_secret_value_abcdef123456") for i in range(20))
    chunk = b"stdout build log line 0123456789 abcdefghijklmnopqrstuvwxyz\n" * 4  # 240 B
    count = (2 * 1024 * 1024) // len(chunk)  # ~8,738 chunks

    def run() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            emitted = 0

            def emit(*_args: Any, **_kwargs: Any) -> None:
                nonlocal emitted
                emitted += 1

            collector = _OutputCollector(
                tool_call_id="tc_bench",
                max_output_bytes=100_000,
                workspace_root=Path(tmp),
                emit=emit,
                execution_id="exec_bench",
                redaction_provider=lambda: refs,
            )
            try:
                for _ in range(count):
                    collector.append(chunk)
                collector.flush()
            finally:
                collector.close()

    return _time_ms(run, repeats=1)


def bench_tui_collapse_large_write() -> float:
    """Collapse/expand a 1,500-line completed write card (ms per toggle)."""
    from agent.cli.rendering import TranscriptRenderer
    from agent.cli.state import CliState, ToolBlock
    from agent.cli.theme import DEFAULT_THEME

    content = "\n".join(f"def generated_fn_{i}(x: int) -> int: return x + {i}" for i in range(1500))
    state = CliState()
    state.blocks.append(
        ToolBlock(
            tool_call_id="tc_big_write",
            name="write",
            arguments={"file_path": "/workspace/big_module.py", "content": content},
            output="Wrote file",
            artifact={"operation": "create"},
            status="completed",
        )
    )
    renderer = TranscriptRenderer(theme=DEFAULT_THEME, show_header=False)
    doc = renderer.render_document(state, width=120, lazy=True)
    doc.ensure_viewport(0, 40)

    def run() -> None:
        state.toggle_card("card:tc_big_write")
        d1 = renderer.render_document(state, width=120, lazy=True)
        d1.ensure_viewport(0, 40)
        state.toggle_card("card:tc_big_write")
        d2 = renderer.render_document(state, width=120, lazy=True)
        d2.ensure_viewport(0, 40)

    return _time_ms(run, repeats=1) / 2.0


def bench_tui_collapsed_python_output_tail() -> float:
    """Render collapsed 3,000-line execute card (ms)."""
    from agent.cli.rendering import TranscriptRenderer
    from agent.cli.state import CliState, ToolBlock
    from agent.cli.theme import DEFAULT_THEME

    out_text = "\n".join(f"log line {i:04d}: building module_{i}.py -> ok" for i in range(1, 3001))
    state = CliState()
    state.blocks.append(
        ToolBlock(
            tool_call_id="tc_big_exec",
            name="execute",
            arguments={"command": "pytest -v"},
            output=out_text,
            status="completed",
            exit_code=0,
        )
    )

    def run() -> None:
        renderer = TranscriptRenderer(theme=DEFAULT_THEME, show_header=False)
        doc = renderer.render_document(state, width=120, lazy=False)
        assert doc.line_count > 0

    return _time_ms(run, repeats=1)


def bench_tui_early_running_tool_tick() -> float:
    """Spinner tick cost with 1 running tool at index 0 + 800 completed blocks (ms/tick)."""
    from unittest.mock import patch
    from agent.cli.rendering import TranscriptRenderer
    from agent.cli.state import CliState, ToolBlock
    from agent.cli.theme import DEFAULT_THEME

    state = CliState()
    state.blocks.append(
        ToolBlock(
            tool_call_id="tc_bg",
            name="execute",
            arguments={"command": "npm run dev"},
            output="watching...\n",
            status="running",
        )
    )
    for i in range(800):
        state.blocks.append(
            ToolBlock(
                tool_call_id=f"tc_{i}",
                name="execute",
                arguments={"command": f"echo {i}"},
                output="ok\n",
                status="completed",
                exit_code=0,
            )
        )
    renderer = TranscriptRenderer(theme=DEFAULT_THEME, show_header=False)
    now = [100.0]
    with patch("time.monotonic", side_effect=lambda: now[0]):
        doc = renderer.render_document(state, width=120, lazy=True)
        doc.ensure_viewport(max(0, doc.line_count - 40), 40)

        def run() -> None:
            now[0] += 0.2
            d = renderer.render_document(state, width=120, lazy=True)
            d.ensure_viewport(max(0, d.line_count - 40), 40)

        return _time_ms(run, repeats=10)


def bench_companion_sixel_repeat() -> float:
    """Repeated sixel_frame(192x192) animation call (ms/frame)."""
    from agent.companion import image_protocol

    image_protocol.sixel_frame("lain", 0, 192, 192)
    return _time_ms(lambda: image_protocol.sixel_frame("lain", 0, 192, 192), repeats=5)


def bench_companion_pixel_icon_repeat() -> float:
    """Repeated render_pixel_icon call per UI frame (ms/call)."""
    from agent.companion.pixel_icon import render_pixel_icon

    return _time_ms(lambda: render_pixel_icon("lain", bg="#0B090D"), repeats=50)


def bench_stream_delta_callback_4k_tokens() -> float:
    """Stream 2,500 token chunks with <think> block through StreamDeltaCallback (ms)."""
    from langchain_core.messages import AIMessageChunk

    from agent.models.messages import StreamDeltaCallback

    tokens = (
        ["<think>"]
        + [f"step {i} reasoning text " for i in range(500)]
        + ["</think>"]
        + [f"answer word {i} " for i in range(2000)]
    )

    def run() -> None:
        events: list[tuple[str, str]] = []
        cb = StreamDeltaCallback(lambda kind, delta: events.append((kind, delta)))
        for tok in tokens:
            cb.on_llm_new_token(tok, chunk=type("C", (), {"message": AIMessageChunk(content=tok)})())
        assert len(events) > 1000

    return _time_ms(run, repeats=1)


def bench_secret_store_resolve_sandbox_secrets() -> float:
    """Resolve explicit on-demand sandbox secret_refs with 25 persistent secrets (20 host + 5 sandbox) (ms/call)."""
    from agent.secrets.store import SecretStore

    with tempfile.TemporaryDirectory() as tmp:
        store = SecretStore(config_dir=Path(tmp))
        entries = [
            (f"HOST_KEY_{i}", f"host-secret-value-{i}", "host", "persistent", (f"mcp:srv_{i}",))
            for i in range(20)
        ] + [
            (f"SANDBOX_KEY_{i}", f"sandbox-secret-value-{i}", "sandbox", "persistent", ())
            for i in range(5)
        ]
        store.set_secrets_atomic(entries, session_id="sess-1", overwrite=True)
        return _time_ms(
            lambda: store.resolve_sandbox_secrets(["SANDBOX_KEY_0", "SANDBOX_KEY_2"], session_id="sess-1"),
            repeats=5,
        )


def bench_session_store_startup_and_has_checkpoint() -> float:
    """SessionStore.__init__ + 20x has_checkpoint on DB with 30 sessions (ms)."""
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langchain_core.messages import HumanMessage, AIMessage

    from agent.sessions.store import SessionStore

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "sessions.sqlite"
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        # Seed 30 sessions with realistic multi-message checkpoints.
        for s in range(30):
            msgs = [
                HumanMessage(content=f"prompt {s}-{m} " + ("x" * 200))
                if m % 2 == 0
                else AIMessage(content=f"reply {s}-{m} " + ("y" * 400))
                for m in range(20)
            ]
            saver.put(
                {"configurable": {"thread_id": f"sess-{s:03d}", "checkpoint_ns": ""}},
                {
                    "v": 1,
                    "id": f"cp-{s:03d}",
                    "ts": "2026-01-01T00:00:00+00:00",
                    "channel_values": {"messages": msgs},
                    "channel_versions": {"messages": 1},
                    "versions_seen": {},
                    "pending_sends": [],
                },
                {"source": "loop", "step": 1, "writes": {}},
                {},
            )
        conn.close()

        def run() -> None:
            st = SessionStore(db_path)
            try:
                for s in range(20):
                    assert st.has_checkpoint(f"sess-{s:03d}")
            finally:
                st.close()

        return _time_ms(run, repeats=2)


def bench_mcp_bridge_acall() -> float:
    """50 fast async calls across SyncAsyncBridge.acall (ms total)."""
    from agent.mcp.bridge import SyncAsyncBridge

    bridge = SyncAsyncBridge()

    async def noop() -> int:
        return 1

    async def driver() -> None:
        for _ in range(10):
            assert await bridge.acall(noop(), timeout=5.0) == 1

    try:
        return _time_ms(lambda: asyncio.run(driver()), repeats=1)
    finally:
        bridge.shutdown()


BENCHMARKS: list[tuple[str, Any]] = [
    ("cold_import_cli_main_ms", bench_cold_import_cli_main),
    ("cold_import_catalog_ms", bench_cold_import_catalog),
    ("streaming_redaction_124kb_ms", bench_streaming_redaction),
    ("output_truncation_2mb_ms", bench_output_truncation_stream),
    ("tui_collapse_1500_write_ms", bench_tui_collapse_large_write),
    ("tui_collapsed_3000_py_tail_ms", bench_tui_collapsed_python_output_tail),
    ("tui_early_running_500_tick_ms", bench_tui_early_running_tool_tick),
    ("companion_sixel_repeat_ms", bench_companion_sixel_repeat),
    ("companion_pixel_icon_ms", bench_companion_pixel_icon_repeat),
    ("stream_delta_2500_tokens_ms", bench_stream_delta_callback_4k_tokens),
    ("secret_store_resolve_sandbox_ms", bench_secret_store_resolve_sandbox_secrets),
    ("session_store_startup_30_ms", bench_session_store_startup_and_has_checkpoint),
    ("mcp_bridge_10_acalls_ms", bench_mcp_bridge_acall),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="deep_agent_cli performance benchmark suite")
    parser.add_argument("--save", type=Path, default=None, help="Save results JSON to path")
    parser.add_argument("--compare", type=Path, default=None, help="Compare against baseline JSON")
    parser.add_argument("--only", type=str, default="", help="Substring filter for benchmark names")
    args = parser.parse_args()

    results: dict[str, float] = {}
    baseline: dict[str, float] = {}
    if args.compare and args.compare.exists():
        baseline = json.loads(args.compare.read_text(encoding="utf-8"))

    print(f"{'Benchmark':36s} {'Current (ms)':>14s}" + (f" {'Baseline (ms)':>14s} {'Speedup':>10s}" if baseline else ""))
    print("-" * (78 if baseline else 52))
    for name, fn in BENCHMARKS:
        if args.only and args.only not in name:
            continue
        ms = round(fn(), 4)
        results[name] = ms
        if baseline and name in baseline:
            base = baseline[name]
            ratio = (base / ms) if ms > 0 else float("inf")
            print(f"{name:36s} {ms:14.3f} {base:14.3f} {ratio:9.1f}x")
        else:
            print(f"{name:36s} {ms:14.3f}")

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved benchmark snapshot to {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
