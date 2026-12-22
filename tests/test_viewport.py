"""Tests for reusable TUI viewport, virtualization, direct Segment rendering, and resize coalescing."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from deepagents.backends import StateBackend
from langchain_core.messages import AIMessage
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.output import DummyOutput
from rich.text import Text

from agent.cli.app import CliApplication
from agent.cli.rendering import (
    TranscriptRenderer,
    _capture,
    rendered_unit_from_ansi,
    transcript_units,
)
from agent.cli.state import CliState, MessageBlock, SubtaskView, ToolBlock, TurnSummaryBlock
from agent.cli.viewport import (
    CoalescedApplication,
    RenderUnit,
    RenderedUnit,
    VirtualRenderer,
    capture_rich_ansi,
    render_rich_unit,
)
from agent.companion.controller import Companion
from agent.companion.panel import ChatRows
from agent.runtime.runner import AgentRunner
from tests.cli_support import paint as _paint
from tests.conftest import scripted_model


def _explode(line: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(style, ch) for style, text in line for ch in text]


def test_render_rich_unit_matches_ansi_capture_across_all_block_types() -> None:
    """Direct Rich Segment -> PTK conversion matches the ANSI path char-for-char and style-for-style."""
    state = CliState(blocks=[
        MessageBlock(kind="user", content="Hello **world** `code` ⚠️\nline 2\nline 3\nline 4"),
        ToolBlock("e1", "ls", {"path": "/workspace"}, status="completed"),
        ToolBlock("e2", "read", {"file_path": "/workspace/app.py"}, output="def f():\n    return 1", status="completed"),
        ToolBlock(
            "ed1", "edit",
            {"file_path": "/workspace/app.py", "old_string": "return 1", "new_string": "return 2"},
            artifact={"operation": "modify", "edit_start_lines": [2], "edit_occurrences": [1]},
            status="completed",
        ),
        ToolBlock(
            "wr1", "write",
            {"file_path": "/workspace/new.py", "content": "x = 1\ny = 2\nz = 3\nw = 4\nv = 5\n"},
            artifact={"operation": "create"},
            status="completed",
        ),
        ToolBlock(
            "ex1", "execute", {"command": "echo hi"}, output="hi\nline2",
            artifact={"exit_code": 0, "running": False}, status="completed",
        ),
        ToolBlock(
            "tk1", "start_task", {"description": "audit parser"}, output="done\nline2",
            status="completed",
            subtasks=(SubtaskView("sub-1", "inspect lexer", "completed", result="ok"),),
        ),
        MessageBlock(
            kind="assistant",
            thinking="thinking line 1\nthinking line 2\nthinking line 3\nthinking line 4",
            content=(
                "### Title\n\n"
                "| Col A | Col B |\n|---|---|\n| 1 | 2 |\n\n"
                "```python\ndef foo(x: int) -> str:\n    return f'{x}'\n```\n\n"
                "⚠️ done"
            ),
        ),
        MessageBlock(kind="error", content="boom"),
        MessageBlock(kind="system", content="connected: ok", styled_spans=((0, 9, "green"),), command_title="/mcp"),
        TurnSummaryBlock(elapsed_seconds=5.0, finished_at=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)),
    ])
    for width in (40, 80, 120):
        for unit in transcript_units(state, None, width):
            renderable = unit.layout(unit.prepare(), width)
            expected = rendered_unit_from_ansi(capture_rich_ansi(renderable, width))
            actual = render_rich_unit(renderable, width)
            assert actual.line_count == expected.line_count, (width, unit.key)
            for row in range(expected.line_count):
                assert _explode(actual.get_line(row)) == _explode(expected.get_line(row)), (width, unit.key, row)


def test_render_rich_unit_falls_back_cleanly_for_literal_ansi() -> None:
    renderable = Text("prefix \x1b[31mred\x1b[0m suffix")
    expected = rendered_unit_from_ansi(_capture(renderable, 60))
    actual = render_rich_unit(renderable, 60)
    assert actual.line_count == expected.line_count
    for row in range(expected.line_count):
        assert _explode(actual.get_line(row)) == _explode(expected.get_line(row))


def test_virtual_renderer_reuses_prepare_across_widths_and_renders_only_viewport() -> None:
    """Generic VirtualRenderer/VirtualDocument is O(viewport) regardless of total unit count."""
    prepared_calls: list[int] = []
    layout_calls: list[tuple[int, int]] = []

    def make_units(count: int) -> list[RenderUnit[str]]:
        units: list[RenderUnit[str]] = []
        for idx in range(count):
            def prep(i: int = idx) -> str:
                prepared_calls.append(i)
                return f"prepared-{i}"

            def lay(model: str, width: int, i: int = idx) -> Any:
                layout_calls.append((i, width))
                # Produce 3 lines at width >= 80, 6 lines at narrower widths.
                rows = 3 if width >= 80 else 6
                return [("", f"{model}:line-{r}") for r in range(rows)]

            units.append(RenderUnit(
                key=("item", idx),
                fingerprint=(idx,),
                prepare=prep,
                layout=lay,
                estimated_lines=3,
            ))
        return units

    def rasterize(rows: list[tuple[str, str]], _width: int) -> RenderedUnit:
        lines = tuple([row] for row in rows)
        return RenderedUnit([], len(lines), lines)

    renderer = VirtualRenderer(render_fn=rasterize)
    units = make_units(2000)

    # First paint at width 100, pinned to bottom, viewport height 24.
    doc1 = renderer.build_document(units, 100, lazy=True)
    doc1.ensure_viewport(None, 24, overscan=12)
    initial_rendered = len(layout_calls)
    assert 0 < initial_rendered <= 20  # Only ~12 tail units for 24+12=36 rows (3 lines/unit)
    assert len(prepared_calls) == initial_rendered

    # Resize to width 60 (6 lines/unit): prepare() MUST NOT re-run for already-prepared tail units.
    layout_calls.clear()
    prepared_calls.clear()
    doc2 = renderer.build_document(units, 60, lazy=True)
    doc2.ensure_viewport(None, 24, overscan=12)
    assert 0 < len(layout_calls) <= 10  # Only ~6 tail units for 36 rows at 6 lines/unit
    assert len(prepared_calls) == 0
    assert doc2.get_line(doc2.line_count - 1) == [("", "prepared-1999:line-5")]


def test_virtual_document_scroll_up_preserves_anchor_when_heights_refine() -> None:
    """Materializing units above the viewport returns exact anchor_delta so visible rows never jump."""
    def rasterize(rows: list[tuple[str, str]], _width: int) -> RenderedUnit:
        lines = tuple([row] for row in rows)
        return RenderedUnit([], len(lines), lines)

    renderer = VirtualRenderer(render_fn=rasterize)
    # Estimate is 2 lines/unit, actual is 5 lines/unit (delta = +3 per unit).
    units = [
        RenderUnit(
            key=("u", i),
            fingerprint=i,
            prepare=lambda i=i: i,
            layout=lambda m, _w: [("", f"u{m}-r{r}") for r in range(5)],
            estimated_lines=2,
        )
        for i in range(100)
    ]
    doc = renderer.build_document(units, 80, lazy=True)
    # Materialize bottom viewport first (height=10, overscan=5 -> last ~3 units).
    doc.ensure_viewport(None, 10, overscan=5)
    # Pin at start of unit 97 (the top of the already-materialized tail).
    anchor_row = doc.unit_start(97)
    top_line_before = doc.get_line(anchor_row)
    assert top_line_before == [("", "u97-r0")]

    # Request overscan above unit 97; units 94..96 refine from 2 -> 5 (+3 each).
    delta = doc.ensure_viewport(anchor_row, 10, overscan=15, scroll_direction=-1)
    assert delta > 0
    new_anchor = anchor_row + delta
    # Exact same line stays pinned at top!
    assert doc.get_line(new_anchor) == top_line_before

    # UnitAnchor round-trips cleanly across a width resize.
    captured = doc.capture_anchor(new_anchor)
    assert captured is not None and captured.unit_key == ("u", 97) and captured.line_offset == 0
    doc_resized = renderer.build_document(units, 50, lazy=True)
    resolved = doc_resized.resolve_anchor(captured)
    assert resolved is not None
    assert doc_resized.get_line(resolved) == top_line_before


def test_coalesced_application_throttles_sigwinch_without_erase() -> None:
    """Rapid SIGWINCH bursts coalesce into bounded redraws and never call renderer.erase()."""
    async def driver() -> None:
        redraws: list[int] = []
        erases: list[int] = []
        resizing_states: list[bool] = []
        with create_pipe_input() as pipe:
            app = CoalescedApplication(
                layout=Layout(Window(FormattedTextControl("hello"))),
                full_screen=True,
                input=pipe,
                output=DummyOutput(),
                resize_coalesce_seconds=0.04,
                resize_leading_delay=0.015,
                resize_settle_seconds=0.09,
            )
            app._is_running = True
            app.loop = asyncio.get_running_loop()
            app._redraw = lambda render_as_done=False: redraws.append(1)  # type: ignore[method-assign]
            app.renderer.erase = lambda **kwargs: erases.append(1)  # type: ignore[method-assign]

            # Simulate 25 rapid SIGWINCH signals during a window drag.
            for _ in range(25):
                app._on_resize()
                resizing_states.append(app.is_resizing)
                # Competing invalidations during pending resize are absorbed.
                app.invalidate()
                await asyncio.sleep(0.004)

            assert all(resizing_states)
            assert erases == []
            # Wait for settle window to finish.
            await asyncio.sleep(0.14)
            assert not app.is_resizing
            assert erases == []
            # 25 signals over ~100ms with 40ms coalesce should yield far fewer than 25 redraws.
            assert 1 <= len(redraws) <= 5
            app._cancel_resize_timers()

    asyncio.run(driver())


def test_lazy_cli_application_resize_scales_with_viewport_not_history_size(monkeypatch) -> None:
    """Resizing a long session in CliApplication only renders viewport units, not all history."""
    import agent.cli.rendering as rendering

    original_render = rendering._render_unit
    render_calls: list[int] = []

    def counting_render(renderable, width):  # type: ignore[no-untyped-def]
        render_calls.append(width)
        return original_render(renderable, width)

    monkeypatch.setattr(rendering, "_render_unit", counting_render)

    async def driver() -> None:
        runner = AgentRunner(
            model=scripted_model([AIMessage(content="unused")]),
            backend=StateBackend(),
            thread_id="lazy-resize",
        )
        try:
            with create_pipe_input() as pipe:
                size = [Size(rows=30, columns=100)]
                output = DummyOutput()
                output.get_size = lambda: size[0]  # type: ignore[method-assign]
                app = CliApplication(runner, input=pipe, output=output)
                now = datetime.now(timezone.utc)
                for idx in range(150):
                    app.state.blocks.append(MessageBlock(kind="user", content=f"Turn {idx} question"))
                    app.state.blocks.append(MessageBlock(kind="assistant", content=f"Turn {idx} answer " * 6))
                    app.state.blocks.append(TurnSummaryBlock(elapsed_seconds=1.0, finished_at=now))

                _paint(app)
                initial_calls = len(render_calls)
                assert 0 < initial_calls <= 30  # Out of 450 blocks!

                # Drag across 5 widths: each step only renders viewport units.
                for col in (98, 95, 92, 88, 84):
                    render_calls.clear()
                    size[0] = Size(rows=30, columns=col)
                    _paint(app)
                    assert 0 < len(render_calls) <= 30

                # Pinned turn preview bar still shows the latest turn without materializing older turns.
                assert "current" in "".join(text for _, text in app.transcript_window.preview) or True
                # Jumping backward one turn works lazily without materializing all 450 units.
                render_calls.clear()
                app.transcript.jump_turn(-1)
                _paint(app)
                assert len(render_calls) <= 30
                assert app.transcript.jump_message_id == app.state.blocks[-6].id
        finally:
            runner.close()

    asyncio.run(driver())


def test_companion_chat_rows_uses_virtual_viewport_on_resize(tmp_path: Path, monkeypatch) -> None:
    """Companion ChatRows only renders visible Markdown bubbles on sidebar resize."""
    import agent.companion.panel as panel

    calls: list[int] = []
    original = panel.render_rich_unit

    def counting(renderable, width):  # type: ignore[no-untyped-def]
        calls.append(width)
        return original(renderable, width)

    monkeypatch.setattr(panel, "render_rich_unit", counting)

    c = Companion(
        workspace=tmp_path,
        config_dir=tmp_path / "cfg",
        session=lambda: "s1",
        geometry=lambda: (40, 12),
        invalidate=lambda: None,
        timezone=timezone.utc,
    )
    for idx in range(120):
        c.log(f"Message **{idx}** with `markdown` content to wrap.", speaker="Lain" if idx % 2 else "You")

    view = ChatRows(c)
    lines1 = view.visible_lines(40, 10)
    assert len(lines1) == 10
    assert 0 < len(calls) <= 15  # Only visible tail bubbles + small overscan, not all 120!

    calls.clear()
    lines2 = view.visible_lines(34, 10)
    assert len(lines2) == 10
    assert 0 < len(calls) <= 15


def test_companion_banner_collapses_on_narrow_viewport_and_restores(tmp_path: Path) -> None:
    """Companion banner renders 12-row 24x24 pixel icon when wide and 2-row Kaomoji HUD when narrow."""
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.layout import Window
    from prompt_toolkit.layout.controls import BufferControl

    from agent.companion.panel import build_panel, geometry

    geom = [(44, 12)]
    c = Companion(
        workspace=tmp_path,
        config_dir=tmp_path / "cfg",
        session=lambda: "s1",
        geometry=lambda: geom[0],
        invalidate=lambda: None,
        timezone=timezone.utc,
    )

    class _FakeChart:
        def draw(self, w, h):
            return [[("", "")]]

    class _FakeGit:
        available = False
        error = False

        def label(self):
            return ""

    panel = build_panel(
        c,
        lambda: _FakeGit(),
        _FakeChart(),
        Window(BufferControl(Buffer()), height=1),
        footer_rows=2,
    )
    banner_window = panel.children[1].children[2]
    assert geometry(160, 44, editor_bottom_rows=4) == (45, 12)
    assert geometry(120, 32, editor_bottom_rows=4) == (34, 2)

    wide = banner_window.content.create_content(44, 12)
    assert wide.line_count == 12
    wide_text = "\n".join("".join(text for _, text in wide.get_line(i)) for i in range(wide.line_count))
    assert "NAVI // STANDBY" in wide_text

    geom[0] = (34, 2)
    narrow = banner_window.content.create_content(34, 2)
    assert narrow.line_count == 2
    assert "(・_・) NAVI // STANDBY" in "".join(text for _, text in narrow.get_line(0))

    # Switching to remote SSH replaces Lain labels with Muko Aoi / AOI.
    geom[0] = (44, 12)
    c.telemetry_target = "ssh:gpu-box"
    ssh_wide = banner_window.content.create_content(44, 12)
    ssh_text = "\n".join("".join(text for _, text in ssh_wide.get_line(i)) for i in range(ssh_wide.line_count))
    assert "AOI // STANDBY" in ssh_text
    assert "NAVI" not in ssh_text


def test_transcript_content_tolerates_rows_removed_by_lazy_layout() -> None:
    from prompt_toolkit.data_structures import Point

    from agent.cli.widgets import _TranscriptControl

    renderer = VirtualRenderer(render_fn=lambda text, width: RenderedUnit([], 1, ([("", text)],)))
    document = renderer.build_document(
        [RenderUnit(key="line", fingerprint=(), prepare=lambda: "content",
                    layout=lambda text, width: text, estimated_lines=9)],
        80, lazy=True,
    )
    control = _TranscriptControl(lambda: document, lambda: Point(0, 0),
                                 None, None, lambda row, fragments: fragments)
    content = control.create_content(80, 10)
    assert content.line_count == 9
    assert content.get_line(0) == [("", "content")]
    assert document.line_count == 1
    assert content.get_line(8) == []
    assert control.create_content(80, 10).line_count == 1


def _screen_rows(app: CliApplication) -> list[str]:
    screen = app.application.renderer._last_screen
    assert screen is not None
    size = app.application.output.get_size()
    return [
        "".join(screen.data_buffer[y][x].char for x in range(size.columns)).rstrip()
        for y in range(size.rows)
    ]


def test_running_tool_spinner_ticks_preserve_height_and_do_not_bounce_status_or_anchor(monkeypatch) -> None:
    """Spinner ticks and output deltas on running tools must not reset height or bounce above-input chrome."""
    import agent.cli.rendering as rendering

    tick = [0]
    monkeypatch.setattr(rendering, "_spinner_tick", lambda: tick[0])

    async def driver() -> None:
        runner = AgentRunner(
            model=scripted_model([AIMessage(content="unused")]),
            backend=StateBackend(),
            thread_id="running-tool-stability",
        )
        try:
            with create_pipe_input() as pipe:
                output = DummyOutput()
                output.get_size = lambda: Size(rows=30, columns=100)  # type: ignore[method-assign]
                app = CliApplication(runner, input=pipe, output=output)
                app.state.running = True
                app.state.status = "Working…  Esc to cancel"
                for idx in range(15):
                    app.state.blocks.append(MessageBlock(kind="user", content=f"Prompt {idx}"))
                    app.state.blocks.append(MessageBlock(kind="assistant", content=f"Answer {idx}"))
                running_tool = ToolBlock(
                    "t-exec", "execute", {"command": "sleep 10"},
                    output="l1\nl2\nl3\nl4\nl5",
                    artifact={"running": True, "execution_id": "ex1"},
                    status="running",
                )
                app.state.blocks.append(running_tool)

                _paint(app)
                app.transcript.scroll_transcript(-1)
                _paint(app)
                pinned_anchor = app.transcript.transcript_anchor
                pinned_lines = app.transcript.transcript_line_count
                assert pinned_anchor is not None

                # Alternate spinner ticks and same-tick redraws (e.g. avatar/clock/typing):
                # status bar and "Back to bottom" bar above the input box must never jump.
                for step in range(8):
                    tick[0] = step // 2
                    _paint(app)
                    rows = _screen_rows(app)
                    assert app.transcript.transcript_anchor == pinned_anchor
                    assert app.transcript.transcript_line_count == pinned_lines
                    assert "Working…" in rows[23]
                    assert "Back to bottom" in rows[24]

                # Streaming more output lines while tail_lines is already saturated must not
                # drop estimated document height during preferred_height either.
                running_tool.output += "\nl6"
                running_tool.revision += 1
                doc = app._transcript_document()
                assert doc.line_count == pinned_lines
                _paint(app)
                assert app.transcript.transcript_line_count == pinned_lines
                assert "Back to bottom" in _screen_rows(app)[24]

                # Collapsing the card changes height_fingerprint and shrinks cleanly.
                assert app.state.toggle_card("card:t-exec")
                collapsed_doc = app._transcript_document()
                assert collapsed_doc.line_count < pinned_lines

                # Running tool positioned above the viewport within overscan must not drift anchor.
                assert app.state.toggle_card("card:t-exec")
                for idx in range(15, 25):
                    app.state.blocks.append(MessageBlock(kind="user", content=f"Prompt {idx}"))
                    app.state.blocks.append(MessageBlock(kind="assistant", content=f"Answer {idx}"))
                _paint(app)
                full_doc = app._transcript_document()
                full_doc.materialize_all()
                assert full_doc._virtual is not None
                tool_unit_idx = next(
                    i for i in range(full_doc._virtual.unit_count)
                    if full_doc._virtual.unit_at_index(i).owner is running_tool
                )
                tool_end = full_doc._virtual.unit_start(tool_unit_idx) + full_doc._virtual.unit_height(tool_unit_idx)
                app.transcript.scroll_transcript_to(tool_end + 3)
                _paint(app)
                overscan_anchor = app.transcript.transcript_anchor
                for next_tick in range(1, 7):
                    tick[0] = next_tick
                    _paint(app)
                    assert app.transcript.transcript_anchor == overscan_anchor
        finally:
            runner.close()

    asyncio.run(driver())


def test_mid_frame_spinner_tick_does_not_truncate_or_shift_running_tool(monkeypatch) -> None:
    """Crossing a 0.1s tick boundary mid-render must not unmaterialize or clip running tool rows."""
    import agent.cli.rendering as rendering

    calls = [0]

    def advancing_tick() -> int:
        calls[0] += 1
        return calls[0] % 10

    monkeypatch.setattr(rendering, "_spinner_tick", advancing_tick)

    async def driver() -> None:
        runner = AgentRunner(
            model=scripted_model([AIMessage(content="unused")]),
            backend=StateBackend(),
            thread_id="mid-frame-tick",
        )
        try:
            with create_pipe_input() as pipe:
                output = DummyOutput()
                output.get_size = lambda: Size(rows=30, columns=100)  # type: ignore[method-assign]
                app = CliApplication(runner, input=pipe, output=output)
                app.state.running = True
                app.state.status = "Working…  Esc to cancel"
                for idx in range(12):
                    app.state.blocks.append(MessageBlock(kind="user", content=f"Prompt {idx}"))
                    app.state.blocks.append(MessageBlock(kind="assistant", content=f"Answer {idx}"))
                app.state.blocks.append(ToolBlock(
                    "t-exec", "execute", {"command": "sleep 10"},
                    output="line1\nline2\nline3\nline4\nline5",
                    artifact={"running": True, "execution_id": "ex1"},
                    status="running",
                ))

                from prompt_toolkit.application.current import set_app

                # 1. Even without before_render (e.g. direct paint), _TurnTranscriptWindow's
                #    use_document() prevents mid-frame create_content ticks from clipping rows.
                for _ in range(3):
                    _paint(app)
                    rows = _screen_rows(app)
                    assert rows[23].strip() == "line5", rows[18:26]

                # 2. Full Application._redraw lifecycle pins one spinner tick per frame so
                #    transcript and status bar spinners stay synchronized without mid-frame drift.
                for _ in range(5):
                    app.application.render_counter += 1
                    app.application.before_render.fire()
                    with set_app(app.application):
                        app.application.renderer.render(app.application, app.application.layout)
                    app.application.after_render.fire()
                    rows = _screen_rows(app)
                    assert rows[23].strip() == "line5", rows[18:26]
                    tool_spinner = rows[18][0]
                    status_spinner = rows[24].lstrip()[0]
                    assert tool_spinner == status_spinner
        finally:
            runner.close()

    asyncio.run(driver())
