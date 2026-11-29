"""Tests for single-card clickable disclosure triangles and global pink/gray styling."""
from __future__ import annotations

import asyncio

from deepagents.backends import StateBackend
from langchain_core.messages import AIMessage
from prompt_toolkit.data_structures import Point, Size
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.output import DummyOutput

from agent.cli.app import CliApplication
from agent.cli.rendering import TranscriptRenderer, render_transcript
from agent.cli.state import CliState, MessageBlock, SubtaskView, ToolBlock
from agent.cli.theme import CLASSIC_THEME, LAIN_VIOLET_THEME, TERMINAL_THEME, TOKYO_NIGHT_THEME
from agent.runtime.runner import AgentRunner
from tests.cli_support import paint as _paint, plain as _plain
from tests.conftest import scripted_model


def _lines(doc) -> list[str]:
    return ["".join(text for _, text in doc.get_line(row)).rstrip() for row in range(doc.line_count)]


def _click(app: CliApplication, row: int, col: int = 2) -> None:
    app.transcript._update_selection(row, col, MouseEventType.MOUSE_DOWN, MouseButton.LEFT)
    app.transcript._update_selection(row, col, MouseEventType.MOUSE_UP, MouseButton.LEFT)


def test_single_card_hit_targets_only_trigger_on_title_row_and_toggle_all_card_types() -> None:
    state = CliState(blocks=[
        ToolBlock("r-1", "read", {"file_path": "/workspace/a.py"}, output="a", status="completed"),
        ToolBlock("r-2", "ls", {"path": "/workspace"}, output="a.py", status="completed"),
        ToolBlock(
            "e-1", "edit",
            {"file_path": "/workspace/a.py", "old_string": "x", "new_string": "y"},
            artifact={"edit_start_lines": [1], "edit_occurrences": 1},
            status="completed",
        ),
        ToolBlock(
            "e-2", "edit",
            {"file_path": "/workspace/b.py", "old_string": "m", "new_string": "n"},
            artifact={"edit_start_lines": [2], "edit_occurrences": 1},
            status="completed",
        ),
        ToolBlock(
            "x-1", "execute", {"command": "pytest -q"},
            output="all green", artifact={"exit_code": 0, "running": False}, status="completed",
        ),
        ToolBlock(
            "f-1", "edit", {"file_path": "/workspace/bad.py"},
            output="Permission denied", status="error", is_error=True,
        ),
        ToolBlock(
            "m-1", "mcp__srv__ping", {},
            artifact={"mcp_server_name": "Srv", "mcp_tool_name": "ping"},
            output="pong", status="completed",
        ),
        ToolBlock(
            "sa-1", "start_task", {"description": "Inspect logs"},
            output="summary",
            subtasks=(SubtaskView(run_id="c-1", description="Child task", status="completed", result="ok"),),
            status="completed",
        ),
    ])
    renderer = TranscriptRenderer(show_header=False)
    doc = renderer.render_document(state, 90, lazy=False)
    rows = _lines(doc)

    # Every top-level card title row hits ("card", id); body rows and blank lines return None.
    expected_targets = [
        ("Explored 2 items", ("card", "card:r-1"), "Read /workspace/a.py"),
        ("Edited 2 files", ("card", "card:e-1"), "/workspace/a.py"),
        ("Ran pytest -q", ("card", "card:x-1"), "all green"),
        ("Failed Editing /workspace/bad.py", ("card", "card:f-1"), "Permission denied"),
        ("MCP · Srv · ping", ("card", "card:m-1"), "pong"),
        ("SubAgent · Inspect logs", ("card", "card:sa-1"), "Child task"),
    ]
    for title_needle, target, body_needle in expected_targets:
        title_row = next(i for i, line in enumerate(rows) if title_needle in line)
        body_row = next(i for i, line in enumerate(rows) if body_needle in line)
        assert doc.hit_target_at(title_row) == target
        assert doc.hit_target_at(body_row) is None
        if title_row > 0 and rows[title_row - 1] == "":
            assert doc.hit_target_at(title_row - 1) is None

    # Collapsing each card hides its body and keeps its title clickable for re-expansion.
    for _, (_, card_id), _ in expected_targets:
        assert state.toggle_card(card_id) is True
    collapsed_doc = renderer.render_document(state, 90, lazy=False)
    collapsed_rows = _lines(collapsed_doc)
    for title_needle, target, body_needle in expected_targets:
        title_row = next(i for i, line in enumerate(collapsed_rows) if title_needle in line)
        assert "• ▸ " in collapsed_rows[title_row]
        assert collapsed_doc.hit_target_at(title_row) == target
        assert all(body_needle not in line for line in collapsed_rows)


def test_mouse_click_toggles_card_while_mouse_drag_still_copies_selection() -> None:
    async def driver() -> None:
        runner = AgentRunner(
            model=scripted_model([AIMessage(content="unused")]),
            backend=StateBackend(),
            thread_id="card-disclosure-click",
        )
        copied: list[str] = []
        with create_pipe_input() as pipe:
            output = DummyOutput()
            output.get_size = lambda: Size(rows=30, columns=90)  # type: ignore[method-assign]
            app = CliApplication(runner, input=pipe, output=output)
            app.transcript._copy_selection = lambda text: copied.append(text)
            app.state.blocks.extend([
                MessageBlock(kind="user", content="run tests"),
                ToolBlock(
                    "x-1", "execute", {"command": "pytest -q"},
                    output="12 passed", artifact={"exit_code": 0, "running": False}, status="completed",
                ),
            ])
            _paint(app)
            doc = app._transcript_document()
            doc.materialize_all()
            rows = _lines(doc)
            title_row = next(i for i, line in enumerate(rows) if "Ran pytest -q" in line)
            body_row = next(i for i, line in enumerate(rows) if "12 passed" in line)

            # Clicking body row must NOT collapse the card.
            _click(app, body_row, col=4)
            assert "card:x-1" not in app.state.collapsed_cards

            # Dragging across the title row copies text and must NOT toggle collapse.
            app.transcript._update_selection(title_row, 2, MouseEventType.MOUSE_DOWN, MouseButton.LEFT)
            app.transcript._update_selection(title_row, 14, MouseEventType.MOUSE_MOVE, MouseButton.LEFT)
            app.transcript._update_selection(title_row, 14, MouseEventType.MOUSE_UP, MouseButton.LEFT)
            assert copied and "Ran" in copied[-1]
            assert "card:x-1" not in app.state.collapsed_cards

            # Plain left-click on the title row collapses the card; clicking again expands it.
            _click(app, title_row, col=3)
            assert "card:x-1" in app.state.collapsed_cards
            collapsed_doc = app._transcript_document()
            collapsed_doc.materialize_all()
            collapsed_rows = _lines(collapsed_doc)
            assert any("• ▸ Ran pytest -q" in line for line in collapsed_rows)
            assert all("12 passed" not in line for line in collapsed_rows)

            collapsed_title_row = next(i for i, line in enumerate(collapsed_rows) if "Ran pytest -q" in line)
            _click(app, collapsed_title_row, col=3)
            assert "card:x-1" not in app.state.collapsed_cards
            reopened_doc = app._transcript_document()
            reopened_doc.materialize_all()
            reopened_rows = _lines(reopened_doc)
            assert any("• ▾ Ran pytest -q" in line for line in reopened_rows)
            assert any("12 passed" in line for line in reopened_rows)

            # Clear resets collapsed state.
            app.state.toggle_card("card:x-1")
            app.state.clear()
            assert not app.state.collapsed_cards
            runner.close()

    asyncio.run(driver())


def test_global_disclosure_triangle_colors_across_themes_and_multiline_collapse() -> None:
    state = CliState(blocks=[
        ToolBlock(
            "x-multi", "execute", {"command": "python3 - <<'EOF'\nprint('hi')\nEOF"},
            output="hi", artifact={"exit_code": 0, "running": False}, status="completed",
        ),
    ])

    # Expanded: muted gray ▾ across Lain Violet (#96829b) and Classic (dim).
    assert "\x1b[38;2;150;130;155m▾ \x1b[0m" in render_transcript(state, 80, theme=LAIN_VIOLET_THEME)
    assert "\x1b[2m▾ \x1b[0m" in render_transcript(state, 80, theme=CLASSIC_THEME)

    # Collapsed: theme accent ▸ (pink #f18ab6 in Lain Violet, cyan #00d7e6 in Classic, #7dcfff in Tokyo Night, cyan in Terminal)
    # and multi-line command collapses to one clean single title row.
    state.toggle_card("card:x-multi")
    plain_collapsed = [line.rstrip() for line in _plain(render_transcript(state, 80, theme=LAIN_VIOLET_THEME)).splitlines()]
    card_lines = [line for line in plain_collapsed if line.startswith("• ▸ ")]
    assert len(card_lines) == 1
    assert "print('hi')" not in "\n".join(plain_collapsed)
    assert "output" not in "\n".join(plain_collapsed)

    assert "\x1b[38;2;241;138;182m▸ \x1b[0m" in render_transcript(state, 80, theme=LAIN_VIOLET_THEME)
    assert "\x1b[38;2;0;215;230m▸ \x1b[0m" in render_transcript(state, 80, theme=CLASSIC_THEME)
    assert "\x1b[38;2;125;207;255m▸ \x1b[0m" in render_transcript(state, 80, theme=TOKYO_NIGHT_THEME)
    assert "\x1b[36m▸ \x1b[0m" in render_transcript(state, 80, theme=TERMINAL_THEME)


def test_todo_list_middleware_and_compact_mode_removed(monkeypatch) -> None:
    from langchain_openai import ChatOpenAI

    from agent.bootstrap import factory
    from agent.bootstrap.factory import create_agent
    from agent.tools.catalog import NATIVE_TOOL_NAMES, ROOT_ONLY_TOOLS

    assert "write_todos" not in ROOT_ONLY_TOOLS
    assert "write_todos" not in NATIVE_TOOL_NAMES
    state = CliState()
    assert not hasattr(state, "view_mode")
    assert not hasattr(state, "active_plan")

    # Built-in Codex harness profiles must not leak TodoListMiddleware or write_todos,
    # while preserving non-Todo Codex prompt guidance (`## Codex-Specific Behavior`, `## Parallel Tool Use`).
    codex = ChatOpenAI(model="gpt-5.3-codex", api_key="sk-test")
    prepared = create_agent(model=codex, backend=StateBackend())
    assert "write_todos" not in prepared.model_tool_names
    assert "write_todos" not in prepared.graph.nodes["tools"].bound.tools_by_name
    assert "todos" not in prepared.graph.channels

    codex_profile = factory._lookup_harness_profile(codex)
    assert codex_profile is not None
    assert codex_profile.system_prompt_suffix is not None
    assert "Codex-Specific Behavior" in codex_profile.system_prompt_suffix
    assert "Parallel Tool Use" in codex_profile.system_prompt_suffix
    assert "write_todos" not in codex_profile.system_prompt_suffix.lower()
    assert "Plan Hygiene" not in codex_profile.system_prompt_suffix

    # Calling create_agent again for the same model stays idempotent and keeps non-Todo guidance intact.
    prepared_again = create_agent(model=codex, backend=StateBackend())
    assert "write_todos" not in prepared_again.model_tool_names
    codex_profile_again = factory._lookup_harness_profile(codex)
    assert codex_profile_again is not None
    assert codex_profile_again.system_prompt_suffix == codex_profile.system_prompt_suffix

    # Non-Codex built-in profile (e.g. Claude Sonnet 4.6) retains its upstream prompt guidance intact.
    claude_fake = scripted_model([AIMessage(content="ok")])
    monkeypatch.setattr(factory, "get_model_provider", lambda _m: "anthropic")
    monkeypatch.setattr(factory, "get_model_identifier", lambda _m: "claude-sonnet-4-6")
    prepared_claude = create_agent(model=claude_fake, backend=StateBackend())
    assert "write_todos" not in prepared_claude.model_tool_names
    from deepagents.profiles.harness.harness_profiles import _get_harness_profile

    sonnet_profile = _get_harness_profile("anthropic:claude-sonnet-4-6")
    assert sonnet_profile is not None
    assert sonnet_profile.system_prompt_suffix is not None
    assert "use_parallel_tool_calls" in sonnet_profile.system_prompt_suffix

    # If upstream private profile lookup is unavailable, even a REAL Codex profile
    # still eliminates TodoListMiddleware, write_todos, and the `todos` state channel.
    monkeypatch.undo()
    monkeypatch.setattr(factory, "_lookup_harness_profile", lambda _m: None)
    codex_fallback = ChatOpenAI(model="gpt-5.2-codex", api_key="sk-test")
    prepared_fallback = create_agent(model=codex_fallback, backend=StateBackend())
    assert "write_todos" not in prepared_fallback.model_tool_names
    assert "write_todos" not in prepared_fallback.graph.nodes["tools"].bound.tools_by_name
    assert "todos" not in prepared_fallback.graph.channels


def test_virtual_renderer_height_cache_tracks_fingerprint_on_collapse_and_reuses_on_resize() -> None:
    """P2: Stable RenderUnit.key must not reuse stale expanded height estimates after single-card collapse."""
    state = CliState(blocks=[
        ToolBlock(
            "tall-1", "execute", {"command": "pytest -q"},
            output="\n".join(f"line-{i}" for i in range(10)),
            artifact={"exit_code": 0, "running": False},
            status="completed",
        ),
    ])
    renderer = TranscriptRenderer(show_header=False)

    # Materialize expanded card at width 80 (blank + title + branch + hidden hint + 3 tail lines = 7 rows).
    doc_open = renderer.render_document(state, 80, lazy=False)
    expanded_height = doc_open._virtual.unit_height(0)
    assert expanded_height >= 5

    # Resizing to width 100 while still expanded (lazy) reuses cached expanded height before materialization.
    doc_resized = renderer.render_document(state, 100, lazy=True)
    assert doc_resized._virtual.is_unit_materialized(0) is False
    assert doc_resized._virtual.unit_height(0) == expanded_height
    doc_resized.materialize_all()

    # Collapsing the card changes fingerprint while keeping RenderUnit.key stable:
    # lazy estimate must immediately drop the stale expanded height and match the exact collapsed height (2: blank + title).
    state.toggle_card("card:tall-1")
    doc_collapsed_lazy = renderer.render_document(state, 100, lazy=True)
    assert doc_collapsed_lazy._virtual.unit_at_index(0).key == doc_open._virtual.unit_at_index(0).key
    assert doc_collapsed_lazy._virtual.is_unit_materialized(0) is False
    assert doc_collapsed_lazy._virtual.unit_height(0) == 2
    doc_collapsed_lazy.materialize_all()
    assert doc_collapsed_lazy._virtual.unit_height(0) == 2


def test_single_card_toggle_updates_only_target_unit_in_long_session_and_streaming() -> None:
    """P2: Toggling one card must NOT invalidate the full TranscriptUnitMemo or rebuild sibling units."""
    from agent.cli.rendering import TranscriptUnitMemo, transcript_units

    blocks: list = [MessageBlock(kind="user", content="long audit")]
    for i in range(120):
        blocks.append(ToolBlock(
            f"cmd-{i}", "execute", {"command": f"echo step-{i}"},
            output=f"out-{i}\nline-2-{i}", artifact={"exit_code": 0, "running": False}, status="completed",
        ))
    state = CliState(blocks=blocks)
    memo = TranscriptUnitMemo()

    initial = transcript_units(state, None, 90, memo=memo)
    target_idx = next(i for i, u in enumerate(initial) if u.click_target == ("card", "card:cmd-15"))

    # Toggle card #15: ONLY that 1 RenderUnit is rebuilt; header and all other 120 units keep `is` identity!
    state.toggle_card("card:cmd-15")
    after_collapse = transcript_units(state, None, 90, memo=memo)
    assert len(after_collapse) == len(initial)
    assert after_collapse[0] is initial[0]  # header preserved
    assert after_collapse[target_idx] is not initial[target_idx]
    # Logical RenderUnit.key remains stable across collapse for scroll-anchor resolution!
    assert after_collapse[target_idx].key == initial[target_idx].key
    assert after_collapse[target_idx].fingerprint != initial[target_idx].fingerprint
    for idx in range(1, len(initial)):
        if idx != target_idx:
            assert after_collapse[idx] is initial[idx], f"Unit {idx} was unexpectedly rebuilt"

    # During active streaming at the tail, toggling an earlier card still preserves all untouched units.
    live_tail = ToolBlock("cmd-live", "execute", {"command": "tail -f app.log"}, output="chunk-1", status="running")
    state.blocks.append(live_tail)
    with_live = transcript_units(state, None, 90, memo=memo)
    live_tail.output += "\nchunk-2"
    live_tail.revision += 1
    state.toggle_card("card:cmd-15")
    after_stream_toggle = transcript_units(state, None, 90, memo=memo)
    assert after_stream_toggle[0] is with_live[0]
    assert after_stream_toggle[target_idx] is not with_live[target_idx]
    # Note: the 1 unit immediately before `live_tail` is eligible for group absorption on live updates;
    # every earlier untouched unit (both before and after `target_idx`) must preserve exact identity.
    for idx in range(1, len(with_live) - 2):
        if idx != target_idx:
            assert after_stream_toggle[idx] is with_live[idx], f"Unit {idx} rebuilt during streaming toggle"


def test_card_disclosure_preserves_scroll_anchor_across_toggle_and_resize() -> None:
    """P2: Scroll anchor stays pinned on the same logical card across collapse/expand and terminal resize."""
    async def driver() -> None:
        runner = AgentRunner(
            model=scripted_model([AIMessage(content="unused")]),
            backend=StateBackend(),
            thread_id="card-anchor-resize",
        )
        size = [Size(rows=22, columns=90)]
        with create_pipe_input() as pipe:
            output = DummyOutput()
            output.get_size = lambda: size[0]  # type: ignore[method-assign]
            app = CliApplication(runner, input=pipe, output=output)
            app.state.blocks.append(MessageBlock(kind="user", content="check cards"))
            for i in range(25):
                app.state.blocks.append(ToolBlock(
                    f"ex-{i}", "execute", {"command": f"pytest tests/test_mod_{i}.py --verbose"},
                    output="\n".join(f"card {i} line {n}" for n in range(4)),
                    artifact={"exit_code": 0, "running": False},
                    status="completed",
                ))
            _paint(app)
            doc = app._transcript_document()
            doc.materialize_all()
            rows = _lines(doc)
            card8_row = next(i for i, line in enumerate(rows) if "test_mod_8.py" in line)

            # Scroll up so card #8 is pinned at the top of the viewport.
            app.transcript.scroll_transcript_to(card8_row)
            _paint(app)
            pinned_anchor = app.transcript._unit_anchor
            assert pinned_anchor is not None

            # Collapse card #8 while pinned at the top: anchor key still resolves to card #8!
            _click(app, card8_row, col=3)
            assert "card:ex-8" in app.state.collapsed_cards
            _paint(app)
            doc_collapsed = app._transcript_document()
            resolved = doc_collapsed.resolve_anchor(pinned_anchor)
            assert resolved is not None
            assert "test_mod_8.py" in "".join(t for _, t in doc_collapsed.get_line(resolved))
            assert app.transcript.transcript_anchor is not None

            # Resize narrower and wider while collapsed: card stays collapsed and anchor stays on card #8.
            size[0] = Size(rows=22, columns=60)
            _paint(app)
            doc_narrow = app._transcript_document()
            narrow_top = app.transcript.transcript_top()
            visible_narrow = "\n".join(
                "".join(t for _, t in doc_narrow.get_line(r))
                for r in range(narrow_top, min(doc_narrow.line_count, narrow_top + 10))
            )
            assert "test_mod_8.py" in visible_narrow
            assert "card 8 line 1" not in visible_narrow

            size[0] = Size(rows=22, columns=100)
            _paint(app)
            doc_wide = app._transcript_document()
            doc_wide.materialize_all()
            wide_rows = _lines(doc_wide)
            card8_wide_row = next(i for i, line in enumerate(wide_rows) if "test_mod_8.py" in line)
            _click(app, card8_wide_row, col=3)
            assert "card:ex-8" not in app.state.collapsed_cards
            _paint(app)
            reopened = _lines(app._transcript_document())
            assert any("card 8 line 3" in line for line in reopened)
            runner.close()

    asyncio.run(driver())
