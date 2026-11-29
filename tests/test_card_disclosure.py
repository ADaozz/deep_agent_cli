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


def test_todo_list_middleware_and_compact_mode_removed() -> None:
    from langchain_openai import ChatOpenAI

    from agent.bootstrap.factory import create_agent
    from agent.tools.catalog import NATIVE_TOOL_NAMES, ROOT_ONLY_TOOLS

    assert "write_todos" not in ROOT_ONLY_TOOLS
    assert "write_todos" not in NATIVE_TOOL_NAMES
    state = CliState()
    assert not hasattr(state, "view_mode")
    assert not hasattr(state, "active_plan")

    # Even built-in Codex harness profiles must never leak TodoListMiddleware or write_todos.
    codex = ChatOpenAI(model="gpt-5.3-codex", api_key="sk-test")
    prepared = create_agent(model=codex, backend=StateBackend())
    assert "write_todos" not in prepared.model_tool_names
    assert "write_todos" not in prepared.graph.nodes["tools"].bound.tools_by_name
    assert "todos" not in prepared.graph.channels
    # Calling create_agent again for the same model stays idempotent.
    prepared_again = create_agent(model=codex, backend=StateBackend())
    assert "write_todos" not in prepared_again.model_tool_names
