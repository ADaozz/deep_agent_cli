"""Targeted regressions for Phase 1 overhaul fixes (security, runtime, TUI, interactions)."""

from __future__ import annotations

from prompt_toolkit.buffer import Buffer, CompletionState
from prompt_toolkit.completion import CompleteEvent, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.layout.screen import WritePosition
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.data_structures import Point
from types import SimpleNamespace

from datetime import datetime, timezone

from agent.cli.commands import Command
from agent.cli.completion import SlashCompleter
from agent.cli.interactions import InteractionController
from agent.cli.state import CliState, MessageBlock, ToolBlock, TurnSummaryBlock
from agent.cli.widgets import _EditorScrollControl, _InlineCompletionControl, interaction_render_key
from agent.models.profile import ModelProfile
from agent.sessions.transcript import classify_tool_result


def test_interaction_toggle_guards_missing_custom_and_normalizes_str_values() -> None:
    ctrl = InteractionController.human({
        "title": "Pick",
        "fields": [{
            "id": "items",
            "type": "multi_select",
            "label": "Items",
            "options": [
                {"value": 1, "label": "One"},
                {"value": "two", "label": "Two"},
            ],
        }],
    })
    ctrl.values["items"] = [1]
    ctrl.custom_values["items"] = "stale-custom"
    # Move to "Other" (last option) and toggle off missing custom entry without raising ValueError.
    ctrl.option_index = len(ctrl.current["options"]) - 1
    ctrl.toggle()
    assert "items" not in ctrl.custom_values
    assert ctrl.values["items"] == [1]

    # Toggling option with int value 1 matches stringified "1" already selected.
    ctrl.option_index = 0
    ctrl.toggle()
    assert ctrl.values["items"] == []


def test_interaction_render_key_uses_monotonic_id_and_field_id() -> None:
    a = InteractionController.human({"title": "A", "fields": [{"id": "first", "type": "text", "label": "First"}]})
    b = InteractionController.human({"title": "B", "fields": [{"id": "second", "type": "text", "label": "Second"}]})
    ka = interaction_render_key(a, 80, 20)
    kb = interaction_render_key(b, 80, 20)
    assert ka[0] != kb[0]
    assert ka[1] == "first"
    assert kb[1] == "second"


def test_editor_visual_rows_exact_width_newline_has_no_extra_blank_row() -> None:
    buf = Buffer(document=Document("abcd\ne"))
    ctrl = _EditorScrollControl(buffer=buf)
    rows = list(ctrl._visual_rows(4))
    # Row 0: "abcd\n" (0..5), Row 1: "e" (5..7 including trailing cursor cell).
    assert rows == [(0, 5), (5, 7)]


def test_inline_completion_mouse_click_clamps_to_last_rendered_limit() -> None:
    buf = Buffer(document=Document("/m"))
    buf.complete_state = CompletionState(
        buf.document,
        [Completion(f"item-{i}", start_position=0) for i in range(10)],
    )
    accepted: list[str] = []
    ctrl = _InlineCompletionControl(
        buffer=buf,
        max_visible=8,
        on_accept=lambda: accepted.append(buf.complete_state.current_completion.text),
        invalidate=lambda: None,
        terminal_rows=lambda: 30,
    )
    # Render with constrained height=3 -> max 2 visible items + footer row.
    ctrl.create_content(width=40, height=3)
    assert ctrl._last_limit == 2
    # Clicking row 2 hits the footer (scroll), NOT item index 2.
    ctrl.mouse_handler(MouseEvent(position=Point(0, 2), event_type=MouseEventType.MOUSE_DOWN, button=MouseButton.LEFT, modifiers=frozenset()))
    assert accepted == []
    # Clicking row 1 selects item index 1.
    ctrl.mouse_handler(MouseEvent(position=Point(0, 1), event_type=MouseEventType.MOUSE_DOWN, button=MouseButton.LEFT, modifiers=frozenset()))
    assert accepted == ["item-1"]


def test_slash_completer_normalizes_uppercase_command_name() -> None:
    profile = ModelProfile("p/m1", "m1", api="responses", base_url="https://example.test/v1")
    completer = SlashCompleter(
        commands=(Command("model", "Switch model", lambda _a: None),),
        model_profiles=lambda: [profile],
        permission_modes=lambda: ["ask"],
        sandbox_modes=lambda: ["restricted"],
    )
    completer.subcommand_command = "model"
    doc = Document("/MODEL ")
    items = [c.text for c in completer.get_completions(doc, CompleteEvent(text_inserted=True))]
    assert "p/m1" in items


def test_classify_tool_result_does_not_mark_file_contents_as_cancelled() -> None:
    assert classify_tool_result(
        status="success",
        name="read",
        content="if msg == 'cancelled by user': return None\n",
    ) == "success"
    assert classify_tool_result(
        status="error",
        name="write",
        content="Cancelled by user.",
    ) == "cancelled"
    assert classify_tool_result(
        status="success",
        name="write",
        content="cancelled by user.",
    ) == "cancelled"


def test_conversation_state_has_assistant_text_scoped_to_current_turn_and_tool_index_detects_tail_replace() -> None:
    state = CliState()
    state.add_user("turn 1")
    state.blocks.append(MessageBlock(kind="assistant", content="Done."))
    state.blocks.append(TurnSummaryBlock(elapsed_seconds=1.0, finished_at=datetime.now(timezone.utc)))
    state.add_user("turn 2")
    assert not state._has_assistant_text("Done.")
    state.blocks.append(MessageBlock(kind="assistant", content="Done."))
    assert state._has_assistant_text("Done.")

    t1 = ToolBlock("tc-1", "read", {"path": "a"})
    t2 = ToolBlock("tc-2", "read", {"path": "b"})
    state.blocks.append(t1)
    assert state._tool_by_id("tc-1") is t1
    # Replace tail block in-place without changing len(blocks).
    state.blocks[-1] = t2
    assert state._tool_by_id("tc-2") is t2
    assert state._tool_by_id("tc-1") is None
