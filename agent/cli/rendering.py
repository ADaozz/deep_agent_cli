from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import dataclass, field
import re
import time
from typing import Any, TypeGuard
from zoneinfo import ZoneInfo

from prompt_toolkit.formatted_text import FormattedText, StyleAndTextTuples
from prompt_toolkit.utils import get_cwidth
from rich.console import Console, ConsoleOptions, Group, RenderResult
from rich.markdown import Markdown
from rich.padding import Padding
from rich.rule import Rule
from rich.segment import Segment
from rich.style import Style
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from agent.cli.display import DEFAULT_UI_DISPLAY_LIMITS, DEFAULT_UI_TIMEZONE, UiDisplayLimits
from agent.cli.formatting import _truncate_cells
from agent.cli.highlighting import CodeRenderer, HighlightMarkdown, code_renderer, parse_numbered_change
from agent.cli.previews import (
    CommandExecutionPreview,
    EXPAND_HINT,
    NUMBER_GUTTER,
    TASK_EXPAND_HINT,
    ToolPreview,
    aggregate_file_mutations,
    build_tool_preview,
    file_tool_preview,
    hidden_output_notice,
    normalize_file_mutation,
    split_action_heading,
    tool_group,
)
from agent.cli.skills import skill_message_display
from agent.cli.state import CliState, MessageBlock, SubtaskView, ToolBlock, TurnSummaryBlock
from agent.cli.theme import ActionCategory, DEFAULT_THEME, TuiTheme, to_rich_color, to_rich_style
from agent.cli.viewport import (
    RenderUnit,
    RenderedUnit,
    UnitAnchor,
    VirtualDocument,
    VirtualRenderer,
    capture_rich_ansi,
    console_for_width,
    render_rich_unit,
    rendered_unit_from_ansi,
)
from agent.subagents.notifications import is_background_launch
from agent.version import package_version

TranscriptUnit = RenderUnit
_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def _preview_line_styles(theme: TuiTheme = DEFAULT_THEME) -> dict[str, str]:
    t = theme.tokens
    return {
        "plain": "", "dim": to_rich_style(t.muted_text), "hunk": to_rich_style(t.hunk_header),
        "add": to_rich_style("", fg=t.diff_line_fg, bg=t.diff_add_bg),
        "delete": to_rich_style("", fg=t.diff_line_fg, bg=t.diff_delete_bg),
        "error": to_rich_style(t.error_text), "url": to_rich_style(t.url_text),
    }


def _code_renderer_for(theme: TuiTheme = DEFAULT_THEME) -> CodeRenderer:
    ps = theme.pygments_style()
    return code_renderer if ps is code_renderer.theme else CodeRenderer(theme=ps)


def _styled_action_heading(
    heading: str, *, action_label: str = "", category: ActionCategory = "agent",
    theme: TuiTheme = DEFAULT_THEME, operand_style: str | None = None,
) -> Text:
    verb, rest = split_action_heading(heading, action_label)
    op_style = to_rich_style(theme.tokens.title_operand) if operand_style is None else operand_style
    parts: list[tuple[str, str]] = []
    if verb:
        parts.append((verb, theme.action_style(category)))
    if rest:
        parts.append((rest, op_style))
    return Text.assemble(*parts)


def _tree_branch(
    label: str | Text, *, glyph: str = "└", indent: str = "  ",
    label_style: str | None = None, theme: TuiTheme = DEFAULT_THEME,
) -> Text:
    branch_style = to_rich_style(theme.tokens.tree_branch)
    leader = f"{indent}{glyph} "
    if isinstance(label, Text):
        return Text.assemble((leader, branch_style), label)
    return Text(f"{leader}{label}", style=branch_style) if label_style is None else Text.assemble((leader, branch_style), (label, label_style))


def _tree_frame(*, last: bool, pad: str = "") -> tuple[str, str, int]:
    branch = f"  {pad}{'└' if last else '├'} "
    return branch, ("" if last else f"  {pad}│"), len(branch) + 2


def _frame_text(text: Text, *, spine: str, column: int, theme: TuiTheme = DEFAULT_THEME) -> Text:
    gap = " " * max(0, column - len(spine))
    return Text.assemble(Text(spine, style=to_rich_style(theme.tokens.tree_branch)) if spine else Text(""), Text(gap), text)


def _framed(
    text: Text, *, spine: str, column: int, console: Console, width: int, theme: TuiTheme = DEFAULT_THEME,
) -> list[Text]:
    return _wrap_card_line(_frame_text(text, spine=spine, column=column, theme=theme), console, width, indent=column, spine=spine, theme=theme)


def render_transcript(
    state: CliState, width: int, timezone: ZoneInfo | None = None,
    *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS, theme: TuiTheme = DEFAULT_THEME,
) -> str:
    return "\n".join(
        _capture(u.layout(u.prepare(), width), width)
        for u in transcript_units(state, timezone, width, limits=limits, theme=theme)
    )


@dataclass(frozen=True)
class TranscriptTurn:
    message_id: str
    preview: str
    start: int
    end: int


@dataclass(frozen=True)
class _TurnSlot:
    unit_index: int
    message_id: str
    preview: str
    after_user: bool


def _user_preview_text(block: MessageBlock) -> str:
    displayed, _ = skill_message_display(block.content)
    return " ".join(displayed.split()) or ", ".join(ref.filename for ref in block.attachments)


class TranscriptDocument:
    """Transcript lines and turn index; supports both static and virtualized backing."""

    def __init__(
        self, units: tuple[RenderedUnit, ...] = (), starts: tuple[int, ...] = (),
        line_count: int = 0, turns: tuple[TranscriptTurn, ...] = (),
        *, _virtual: VirtualDocument | None = None, _turn_slots: tuple[_TurnSlot, ...] = (),
    ) -> None:
        self._static_units, self._static_starts, self._static_line_count, self._static_turns = units, starts, line_count, turns
        self._virtual, self._turn_slots = _virtual, _turn_slots
        self._turns_cache: tuple[int, tuple[TranscriptTurn, ...]] | None = None

    @classmethod
    def from_virtual(cls, virtual: VirtualDocument, turn_slots: tuple[_TurnSlot, ...]) -> TranscriptDocument:
        return cls(_virtual=virtual, _turn_slots=turn_slots)

    @property
    def width(self) -> int:
        return self._virtual.width if self._virtual is not None else 0

    @property
    def line_count(self) -> int:
        return self._virtual.line_count if self._virtual is not None else self._static_line_count

    @property
    def units(self) -> tuple[RenderedUnit, ...]:
        return self._virtual.materialized_units() if self._virtual is not None else self._static_units

    @property
    def starts(self) -> tuple[int, ...]:
        if self._virtual is None:
            return self._static_starts
        self._virtual.materialize_all()
        return self._virtual.starts_tuple()

    @property
    def turns(self) -> tuple[TranscriptTurn, ...]:
        if self._virtual is None:
            return self._static_turns
        self._virtual.materialize_all()
        if self._turns_cache is not None and self._turns_cache[0] == self._virtual.version:
            return self._turns_cache[1]
        result = tuple(
            TranscriptTurn(
                s.message_id, s.preview,
                (us := self._virtual.unit_start(s.unit_index)) + int(not s.after_user),
                us + self._virtual.unit_height(s.unit_index) - 1,
            )
            for s in self._turn_slots
        )
        self._turns_cache = (self._virtual.version, result)
        return result

    @property
    def turn_count(self) -> int:
        return len(self._turn_slots) if self._virtual is not None else len(self._static_turns)

    def turn_at(self, row: int) -> int:
        return bisect_right(self.turns, row, key=lambda t: t.start) - 1

    def turn_index_at(self, row: int) -> int:
        if self._virtual is None:
            return self.turn_at(row)
        if not self._turn_slots or self._virtual.unit_count == 0:
            return -1
        top_unit = self._virtual.unit_index_at(row)
        idx = bisect_right(self._turn_slots, top_unit, key=lambda s: s.unit_index) - 1
        if idx < 0:
            return -1
        slot = self._turn_slots[idx]
        if slot.unit_index == top_unit and row < self._virtual.unit_start(slot.unit_index) + int(not slot.after_user):
            return idx - 1
        return idx

    def pinned_turn_at(self, top: int) -> tuple[str, int] | None:
        if self._virtual is None:
            idx = self.turn_at(top)
            return (self._static_turns[idx].preview, len(self._static_turns) - 1 - idx) if idx >= 0 and top >= self._static_turns[idx].end else None
        if not self._turn_slots or self._virtual.unit_count == 0 or (idx := self.turn_index_at(top)) < 0:
            return None
        slot = self._turn_slots[idx]
        if slot.unit_index < self._virtual.unit_index_at(top):
            return slot.preview, len(self._turn_slots) - 1 - idx
        self._virtual.materialize_unit(slot.unit_index)
        bubble_end = self._virtual.unit_start(slot.unit_index) + self._virtual.unit_height(slot.unit_index) - 1
        return (slot.preview, len(self._turn_slots) - 1 - idx) if top >= bubble_end else None

    def turn_info(self, index: int) -> tuple[str, int, int]:
        if self._virtual is None:
            t = self._static_turns[index]
            return t.message_id, t.start, t.end
        slot = self._turn_slots[index]
        self._virtual.materialize_unit(slot.unit_index)
        us = self._virtual.unit_start(slot.unit_index)
        return slot.message_id, us + int(not slot.after_user), us + self._virtual.unit_height(slot.unit_index) - 1

    def turn_index_by_id(self, message_id: str) -> int | None:
        seq = self._turn_slots if self._virtual is not None else self._static_turns
        return next((i for i, item in enumerate(seq) if item.message_id == message_id), None)

    def ensure_viewport(self, anchor: int | None, height: int, *, overscan: int = 20, scroll_direction: int = 0) -> int:
        return self._virtual.ensure_viewport(anchor, height, overscan=overscan, scroll_direction=scroll_direction) if self._virtual else 0

    def capture_anchor(self, row: int) -> UnitAnchor | None:
        return self._virtual.capture_anchor(row) if self._virtual else None

    def resolve_anchor(self, unit_anchor: UnitAnchor) -> int | None:
        return self._virtual.resolve_anchor(unit_anchor) if self._virtual else None

    def materialize_all(self) -> None:
        if self._virtual is not None:
            self._virtual.materialize_all()

    def hit_target_at(self, row: int) -> tuple[str, str] | None:
        return self._virtual.hit_target_at(row) if self._virtual else None

    def get_line(self, index: int) -> StyleAndTextTuples:
        if self._virtual is not None:
            return self._virtual.get_line(index)
        if index < 0 or index >= self._static_line_count:
            raise IndexError(index)
        ui = bisect_right(self._static_starts, index) - 1
        return self._static_units[ui].get_line(index - self._static_starts[ui])


@dataclass
class TranscriptUnitMemo:
    settings: tuple[Any, ...] = ()
    header: TranscriptUnit[Any] | None = None
    blocks: list[Any] = field(default_factory=list)
    revisions: list[int] = field(default_factory=list)
    units: list[TranscriptUnit[Any]] = field(default_factory=list)
    ends: list[int] = field(default_factory=list)
    view_revision: int = -1
    collapsed_cards: set[str] = field(default_factory=set)
    card_unit_indices: dict[str, set[int]] = field(default_factory=dict)
    running_unit_indices: list[int] = field(default_factory=list)
    last_spinner_tick: int | None = None
    last_patched_indices: tuple[int, ...] | None = None

    def first_changed(self, blocks: list[Any]) -> int:
        limit = min(len(blocks), len(self.blocks))
        for idx in range(limit):
            if blocks[idx] is not self.blocks[idx] or getattr(blocks[idx], "revision", 0) != self.revisions[idx]:
                return idx
        return limit


def _subtask_has_running(sub: SubtaskView) -> bool:
    return sub.status == "running" or any(_subtask_has_running(c) for c in sub.children)


def block_has_running(block: ToolBlock) -> bool:
    return block.status == "running" or any(_subtask_has_running(s) for s in block.subtasks)


def _unit_has_running(unit: RenderUnit[Any]) -> bool:
    owner = unit.owner
    if isinstance(owner, ToolBlock):
        return block_has_running(owner)
    return isinstance(owner, tuple) and any(isinstance(i, ToolBlock) and block_has_running(i) for i in owner)


def _refresh_unit_indices(
    memo: TranscriptUnitMemo, blocks: list[Any], indices: Sequence[int], state: CliState,
    timezone: ZoneInfo, limits: UiDisplayLimits, *, theme: TuiTheme, patched_out: list[int] | None = None,
    spinner_tick: int | None = None,
) -> int | None:
    for unit_idx in indices:
        start_idx = memo.ends[unit_idx - 1] if unit_idx else 0
        prev = blocks[start_idx - 1] if start_idx else None
        after_user = isinstance(prev, MessageBlock) and prev.kind == "user"
        new_unit, next_idx = _next_unit(
            blocks, start_idx, blocks[start_idx], after_user, state, timezone, limits,
            theme=theme, spinner_tick=spinner_tick,
        )
        if next_idx != memo.ends[unit_idx]:
            return unit_idx
        memo.units[unit_idx] = new_unit
        if patched_out is not None:
            patched_out.append(unit_idx)
    return None


def _header_unit(theme: TuiTheme = DEFAULT_THEME) -> TranscriptUnit[Any]:
    return RenderUnit(
        key="header", fingerprint=(theme.key,), prepare=lambda: Group(*_header(theme=theme)),
        layout=lambda model, _w: model, estimated_lines=2,
    )


def transcript_units(
    state: CliState, timezone: ZoneInfo | None = None, width: int = 80,
    *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    memo: TranscriptUnitMemo | None = None, theme: TuiTheme = DEFAULT_THEME,
    spinner_tick: int | None = None,
) -> list[TranscriptUnit[Any]]:
    del width
    timezone = timezone or ZoneInfo(DEFAULT_UI_TIMEZONE)
    resolved_tick = _spinner_tick() if spinner_tick is None else spinner_tick
    blocks = [
        b for b in state.blocks
        if not (isinstance(b, MessageBlock) and b.kind == "assistant" and not b.content.strip() and not b.thinking.strip())
    ]
    if memo is None:
        return [_header_unit(theme), *_units_from(blocks, 0, state, timezone, limits, theme=theme, spinner_tick=resolved_tick)[0]]
    settings = (
        timezone.key, limits, state.thinking_collapsed, state.messages_expanded,
        state.tools_expanded, state.tasks_expanded, state.diffs_expanded, theme.key,
    )
    kept = 0
    memo.last_patched_indices = None
    if memo.settings == settings:
        changed = memo.first_changed(blocks)
        cards_changed = memo.view_revision != state.view_revision or memo.collapsed_cards != state.collapsed_cards
        toggled = state.collapsed_cards ^ memo.collapsed_cards if cards_changed else set()
        if changed == len(blocks) == len(memo.blocks) and memo.header is not None:
            patched: list[int] = []
            fallback: int | None = None
            if toggled:
                idxs = sorted(i for cid in toggled for i in memo.card_unit_indices.get(cid, ()) if i < len(memo.units))
                fallback = _refresh_unit_indices(
                    memo, blocks, idxs, state, timezone, limits, theme=theme,
                    patched_out=patched, spinner_tick=resolved_tick,
                )
            if fallback is None and memo.running_unit_indices and resolved_tick != memo.last_spinner_tick:
                fallback = _refresh_unit_indices(
                    memo, blocks, memo.running_unit_indices, state, timezone, limits, theme=theme,
                    patched_out=patched, spinner_tick=resolved_tick,
                )
                if fallback is None:
                    memo.last_spinner_tick = resolved_tick
            if fallback is None:
                if cards_changed:
                    memo.collapsed_cards, memo.view_revision = set(state.collapsed_cards), state.view_revision
                memo.last_patched_indices = tuple(dict.fromkeys(patched))
                return [memo.header, *memo.units]
            kept = fallback
        else:
            kept = bisect_left(memo.ends, changed) if changed < len(blocks) else bisect_right(memo.ends, changed)
            if toggled and kept > 0:
                idxs = sorted(i for cid in toggled for i in memo.card_unit_indices.get(cid, ()) if i < kept)
                if (fb := _refresh_unit_indices(memo, blocks, idxs, state, timezone, limits, theme=theme, spinner_tick=resolved_tick)) is not None:
                    kept = min(kept, fb)
            if memo.running_unit_indices and kept > 0 and resolved_tick != memo.last_spinner_tick:
                idxs = [i for i in memo.running_unit_indices if i < kept]
                if (fb := _refresh_unit_indices(memo, blocks, idxs, state, timezone, limits, theme=theme, spinner_tick=resolved_tick)) is not None:
                    kept = min(kept, fb)
    else:
        memo.settings, memo.header = settings, None
    if memo.header is None:
        memo.header = _header_unit(theme)
    units, ends = _units_from(blocks, memo.ends[kept - 1] if kept else 0, state, timezone, limits, theme=theme, spinner_tick=resolved_tick)
    if kept == 0:
        memo.card_unit_indices.clear()
        memo.running_unit_indices.clear()
    else:
        for idx in range(kept, len(memo.units)):
            t = memo.units[idx].click_target
            if t is not None and t[0] == "card" and (slots := memo.card_unit_indices.get(t[1])) is not None:
                slots.discard(idx)
                if not slots:
                    del memo.card_unit_indices[t[1]]
        memo.running_unit_indices = [i for i in memo.running_unit_indices if i < kept]
    del memo.units[kept:], memo.ends[kept:]
    for off, u in enumerate(units):
        slot = kept + off
        if u.click_target is not None and u.click_target[0] == "card":
            memo.card_unit_indices.setdefault(u.click_target[1], set()).add(slot)
        if _unit_has_running(u):
            memo.running_unit_indices.append(slot)
    memo.units.extend(units)
    memo.ends.extend(ends)
    memo.blocks = blocks
    memo.revisions = [getattr(b, "revision", 0) for b in blocks]
    memo.collapsed_cards = set(state.collapsed_cards)
    memo.view_revision = state.view_revision
    memo.last_spinner_tick = resolved_tick if memo.running_unit_indices else None
    return [memo.header, *memo.units]


def _units_from(
    blocks: list[Any], index: int, state: CliState, timezone: ZoneInfo, limits: UiDisplayLimits,
    *, theme: TuiTheme = DEFAULT_THEME, spinner_tick: int | None = None,
) -> tuple[list[TranscriptUnit[Any]], list[int]]:
    units: list[TranscriptUnit[Any]] = []
    ends: list[int] = []
    while index < len(blocks):
        prev = blocks[index - 1] if index else None
        after_user = isinstance(prev, MessageBlock) and prev.kind == "user"
        unit, index = _next_unit(
            blocks, index, blocks[index], after_user, state, timezone, limits,
            theme=theme, spinner_tick=spinner_tick,
        )
        units.append(unit)
        ends.append(index)
    return units, ends


def _disclosure_span(disclosure: str, *, theme: TuiTheme = DEFAULT_THEME) -> tuple[str, str]:
    if not disclosure:
        return "", ""
    return disclosure, to_rich_style(theme.palette.accent if "▸" in disclosure else theme.tokens.muted_text)


def _single_line_title(title: Text, width: int) -> Text:
    lines = title.split("\n")
    single = lines[0].copy()
    if len(lines) > 1:
        single.append(" …")
    single.truncate(max(1, width - 2), overflow="ellipsis")
    return single


def _card_disclosure(state: CliState, block: ToolBlock) -> tuple[str, bool, tuple[str, str]]:
    card_id = f"card:{block.tool_call_id or id(block)}"
    collapsed = card_id in state.collapsed_cards
    return ("▸ " if collapsed else "▾ "), collapsed, ("card", card_id)


def _collect_group(blocks: list[Any], index: int, pred: Callable[[Any], bool]) -> list[ToolBlock]:
    group = [blocks[index]]
    while index + len(group) < len(blocks) and pred(blocks[index + len(group)]):
        group.append(blocks[index + len(group)])
    return group


def _is_mergeable_mutation(block: Any, op: str) -> bool:
    if not (isinstance(block, ToolBlock) and block.status == "completed" and not block.is_error):
        return False
    if op == "modify":
        return block.name == "edit"
    return block.name == "write" and isinstance(block.artifact, dict) and block.artifact.get("operation") == op


def _next_unit(
    blocks: list[Any], index: int, block: Any, after_user: bool, state: CliState,
    timezone: ZoneInfo, limits: UiDisplayLimits, *, theme: TuiTheme = DEFAULT_THEME,
    spinner_tick: int | None = None,
) -> tuple[TranscriptUnit[Any], int]:
    if isinstance(block, MessageBlock):
        return _message_unit(block, state.thinking_collapsed, limits, state.messages_expanded, after_user=after_user, theme=theme), index + 1
    if isinstance(block, TurnSummaryBlock):
        return RenderUnit(
            key=("turn_summary", id(block)), fingerprint=(timezone.key, theme.key),
            prepare=lambda b=block: _turn_summary(b, timezone, theme=theme),
            layout=lambda model, _w: model, owner=block, estimated_lines=1,
        ), index + 1
    files_full = state.diffs_expanded or state.tools_expanded
    if not state.tools_expanded and _is_explore(block):
        group = _collect_group(blocks, index, _is_explore)
        disc, collapsed, target = _card_disclosure(state, group[0])
        return _explore_unit(
            group, limits=limits, after_user=after_user, theme=theme, disclosure=disc,
            body_hidden=collapsed, click_target=target, spinner_tick=spinner_tick,
        ), index + len(group)
    for op in ("create", "modify", "overwrite"):
        if _is_mergeable_mutation(block, op):
            group = _collect_group(blocks, index, lambda b, o=op: _is_mergeable_mutation(b, o))
            if len(group) > 1:
                disc, collapsed, target = _card_disclosure(state, group[0])
                return _file_mutation_group_unit(
                    group, state.tools_expanded, limits=limits, after_user=after_user, files_full=files_full,
                    theme=theme, disclosure=disc, body_hidden=collapsed, click_target=target,
                ), index + len(group)
            break
    disc, collapsed, target = _card_disclosure(state, block)
    return _tool_unit(
        block, state.tools_expanded, limits=limits, after_user=after_user, tasks_expanded=state.tasks_expanded,
        files_full=files_full, theme=theme, disclosure=disc, body_hidden=collapsed, click_target=target,
        spinner_tick=spinner_tick,
    ), index + 1


def _estimate_message_lines(block: MessageBlock, *, thinking_collapsed: bool, messages_expanded: bool) -> int:
    if block.kind == "user":
        return (max(5, block.content.count("\n") + 5) if messages_expanded else 5) + len(block.attachments)
    lines = max(2, block.content.count("\n") + 2)
    if block.thinking:
        lines += 4 if thinking_collapsed else max(3, block.thinking.count("\n") + 2)
    return lines


def _message_unit(
    block: MessageBlock, thinking_collapsed: bool, limits: UiDisplayLimits, messages_expanded: bool = False,
    *, after_user: bool = False, theme: TuiTheme = DEFAULT_THEME,
) -> TranscriptUnit[Any]:
    meta = (block.id, _user_preview_text(block), after_user) if block.kind == "user" and not block.pending else None
    msg_expanded = messages_expanded if block.kind == "user" else False
    return RenderUnit(
        key=("message", id(block)),
        fingerprint=(block.revision, thinking_collapsed, limits, msg_expanded, after_user, theme.key),
        height_fingerprint=(thinking_collapsed, limits, msg_expanded, after_user),
        prepare=lambda: Group(*_message(block, thinking_collapsed, limits=limits, messages_expanded=messages_expanded, after_user=after_user, theme=theme)),
        layout=lambda model, _w: model, owner=block,
        estimated_lines=_estimate_message_lines(block, thinking_collapsed=thinking_collapsed, messages_expanded=messages_expanded),
        meta=meta,
    )


def _prepare_tool_model(
    block: ToolBlock, *, limits: UiDisplayLimits, full: bool, theme: TuiTheme = DEFAULT_THEME,
) -> tuple[ToolPreview, Any, dict[str, Any] | None]:
    preview = build_tool_preview(block, limits=limits, full=full)
    primary = _mutation_highlighter(preview, theme=theme) if preview.group == "mutation" else None
    mut = preview.file_mutation
    sec_hl = {s.path: _code_renderer_for(theme).diff_for_path(s.path) for s in mut.sections} if mut and len(mut.sections) > 1 else None
    return preview, primary, sec_hl


def _tool_unit(
    block: ToolBlock, expanded: bool, width: int = 80, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    after_user: bool = False, tasks_expanded: bool = False, files_full: bool = False,
    theme: TuiTheme = DEFAULT_THEME, disclosure: str = "", body_hidden: bool = False,
    click_target: tuple[str, str] | None = None, spinner_tick: int | None = None,
) -> TranscriptUnit[Any]:
    del width
    full = expanded or files_full
    tick = _live_tick(block, spinner_tick)
    if body_hidden:
        estimated = 1 if after_user else 2
    elif expanded:
        estimated = max(4, min(40, block.output.count("\n") + 3))
    elif not block.output and not block.subtasks and block.name not in {"write", "edit"}:
        estimated = 1 if after_user else 2
    else:
        estimated = 4
    return RenderUnit(
        key=("tool", id(block), expanded, tasks_expanded, files_full),
        fingerprint=(block.revision, expanded, tasks_expanded, files_full, tick, limits, after_user, theme.key, disclosure, body_hidden),
        prepare_fingerprint=(block.revision, expanded, tasks_expanded, files_full, limits, theme.key),
        height_fingerprint=(expanded, tasks_expanded, files_full, limits, after_user, body_hidden),
        prepare=lambda: _prepare_tool_model(block, limits=limits, full=full, theme=theme),
        layout=lambda p, w: render_tool_preview(
            block, p[0], expanded=expanded, width=w, limits=limits, after_user=after_user, tasks_expanded=tasks_expanded,
            mutation_highlighter=p[1], section_highlighters=p[2], theme=theme, disclosure=disclosure,
            body_hidden=body_hidden, spinner_tick=tick,
        ),
        owner=block,
        estimated_lines=estimated,
        click_target=click_target, click_first_row_only=click_target is not None and not body_hidden,
    )


def _explore_unit(
    blocks: list[ToolBlock], width: int = 80, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    after_user: bool = False, theme: TuiTheme = DEFAULT_THEME, disclosure: str = "",
    body_hidden: bool = False, click_target: tuple[str, str] | None = None,
    spinner_tick: int | None = None,
) -> TranscriptUnit[Any]:
    del width
    members = tuple(blocks)
    tick = next((t for b in members if (t := _live_tick(b, spinner_tick)) is not None), None)
    revs = tuple(b.revision for b in members)
    pad = 0 if after_user else 1
    if body_hidden:
        estimated = 1 + pad
    else:
        shown = min(len(members), limits.explore_preview_items)
        more = 1 if len(members) > limits.explore_preview_items else 0
        estimated = pad + 2 + more + shown
    return RenderUnit(
        key=("explore", id(members[0])),
        fingerprint=(revs, tick, limits, after_user, theme.key, disclosure, body_hidden),
        prepare_fingerprint=(revs, limits, theme.key),
        height_fingerprint=(limits, after_user, body_hidden),
        prepare=lambda: [build_tool_preview(b, limits=limits) for b in members],
        layout=lambda previews, w: _explore_group(
            members, w, limits=limits, after_user=after_user, previews=previews, theme=theme,
            disclosure=disclosure, body_hidden=body_hidden, spinner_tick=tick,
        ),
        owner=members,
        estimated_lines=estimated,
        click_target=click_target, click_first_row_only=click_target is not None and not body_hidden,
    )


def _prepare_file_mutation_group(
    blocks: Sequence[ToolBlock], expanded: bool, *, limits: UiDisplayLimits, files_full: bool,
    theme: TuiTheme = DEFAULT_THEME,
) -> tuple[ToolPreview, Any, dict[str, Any] | None]:
    full = expanded or files_full
    mutations = [m for b in blocks if (m := normalize_file_mutation(b, limits=limits, full=full)) is not None]
    mut = aggregate_file_mutations(mutations, expanded=full, limits=limits)
    preview = file_tool_preview(mut)
    sec_hl = {s.path: _code_renderer_for(theme).diff_for_path(s.path) for s in mut.sections} if len(mut.sections) > 1 else None
    return preview, _mutation_highlighter(preview, theme=theme), sec_hl


def _file_mutation_group_unit(
    blocks: list[ToolBlock], expanded: bool, width: int = 80, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    after_user: bool = False, files_full: bool = False, theme: TuiTheme = DEFAULT_THEME,
    disclosure: str = "", body_hidden: bool = False, click_target: tuple[str, str] | None = None,
) -> TranscriptUnit[Any]:
    del width
    members = tuple(blocks)
    revs, ids = tuple(b.revision for b in members), tuple(id(b) for b in members)
    return RenderUnit(
        key=("file_mutation_group", id(members[0]), expanded, files_full),
        fingerprint=(revs, ids, expanded, files_full, limits, after_user, theme.key, disclosure, body_hidden),
        prepare_fingerprint=(revs, ids, expanded, files_full, limits, theme.key),
        height_fingerprint=(expanded, files_full, limits, after_user, body_hidden),
        prepare=lambda: _prepare_file_mutation_group(members, expanded, limits=limits, files_full=files_full, theme=theme),
        layout=lambda p, w: render_tool_preview(
            members[-1], p[0], expanded=False, width=w, limits=limits, after_user=after_user,
            mutation_highlighter=p[1], section_highlighters=p[2], theme=theme, disclosure=disclosure, body_hidden=body_hidden,
        ),
        owner=members,
        estimated_lines=(1 if after_user else 2) if body_hidden else min(len(members) * (limits.head_lines + 2) + 3, 24),
        click_target=click_target, click_first_row_only=click_target is not None and not body_hidden,
    )


def _live_tick(block: ToolBlock, tick: int | None = None) -> int | None:
    if not block_has_running(block):
        return None
    return _spinner_tick() if tick is None else tick


class TranscriptRenderer:
    """Per-unit two-stage virtual renderer: frozen history is reused across width changes."""

    def __init__(
        self, timezone: ZoneInfo | None = None, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
        show_header: bool = True, theme: TuiTheme = DEFAULT_THEME,
    ) -> None:
        self._show_header = show_header
        self._virtual = VirtualRenderer(render_fn=lambda r, w: _render_unit(r, w), post_render=self._attach_user_preview)
        self._units: dict[tuple[bool, bool, bool], TranscriptUnitMemo] = {}
        self._documents: dict[tuple[bool, bool, bool], tuple[tuple[TranscriptUnit[Any], ...], TranscriptDocument]] = {}
        self._width = 0
        self._timezone = timezone or ZoneInfo(DEFAULT_UI_TIMEZONE)
        self._limits, self._theme = limits, theme

    @property
    def theme(self) -> TuiTheme:
        return self._theme

    def set_theme(self, theme: TuiTheme) -> None:
        if theme.key != self._theme.key:
            self._theme = theme
            self._virtual.clear()
            self._units.clear()
            self._documents.clear()

    @staticmethod
    def _attach_user_preview(unit: RenderUnit[Any], rendered: RenderedUnit) -> None:
        if unit.meta is not None:
            rendered.user_preview = unit.meta[1]

    @staticmethod
    def current_spinner_tick() -> int:
        return _spinner_tick()

    def render_document(
        self, state: CliState, width: int, *, lazy: bool = False, spinner_tick: int | None = None,
    ) -> TranscriptDocument:
        if width != self._width:
            self._virtual.set_width(width)
            self._documents.clear()
            self._width = width
        mode = (state.tools_expanded, state.tasks_expanded, state.diffs_expanded)
        memo = self._units.setdefault(mode, TranscriptUnitMemo())
        units = transcript_units(
            state, self._timezone, width, limits=self._limits, memo=memo, theme=self._theme,
            spinner_tick=spinner_tick,
        )
        if not self._show_header:
            units = units[1:]
        doc_entry = self._documents.get(mode)
        if doc_entry is not None and memo.last_patched_indices is not None:
            prev_sig, document = doc_entry
            if len(prev_sig) == len(units) and document._virtual is not None:
                if memo.last_patched_indices:
                    offset = 1 if self._show_header else 0
                    signature = tuple(units)
                    document._virtual.patch_units(tuple(i + offset for i in memo.last_patched_indices), signature)
                    self._documents[mode] = (signature, document)
                if not lazy:
                    document.materialize_all()
                return document
        signature = tuple(units)
        if doc_entry is not None and len(doc_entry[0]) == len(signature) and all(a is b for a, b in zip(doc_entry[0], signature)):
            if not lazy:
                doc_entry[1].materialize_all()
            return doc_entry[1]
        live_ids = {id(b) for b in state.blocks}
        vdoc = self._virtual.build_document(
            signature, width, lazy=lazy,
            is_live=lambda k: k == "header" or (isinstance(k, tuple) and len(k) > 1 and k[1] in live_ids),
        )
        turn_slots = tuple(_TurnSlot(i, u.meta[0], u.meta[1], u.meta[2]) for i, u in enumerate(signature) if u.meta is not None)
        document = TranscriptDocument.from_virtual(vdoc, turn_slots)
        self._documents[mode] = (signature, document)
        return document

    def render(self, state: CliState, width: int) -> tuple[FormattedText, int]:
        doc = self.render_document(state, width, lazy=False)
        frags: StyleAndTextTuples = []
        for idx in range(doc.line_count):
            if idx:
                frags.append(("", "\n"))
            frags.extend(doc.get_line(idx))
        return FormattedText(frags), doc.line_count

    def clear(self) -> None:
        self._virtual.clear()
        self._units.clear()
        self._documents.clear()
        self._width = 0


def _call_with_theme(fn: Callable[..., Any], theme: TuiTheme) -> Any:
    try:
        return fn(theme=theme)
    except TypeError:
        return fn()


def render_interaction(controller: Any, width: int, *, theme: TuiTheme = DEFAULT_THEME) -> str:
    return "" if controller is None else _capture(_call_with_theme(controller.render, theme), width)


def _capture_renderables(items: Sequence[Any], width: int) -> list[str]:
    if not items:
        return []
    lines = _capture(Group(*items), width).splitlines()
    if isinstance(items[-1], Text) and not items[-1].plain:
        lines.append("")
    return lines


def _render_renderables_ptk(items: Sequence[Any], width: int) -> list[StyleAndTextTuples]:
    if not items:
        return []
    unit = render_rich_unit(Group(*items), width)
    lines = [list(unit.get_line(i)) for i in range(unit.line_count)]
    if isinstance(items[-1], Text) and not items[-1].plain and (len(lines) > 1 or (lines and any(t for _, t in lines[0]))):
        lines.append([])
    return lines


def _strip_outer_blank_lines(lines: list[Any], *, is_blank: Callable[[Any], bool]) -> list[Any]:
    start, end = 0, len(lines)
    while start < end and is_blank(lines[start]):
        start += 1
    while end > start and is_blank(lines[end - 1]):
        end -= 1
    return lines[start:end]


def _body_scroll_indicator_label(above: int, below: int) -> str:
    if above > 0 and below > 0:
        return f"↑ {above} above · ↓ {below} below · PgUp/PgDn"
    if below > 0:
        return f"↓ {below} more {'line' if below == 1 else 'lines'} · PgDn"
    return f"↑ {above} more {'line' if above == 1 else 'lines'} above · PgUp"


def _update_body_scroll_state(controller: Any, scroll: int, max_scroll: int, page_size: int) -> None:
    for attr, val in (("body_scroll", scroll), ("_body_max_scroll", max_scroll), ("_body_page_size", max(1, page_size))):
        if hasattr(controller, attr):
            setattr(controller, attr, val)


def _slice_scrollable_body(
    controller: Any, body_lines: list[Any], room: int, make_indicator: Callable[[int, int], Any],
) -> list[Any]:
    if room <= 0 or not body_lines or len(body_lines) <= room:
        _update_body_scroll_state(controller, 0, 0, max(1, room))
        return [] if room <= 0 else body_lines
    cur = int(getattr(controller, "body_scroll", 0) or 0)
    visible_rows = room - 1 if room >= 2 else 1
    max_scroll = max(0, len(body_lines) - visible_rows)
    scroll = max(0, min(cur, max_scroll))
    _update_body_scroll_state(controller, scroll, max_scroll, visible_rows)
    chunk = body_lines[scroll : scroll + visible_rows]
    return [*chunk, make_indicator(scroll, max_scroll - scroll)] if room >= 2 else chunk


def _layout_interaction_viewport(
    controller: Any, width: int, height: int, offset: int, *, theme: TuiTheme,
    render_items: Callable[[Sequence[Any]], list[Any]], render_option: Callable[[Any], list[Any]],
    render_full: Callable[[], list[Any]], is_blank: Callable[[Any], bool], empty_line: Any,
    make_indicator: Callable[[int, int], Any],
) -> tuple[list[Any], int]:
    del width
    if controller is None or height <= 0:
        return [], 0
    header, options, footer = _call_with_theme(controller.render_sections, theme)
    title_lines = render_items(header[:1]) if header else []
    body_lines = render_items(header[1:]) if len(header) > 1 else []
    heading, hints = [*title_lines, *body_lines], render_items(footer)
    if not options:
        full_lines = render_full()
        if len(full_lines) <= height:
            _update_body_scroll_state(controller, 0, 0, height)
            return full_lines, 0
        pinned_items = [footer[-1]] if footer else []
        extra_footer = list(footer[:-1]) if len(footer) > 1 else []
        for cond in (getattr(controller, "custom_entry", False), bool(getattr(controller, "error", ""))):
            if cond and extra_footer:
                while extra_footer and isinstance(extra_footer[-1], Text) and not extra_footer[-1].plain:
                    extra_footer.pop()
                if extra_footer:
                    pinned_items.insert(0, extra_footer.pop())
        pinned_hints = render_items(pinned_items)
        hint_budget = max(0, height - (1 if title_lines and height >= 3 else 0) - (1 if height >= 3 else 0))
        if len(pinned_hints) > hint_budget:
            pinned_hints = pinned_hints[-hint_budget:] if hint_budget else []
        title_take = title_lines[: min(max(0, height - len(pinned_hints)), max(1 if title_lines and height >= 2 else 0, height - len(pinned_hints)))]
        scroll_body = _strip_outer_blank_lines(body_lines, is_blank=is_blank)
        if notice := _strip_outer_blank_lines(render_items(extra_footer), is_blank=is_blank):
            scroll_body = [*scroll_body, empty_line, *notice] if scroll_body else notice
        shown_body = _slice_scrollable_body(controller, scroll_body, max(0, height - len(title_take) - len(pinned_hints)), make_indicator)
        return [*title_take, *shown_body, *pinned_hints][:height], 0

    rows = [render_option(opt) for opt in options]
    option_rows = [line for opt in rows for line in opt]
    if len(heading) + len(option_rows) + len(hints) <= height:
        _update_body_scroll_state(controller, 0, 0, max(1, len(body_lines)))
        return [*heading, *option_rows, *hints][:height], 0
    while body_lines and is_blank(body_lines[-1]):
        body_lines = body_lines[:-1]
    while hints and is_blank(hints[0]):
        hints = hints[1:]
    if len(title_lines) + len(body_lines) + len(option_rows) + len(hints) > height:
        while body_lines and is_blank(body_lines[0]):
            body_lines = body_lines[1:]
    heading_min = min(len(title_lines), 1) if title_lines and height >= 3 else 0
    hint_height = min(len(hints), max(0, height - heading_min - 1))
    list_min = min(len(option_rows), max(1, (height - heading_min) // 2))
    total_heading = len(title_lines) + len(body_lines)
    heading_height = min(total_heading, max(heading_min, height - hint_height - list_min))
    list_height = max(1, height - hint_height - heading_height)
    selected = min(controller.option_index, len(rows) - 1)
    start = sum(len(opt) for opt in rows[:selected])
    end = start + len(rows[selected])
    offset = max(0, min(offset, max(0, len(option_rows) - list_height)))
    if start < offset:
        offset = start
    elif end > offset + list_height:
        offset = min(start, end - list_height)
    if total_heading <= heading_height:
        visible_heading = [*title_lines, *body_lines]
        _update_body_scroll_state(controller, 0, 0, max(1, len(body_lines)))
    else:
        title_take = title_lines[:heading_height]
        visible_heading = [*title_take, *_slice_scrollable_body(controller, body_lines, max(0, heading_height - len(title_take)), make_indicator)]
    shown_hints = hints[-hint_height:] if hint_height else []
    return [*visible_heading, *option_rows[offset : offset + list_height], *shown_hints][:height], offset


def render_interaction_viewport(
    controller: Any, width: int, height: int, offset: int, *, theme: TuiTheme = DEFAULT_THEME,
) -> tuple[str, int]:
    muted = to_rich_style(theme.tokens.muted_text)
    lines, new_off = _layout_interaction_viewport(
        controller, width, height, offset, theme=theme,
        render_items=lambda items: _capture_renderables(items, width),
        render_option=lambda opt: _capture(opt, width).splitlines(),
        render_full=lambda: render_interaction(controller, width, theme=theme).splitlines(),
        is_blank=lambda s: not s.strip(), empty_line="",
        make_indicator=lambda a, b: _capture(Text(_body_scroll_indicator_label(a, b), style=muted), width),
    )
    return "\n".join(lines), new_off


def render_interaction_viewport_lines(
    controller: Any, width: int, height: int, offset: int, *, theme: TuiTheme = DEFAULT_THEME,
) -> tuple[list[StyleAndTextTuples], int]:
    muted = to_rich_style(theme.tokens.muted_text)

    def _unit_lines(renderable: Any) -> list[StyleAndTextTuples]:
        u = render_rich_unit(renderable, width)
        return [list(u.get_line(i)) for i in range(u.line_count)]

    return _layout_interaction_viewport(
        controller, width, height, offset, theme=theme,
        render_items=lambda items: _render_renderables_ptk(items, width),
        render_option=_unit_lines,
        render_full=lambda: _unit_lines(_call_with_theme(controller.render, theme)),
        is_blank=lambda row: not any(t.strip() for _, t in row), empty_line=[],
        make_indicator=lambda a, b: list(render_rich_unit(Text(_body_scroll_indicator_label(a, b), style=muted), width).get_line(0)),
    )


def _diff_row(
    content: str, kind: str, width: int, *, highlighter: Any = None, theme: TuiTheme = DEFAULT_THEME,
) -> list[Text]:
    available, console = max(1, width - 1), console_for_width(width)
    if kind not in {"add", "delete"}:
        return list(Text(content, style=_preview_line_styles(theme)[kind]).wrap(console, available, overflow="fold"))
    t = theme.tokens
    bg = to_rich_color(t.diff_add_bg if kind == "add" else t.diff_delete_bg)
    marker_fg = to_rich_color(t.diff_add_marker if kind == "add" else t.diff_delete_marker)
    line_fg, trail_bg = to_rich_color(t.diff_line_fg), to_rich_color(t.diff_trail_bg)
    parsed = parse_numbered_change(content) if highlighter is not None else None
    if parsed is None or highlighter is None:
        text, end = Text(content), len(content.rstrip())
        body_style, mk_style = to_rich_style("", fg=line_fg, bg=bg), to_rich_style("", fg=marker_fg, bg=bg)
        matched = re.match(r"^ *([0-9]+)([-+])", content)
        if matched and matched.start(1) < end:
            if body_style:
                text.stylize(body_style, matched.start(1), end)
            if mk_style:
                text.stylize(mk_style, matched.start(2), matched.end(2))
        elif end and body_style:
            text.stylize(body_style, 0, end)
    else:
        indent, number, diff_kind, body = parsed
        num_style = Style(color=line_fg or None, bgcolor=bg or None)
        mk_style = Style(color=marker_fg or None, bgcolor=bg or None)
        text = Text()
        text.append(indent)
        text.append(str(number), num_style)
        text.append("-" if diff_kind == "delete" else "+", mk_style)
        if body:
            text.append(" ", num_style)
            styled = highlighter.style_body(diff_kind, number, body)
            if bg:
                styled.stylize(Style(bgcolor=bg), 0, len(styled))
            text.append_text(styled)
    rows = list(text.wrap(console, available, overflow="fold"))
    if trail_bg:
        for row in rows:
            if pad := max(0, available - row.cell_len):
                row.append(" " * pad, f"on {trail_bg}")
    return rows


@dataclass(frozen=True)
class _ThinkingDetails:
    content: str
    collapsed: bool
    tail_lines: int
    body_style: str = "italic #888888"
    hint_style: str = "#888888"

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        lines = self.content.splitlines() or [self.content]
        if not self.collapsed:
            for line in lines:
                yield Text(line, style=self.body_style)
            return
        max_w = max(1, options.max_width)
        if len(lines) <= self.tail_lines * 2:
            rows = [r for l in lines for r in Text(l, style=self.body_style).wrap(console, max_w, overflow="fold")]
            hidden, tail_rows = max(0, len(rows) - self.tail_lines), rows[-self.tail_lines:]
        else:
            tail_start = max(0, len(lines) - self.tail_lines)
            prefix_rows = sum(_wrapped_line_count(l, console, max_w) for l in lines[:tail_start])
            tail_wrapped = [r for l in lines[tail_start:] for r in Text(l, style=self.body_style).wrap(console, max_w, overflow="fold")]
            hidden, tail_rows = max(0, prefix_rows + len(tail_wrapped) - self.tail_lines), tail_wrapped[-self.tail_lines:]
        if hidden:
            yield Text(f"… {hidden} earlier thinking lines hidden · Ctrl+T to expand", style=self.hint_style, no_wrap=True, overflow="ellipsis")
        for row in tail_rows:
            row.no_wrap, row.overflow = True, "crop"
            yield row


class _SkillMessageMarkdown(HighlightMarkdown):
    def __init__(self, text: str, labels: tuple[str, ...], *, renderer: CodeRenderer = code_renderer, skill_style: str = "bold #e8f4ff on #254b70") -> None:
        super().__init__(text, renderer=renderer)
        self._skill_style = skill_style
        self.inlines = self.inlines | {"skill"}
        pattern = re.compile("(" + "|".join(re.escape(l) for l in labels) + ")")

        def _style(tokens: Any) -> list[Any]:
            out = []
            for tok in tokens:
                if tok.children:
                    tok.children = _style(tok.children)
                if tok.type != "text":
                    out.append(tok)
                    continue
                for part in pattern.split(tok.content):
                    if part:
                        item = copy(tok)
                        item.content = part
                        if part in labels:
                            item.type, item.tag = "skill_inline", "skill"
                        out.append(item)
            return out

        self.parsed = _style(self.parsed)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        with console.use_theme(Theme({"markdown.skill": self._skill_style})):
            yield from super().__rich_console__(console, options)


def _user_message_content(text: str, *, theme: TuiTheme = DEFAULT_THEME) -> Markdown:
    displayed, labels = skill_message_display(text)
    active = _code_renderer_for(theme)
    if labels:
        return _SkillMessageMarkdown(displayed, labels, renderer=active, skill_style=to_rich_style("", fg=theme.tokens.skill_fg, bg=theme.tokens.skill_bg, bold=True))
    return active.markdown(text)


@dataclass(frozen=True)
class _UserMessagePreview:
    content: Any
    expanded: bool
    muted_style: str = "dim"

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        rows = console.render_lines(self.content, options.update(overflow="fold", no_wrap=False), pad=False)
        hidden = max(0, len(rows) - 3)
        for row in (rows if self.expanded else rows[:3]):
            yield from row
            yield Segment.line()
        if hidden:
            hint = "Ctrl+B to collapse" if self.expanded else f"… Ctrl+B to expand · {hidden} more lines"
            yield Text(hint, style=self.muted_style, no_wrap=True, overflow="ellipsis")


def _queued_messages_renderable(messages: list[str], *, theme: TuiTheme = DEFAULT_THEME) -> Any:
    rows = [Text("Messages to be submitted after next tool call (press esc to restore to input, enter twice to interrupt and send immediately)", style=to_rich_style(theme.tokens.muted_text))]
    for msg in messages:
        lines = msg.splitlines() or [""]
        rows.append(Text("  ↳ " + lines[0]))
        rows.extend(Text("    " + l) for l in lines[1:])
    return Padding(Group(*rows), (0, 1))


def render_queued_messages(messages: list[str], width: int, *, theme: TuiTheme = DEFAULT_THEME) -> str:
    return "" if not messages else _capture(_queued_messages_renderable(messages, theme=theme), width)


def render_queued_messages_unit(messages: list[str], width: int, *, theme: TuiTheme = DEFAULT_THEME) -> RenderedUnit:
    return RenderedUnit([], 1, ([],)) if not messages else render_rich_unit(_queued_messages_renderable(messages, theme=theme), width)


def _message(
    block: MessageBlock, thinking_collapsed: bool, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    *, messages_expanded: bool = False, after_user: bool = False, theme: TuiTheme = DEFAULT_THEME,
) -> list[Any]:
    items: list[Any] = []
    top, t = (0 if after_user else 1), theme.tokens
    if block.kind == "user":
        style = to_rich_style("", fg=t.user_bubble_fg, bg=t.user_bubble_pending_bg if block.pending else t.user_bubble_bg)
        label = f"⟳ {block.content}" if block.pending else block.content
        grid = Table.grid(expand=True, padding=0)
        grid.add_column(width=2, no_wrap=True)
        grid.add_column(ratio=1)
        grid.add_row(Text("› "), _UserMessagePreview(_user_message_content(label, theme=theme), messages_expanded, muted_style=to_rich_style(t.muted_text)))
        att_style = to_rich_style(t.user_attachment_fg)
        content = [grid, *(Text(f"▣ Image #{i}  {ref.filename} · {_format_bytes(ref.size)}", style=att_style) for i, ref in enumerate(block.attachments, 1))]
        items.append(Padding(Padding(Group(*content), (1, 1, 1, 1), style=style), (top, 0, 1, 0)))
    elif block.kind == "assistant":
        if block.thinking:
            details = _ThinkingDetails(block.thinking, thinking_collapsed, limits.tail_lines, body_style=to_rich_style(t.thinking_body), hint_style=to_rich_style(t.thinking_hint))
            items.append(Padding(Group(Text("Thinking", style=to_rich_style(t.thinking_title)), Padding(details, (0, 0, 0, 2))), (top, 1, 0, 1)))
        if block.content:
            items.append(Padding(_code_renderer_for(theme).markdown(block.content), (1 if block.thinking else top, 1, 0, 1)))
    elif block.kind == "error":
        items.append(Padding(Text(f"Error: {block.content}", style=to_rich_style(t.error_text)), (top, 1, 0, 1)))
    else:
        body_style = to_rich_style(t.system_body if (block.command_title or block.styled_spans or block.status_marker) else t.system_notice)
        text = Text(block.content, style=body_style)
        span_map = {
            "green": to_rich_style(t.mcp_connected),
            "red": to_rich_style(t.mcp_error),
            "brand": to_rich_style(t.header_brand),
        }
        for start, end, st in block.styled_spans:
            text.stylize(span_map.get(st, st), start, end)
        if block.status_marker:
            sym, col = _tool_status_marker(block.status_marker, theme=theme)
            text = Text.assemble((f"{sym} ", col), text)
        if block.command_title:
            panel = Group(Text(block.command_title, style=to_rich_style(t.command_panel_title)), Text(""), Padding(text, (0, 0, 0, 2)))
            items.append(Padding(panel, (top, 1, 0, 0)))
        else:
            items.append(Padding(text, (top, 1, 0, block.left_padding)))
    return items


def _turn_summary(block: TurnSummaryBlock, timezone: ZoneInfo, *, theme: TuiTheme = DEFAULT_THEME) -> Any:
    hours, rem = divmod(max(0, int(block.elapsed_seconds)), 3600)
    minutes, seconds = divmod(rem, 60)
    dur = f"{hours}h {minutes}m {seconds}s" if hours else f"{minutes}m {seconds}s" if minutes else f"{seconds}s"
    return Padding(Text(f"Worked for {dur} · {block.finished_at.astimezone(timezone).strftime('%H:%M')}", style=to_rich_style(theme.tokens.muted_text)), (0, 1, 0, 1))


def _header(*, theme: TuiTheme = DEFAULT_THEME) -> list[Any]:
    t, muted = theme.tokens, to_rich_style(theme.tokens.muted_text)
    title = Text.assemble(("DeepAgentCLI", to_rich_style(t.header_brand)), (f" v{package_version()}", muted), ("  terminal coding agent", muted))
    return [title, Rule(style=to_rich_style(t.transcript_rule)), Text("")]


def _is_explore(block: Any) -> TypeGuard[ToolBlock]:
    return isinstance(block, ToolBlock) and tool_group(block.name) == "explore"


def _preview_label(preview: ToolPreview) -> str:
    return preview.title or preview.summary or f"{preview.verb} {preview.target}".strip() or preview.kind


def _explore_group(
    blocks: Sequence[ToolBlock], width: int = 80, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    after_user: bool = False, previews: Sequence[ToolPreview] | None = None,
    theme: TuiTheme = DEFAULT_THEME, disclosure: str = "", body_hidden: bool = False,
    spinner_tick: int | None = None,
) -> Any:
    previews = list(previews) if previews is not None else [build_tool_preview(b, limits=limits) for b in blocks]
    running, waiting = any(b.status == "running" for b in blocks), any(b.status == "waiting" for b in blocks)
    interrupted = sum(b.status == "interrupted" for b in blocks)
    failed = [(b, p) for b, p in zip(blocks, previews) if b.is_error]
    symbol, color = _tool_status_marker(
        "error" if failed or interrupted else "running" if running else "waiting" if waiting else "completed",
        theme=theme, spinner_tick=spinner_tick,
    )
    muted, branch_style = to_rich_style(theme.tokens.muted_text), to_rich_style(theme.tokens.tree_branch)
    count, max_w = len(blocks), max(1, width - 1)
    verb = "Exploring" if running else "Explore" if waiting or interrupted or failed else "Explored"
    title = Text.assemble(
        (f"{symbol} ", color), *([_disclosure_span(disclosure, theme=theme)] if disclosure else []),
        _styled_action_heading(f"{verb} {count} {'item' if count == 1 else 'items'}", action_label=verb, category="explore", theme=theme),
        (f" · {len(failed)} failed", muted) if failed else ("", ""),
        (f" · {interrupted} interrupted", muted) if interrupted else ("", ""),
        (" — waiting for input" if waiting and not running else "", muted),
    )
    title.truncate(max_w, overflow="ellipsis")
    if body_hidden:
        return Group(*([] if after_user else [Text("")]), title)
    rows: list[Text] = []

    def _add(row: Text) -> None:
        row.truncate(max_w, overflow="ellipsis")
        rows.append(row)

    if (hidden := count - limits.explore_preview_items) > 0:
        _add(_tree_branch(f"… {hidden} more", glyph="├", theme=theme))
    shown = previews[-limits.explore_preview_items:]
    for i, p in enumerate(shown):
        lbl = _styled_action_heading(_preview_label(p), action_label=p.action_label, category=p.action_category, theme=theme, operand_style="")
        _add(_tree_branch(lbl, glyph="└" if i == len(shown) - 1 else "├", theme=theme))
    if failed:
        if omitted := max(0, len(failed) - limits.explore_failure_items):
            _add(_tree_branch(f"… {omitted} more failed", glyph="├", theme=theme))
        for _b, p in failed[-limits.explore_failure_items:]:
            _add(Text.assemble((f"  ├ {p.title or _preview_label(p)}", branch_style), (f": {p.detail}" if p.detail else "", branch_style)))
    _add(Text(f"  {EXPAND_HINT}", style=muted))
    return Group(*([] if after_user else [Text("")]), title, *rows)


def _card_output(block: ToolBlock, preview: ToolPreview) -> str:
    return block.output if preview.display_output is None else preview.display_output


def _tool(
    block: ToolBlock, expanded: bool, width: int = 80, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    after_user: bool = False, tasks_expanded: bool = False, files_full: bool = False, theme: TuiTheme = DEFAULT_THEME,
) -> Any:
    return render_tool_preview(
        block, build_tool_preview(block, limits=limits, full=expanded or files_full),
        expanded=expanded, width=width, limits=limits, after_user=after_user, tasks_expanded=tasks_expanded, theme=theme,
    )


def _append_diff_counts(target: Text, added: int, deleted: int, theme: TuiTheme) -> None:
    target.append(" (")
    target.append(f"+{added}", style=to_rich_style(theme.tokens.diff_add_stat))
    target.append(" ")
    target.append(f"-{deleted}", style=to_rich_style(theme.tokens.diff_delete_stat))
    target.append(")")


def render_tool_preview(
    block: ToolBlock, preview: ToolPreview, *, expanded: bool, width: int = 80,
    limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS, after_user: bool = False,
    tasks_expanded: bool = False, mutation_highlighter: Any = None,
    section_highlighters: dict[str, Any] | None = None, theme: TuiTheme = DEFAULT_THEME,
    disclosure: str = "", body_hidden: bool = False, spinner_tick: int | None = None,
) -> Any:
    if preview.command_execution is not None:
        return _command_card(
            block.output, preview.command_execution, expanded, width, limits=limits, after_user=after_user,
            heading=preview.title, action_label=preview.action_label, action_category=preview.action_category,
            theme=theme, disclosure=disclosure, body_hidden=body_hidden, spinner_tick=spinner_tick,
        )
    if preview.kind == "failure":
        return _failure_card(block, preview, expanded, width, after_user=after_user, theme=theme, disclosure=disclosure, body_hidden=body_hidden)
    console, t = console_for_width(width), theme.tokens
    muted, error_style = to_rich_style(t.muted_text), to_rich_style(t.error_text)
    if preview.kind == "task":
        title = _subagent_title(
            block.status, preview.target, is_error=block.is_error,
            background=is_background_launch(block.name, block.arguments),
            max_width=max(1, width - 2), disclosure=disclosure, theme=theme, spinner_tick=spinner_tick,
        )
    else:
        symbol, color = _tool_status_marker(block.status, block.is_error, theme=theme, spinner_tick=spinner_tick)
        summary = preview.title or f"{preview.verb} {preview.target}".strip()
        title = Text.assemble(
            (f"{symbol} ", color), *([_disclosure_span(disclosure, theme=theme)] if disclosure else []),
            _styled_action_heading(summary, action_label=preview.action_label, category=preview.action_category, theme=theme),
        )
        mut = preview.file_mutation
        if mut is not None and mut.diff is not None and preview.detail.startswith("(+") and preview.detail.endswith(")"):
            _append_diff_counts(title, mut.diff.added or 0, mut.diff.deleted or 0, theme)
        elif preview.group == "mutation" and preview.detail:
            title.append(f" {preview.detail}", style=to_rich_style(t.title_operand))
        title.append("" if preview.omit_status_suffix else _tool_status_suffix(block.status), style=muted)
    pad = (0 if after_user else 1, 0, 0, 0)
    if body_hidden:
        return Padding(Group(_single_line_title(title, width)), pad, expand=False)
    body: list[Any] = list(_wrap_card_line(title, console, width, theme=theme))
    if preview.kind == "task":
        if output := block.output.strip():
            body.extend(_subagent_result(output, console, width, expanded=tasks_expanded, limit=limits.tail_lines, error=block.is_error, text_at=2, spine="", theme=theme))
        body.extend(_subagent_tree(block.subtasks, console=console, width=width, expanded=tasks_expanded, limit=limits.tail_lines, theme=theme, spinner_tick=spinner_tick))
    elif preview.group == "mutation":
        body.extend(_mutation_body(preview, width, mutation_highlighter=mutation_highlighter, section_highlighters=section_highlighters, theme=theme))
    elif preview.lines:
        st = error_style if block.is_error else muted
        for line in preview.lines:
            body.extend(_wrap_card_line(Text(f"  {line.text}", style=st), console, width, theme=theme))
    elif preview.group == "web" and not expanded and preview.detail:
        body.extend(_wrap_card_line(Text(f"  … {preview.detail} · {EXPAND_HINT}", style=muted), console, width, theme=theme))
    else:
        for line in (preview.expanded_lines if expanded else preview.collapsed_lines):
            body.extend(_wrap_card_line(Text(f"  {line.text}", style=muted), console, width, theme=theme))
        if output := _card_output(block, preview).strip():
            err = block.is_error
            syntax = preview.syntax if preview.kind == "read" and not err else None
            body.extend(_output_tail(
                output.splitlines(), console, width, expanded=expanded, limit=limits.tail_lines, indent=2,
                style=error_style if err else muted, earlier=False,
                filename=preview.target if syntax else None, language=syntax, theme=theme, is_error=err,
            ))
    return Padding(Group(*body), pad, expand=False)


def _subagent_title(
    status: str, description: str, *, is_error: bool = False, background: bool = False,
    max_width: int | None = None, disclosure: str = "", theme: TuiTheme = DEFAULT_THEME,
    spinner_tick: int | None = None,
) -> Text:
    desc = " ".join(str(description or "").split()) or "Delegated task"
    failed = status not in {"cancelled", "interrupted", "waiting", "unconfirmed"} and (is_error or status in {"failed", "error"})
    symbol, color = _tool_status_marker("error" if failed else status, failed, theme=theme, spinner_tick=spinner_tick)
    marker, label = f"{symbol} ", ("Running SubAgent" if status == "running" else "SubAgent")
    prefix, bg_suffix, status_suffix = f"{label} · ", (" · background" if background else ""), _tool_status_suffix(status, failed=failed)
    if max_width is not None:
        fixed = get_cwidth(marker) + get_cwidth(disclosure) + get_cwidth(prefix) + get_cwidth(bg_suffix) + get_cwidth(status_suffix)
        if (budget := max_width - fixed) > 0:
            summary = f"{prefix}{_truncate_cells(desc, budget)}{bg_suffix}"
        else:
            summary = _truncate_cells(f"{label}{bg_suffix}", max(0, max_width - get_cwidth(marker) - get_cwidth(disclosure) - get_cwidth(status_suffix)))
    else:
        summary = f"{prefix}{desc}{bg_suffix}"
    title = Text.assemble(
        (marker, color), *([_disclosure_span(disclosure, theme=theme)] if disclosure else []),
        _styled_action_heading(summary, action_label=label, category="error" if failed else "agent", theme=theme),
    )
    if max_width is not None and get_cwidth(title.plain) + get_cwidth(status_suffix) > max_width:
        status_suffix = _truncate_cells(status_suffix, max(0, max_width - get_cwidth(title.plain)))
    title.append(status_suffix, style=to_rich_style(theme.tokens.muted_text))
    return title


def _subagent_result(
    text: str, console: Console, width: int, *, expanded: bool, limit: int, error: bool,
    text_at: int, spine: str, theme: TuiTheme = DEFAULT_THEME,
) -> list[Text]:
    muted = to_rich_style(theme.tokens.muted_text)
    style = to_rich_style(theme.tokens.error_text) if error else muted
    rows = [r for l in (text.splitlines() or [""]) for r in _framed(Text(l, style=style), spine=spine, column=text_at, console=console, width=width, theme=theme)]
    notice = _framed(Text(hidden_output_notice(max(0, len(rows) - limit), hint=TASK_EXPAND_HINT), style=muted), spine=spine, column=text_at, console=console, width=width, theme=theme)
    return _fold_output_rows(rows, notice, expanded=expanded, limit=limit)


def _subagent_tree(
    nodes: Sequence[SubtaskView], *, console: Console, width: int, expanded: bool, limit: int,
    pad: str = "", theme: TuiTheme = DEFAULT_THEME, spinner_tick: int | None = None,
) -> list[Text]:
    lines: list[Text] = []
    last, branch_style = len(nodes) - 1, to_rich_style(theme.tokens.tree_branch)
    for i, node in enumerate(nodes):
        is_last = i == last
        branch, spine, text_at = _tree_frame(last=is_last, pad=pad)
        failed = node.status in {"failed", "error"}
        title = Text.assemble(
            (branch, branch_style),
            _subagent_title(
                node.status, node.description, is_error=failed,
                max_width=max(1, width - 2 - get_cwidth(branch)), theme=theme, spinner_tick=spinner_tick,
            ),
        )
        lines.extend(_wrap_card_line(title, console, width, indent=text_at, spine=spine, theme=theme))
        if body := (node.result or node.reason).strip():
            lines.extend(_subagent_result(body, console, width, expanded=expanded, limit=limit, error=failed, text_at=text_at, spine=spine, theme=theme))
        if node.children:
            lines.extend(_subagent_tree(node.children, console=console, width=width, expanded=expanded, limit=limit, pad=pad + ("  " if is_last else "│ "), theme=theme, spinner_tick=spinner_tick))
    return lines


def _command_card(
    output: str, preview: CommandExecutionPreview, expanded: bool, width: int, *,
    limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS, after_user: bool = False,
    heading: str = "", action_label: str = "", action_category: ActionCategory = "command",
    theme: TuiTheme = DEFAULT_THEME, disclosure: str = "", body_hidden: bool = False,
    spinner_tick: int | None = None,
) -> Any:
    status, muted = preview.status, to_rich_style(theme.tokens.muted_text)
    suffix = _tool_status_suffix(status, cancelled=False)
    symbol, color = _tool_status_marker(
        {"running": "running", "waiting": "waiting", "succeeded": "completed"}.get(status, "error"),
        theme=theme, spinner_tick=spinner_tick,
    )
    title = Text.assemble(
        (f"{symbol} ", color), *([_disclosure_span(disclosure, theme=theme)] if disclosure else []),
        _styled_action_heading(heading or preview.command, action_label=action_label, category=action_category, theme=theme),
        (suffix, muted),
    )
    console, pad = console_for_width(width), (0 if after_user else 1, 0, 0, 0)
    if body_hidden:
        return Padding(Group(_single_line_title(title, width)), pad, expand=False)
    body: list[Any] = []
    cmd_lines = _wrap_card_line(title, console, width, theme=theme)
    if not expanded and len(cmd_lines) > limits.head_lines:
        body.extend(cmd_lines[:limits.head_lines])
        body.extend(_wrap_card_line(Text(f"  … {len(cmd_lines) - limits.head_lines} more command lines hidden · {EXPAND_HINT}{suffix}", style=muted), console, width, theme=theme))
    else:
        body.extend(cmd_lines)
    display_output = output
    if preview.truncated:
        display_output = re.sub(r"(?:\n\n|^)\[Output truncated(?::|\.)[^\]]*\]", "", display_output, count=1, flags=re.DOTALL).removesuffix("\n\n[output truncated]")
    if status == "failed" and preview.exit_code is not None:
        footer = f"Exit code: {preview.exit_code}"
        display_output = "" if display_output == footer else display_output.removesuffix(f"\n\n{footer}")
    elif status == "cancelled":
        display_output = "" if display_output == "Cancelled by user." else display_output.removesuffix("\n\nCancelled by user.")
    elif status == "timeout":
        display_output = re.sub(r"(?:\n\n|^)Error: Command timed out after [0-9.]+ seconds\.$", "", display_output)
    lines = display_output.strip().splitlines()
    if not lines and status not in {"running", "waiting", "interrupted"}:
        lines = ["(no output)"]
    if lines:
        body.extend(_wrap_card_line(_tree_branch("output", theme=theme), console, width, theme=theme))
    body.extend(_output_tail(lines, console, width, expanded=expanded, limit=limits.tail_lines, style=muted, theme=theme))
    if preview.truncated:
        notice = f"Full output could not be saved: {preview.log_error}" if preview.log_error else (f"Output truncated · full output: {preview.log_path}" if preview.log_path else "Output truncated")
        body.extend(_wrap_card_line(Text(f"  {notice}", style=muted), console, width, theme=theme))
    return Padding(Group(*body), pad, expand=False)


def _mutation_highlighter(preview: ToolPreview, *, theme: TuiTheme = DEFAULT_THEME) -> Any:
    active, mut = _code_renderer_for(theme), preview.file_mutation
    if mut is not None and mut.diff is not None and mut.diff.full_diff:
        return active.diff_from_unified(mut.diff.full_diff, path=mut.diff.path, language=preview.syntax)
    return active.diff_for_path(mut.path if mut is not None else preview.target, language=preview.syntax)


def _mutation_tree(
    preview: ToolPreview, width: int, *, mutation_highlighter: Any = None,
    section_highlighters: dict[str, Any] | None = None, theme: TuiTheme = DEFAULT_THEME,
) -> list[Any]:
    mut = preview.file_mutation
    if mut is None:
        return []
    console, sections, body = console_for_width(width), mut.sections, []
    single, primary, active = len(sections) == 1, mutation_highlighter or _mutation_highlighter(preview, theme=theme), _code_renderer_for(theme)
    line_styles, branch_style = _preview_line_styles(theme), to_rich_style(theme.tokens.tree_branch)
    last = len(sections) - 1
    for i, sec in enumerate(sections):
        branch, spine, text_at = _tree_frame(last=i == last)
        column = max(0, text_at - (NUMBER_GUTTER - 1))
        if not single:
            label = Text(sec.path)
            if sec.has_diff and mut.operation in {"create", "modify", "overwrite"} and not (mut.operation == "create" and sec.added == 0 and sec.deleted == 0):
                _append_diff_counts(label, sec.added, sec.deleted, theme)
            body.extend(_wrap_card_line(Text.assemble((branch, branch_style), label), console, width, indent=text_at, spine=spine, theme=theme))
        hl = primary if single else (section_highlighters[sec.path] if section_highlighters and sec.path in section_highlighters else active.diff_for_path(sec.path))
        content_w, rows = max(2, width - column), []
        for line in sec.lines:
            if line.style in {"add", "delete"}:
                rows.extend(_frame_text(r, spine=spine, column=column, theme=theme) for r in _diff_row(line.text, line.style, content_w, highlighter=hl, theme=theme))
            elif line.text:
                rows.extend(_framed(Text(line.text, style=line_styles[line.style]), spine=spine, column=column, console=console, width=width, theme=theme))
        if single and rows:
            rows[0] = Text.assemble((branch[:column], branch_style), rows[0][column:])
        body.extend(rows)
    for line in mut.footer:
        body.extend([Text("")] if not line.text else _wrap_card_line(Text(f"  {line.text}", style=line_styles[line.style]), console, width, theme=theme))
    return body


def _mutation_body(
    preview: ToolPreview, width: int = 80, *, mutation_highlighter: Any = None,
    section_highlighters: dict[str, Any] | None = None, theme: TuiTheme = DEFAULT_THEME,
) -> list[Any]:
    if preview.file_mutation is not None and preview.file_mutation.sections:
        return _mutation_tree(preview, width, mutation_highlighter=mutation_highlighter, section_highlighters=section_highlighters, theme=theme)
    console, line_styles = console_for_width(width), _preview_line_styles(theme)
    primary = mutation_highlighter or _mutation_highlighter(preview, theme=theme)
    body: list[Any] = []
    for line in preview.lines:
        if not line.text:
            body.append(Text(""))
        elif line.style in {"add", "delete"}:
            body.extend(_diff_row(f"  {line.text}", line.style, width, highlighter=primary, theme=theme))
        else:
            body.extend(Text(f"  {line.text}", style=line_styles[line.style]).wrap(console, max(1, width - 2), overflow="fold"))
    return body


def _failure_card(
    block: ToolBlock, preview: ToolPreview, expanded: bool, width: int, *,
    after_user: bool = False, theme: TuiTheme = DEFAULT_THEME, disclosure: str = "", body_hidden: bool = False,
) -> Any:
    symbol, color = _tool_status_marker("error", theme=theme)
    muted, console = to_rich_style(theme.tokens.muted_text), console_for_width(width)
    title = Text.assemble(
        (f"{symbol} ", color), *([_disclosure_span(disclosure, theme=theme)] if disclosure else []),
        _styled_action_heading(preview.title or preview.target, action_label=preview.action_label, category="error", theme=theme),
    )
    body: list[Any] = [] if after_user else [Text("")]
    if body_hidden:
        body.append(_single_line_title(title, width))
        return Group(*body)
    body.extend(_wrap_card_line(title, console, width, theme=theme))
    if lines := (_card_output(block, preview).strip().splitlines() if expanded else [l.text for l in preview.lines]):
        body.extend(_wrap_card_line(_tree_branch("output", theme=theme), console, width, theme=theme))
        for line in lines:
            body.extend(_wrap_card_line(Text(f"    {line}", style=muted), console, width, indent=4, theme=theme))
    return Group(*body)


def _wrapped_line_count(line: str, console: Console, inner_width: int) -> int:
    if not line or (len(line) <= inner_width and line.isascii() and "\t" not in line):
        return 1
    return max(1, len(Text(line).wrap(console, inner_width, overflow="fold")))


def _highlight_and_wrap(
    lines: list[str], start_offset: int, console: Console, width: int, *,
    indent: int, style: str, theme: TuiTheme, active_code: CodeRenderer,
    syntax_active: bool, filename: str | None, language: str | None,
) -> list[Text]:
    pad = " " * indent
    if not syntax_active:
        return [r for l in lines[start_offset:] for r in _wrap_card_line(Text(f"{pad}{l}", style=style), console, width, indent=indent, theme=theme)]
    ctx_start = max(0, start_offset - 24) if start_offset else 0
    styled_all = list(active_code.render_code("\n".join(lines[ctx_start:]), filename=filename, language=language).split("\n"))
    need = len(lines) - ctx_start
    while len(styled_all) < need:
        styled_all.append(Text())
    rows: list[Text] = []
    for styled in styled_all[start_offset - ctx_start : need]:
        rt = Text(pad)
        rt.append_text(styled)
        rows.extend(_wrap_card_line(rt, console, width, indent=indent, theme=theme))
    return rows


def _output_tail(
    lines: list[str], console: Console, width: int, *, expanded: bool, limit: int,
    indent: int = 4, style: str = "dim", earlier: bool = True,
    filename: str | None = None, language: str | None = None, theme: TuiTheme = DEFAULT_THEME, is_error: bool = False,
) -> list[Text]:
    active_code = _code_renderer_for(theme)
    use_syntax = language is not None or (filename is not None and active_code.syntax_for_path(filename) is not None)
    syntax_active = use_syntax and not is_error and style != "red"
    available = max(1, width - 2)
    inner_width = max(1, available - min(max(0, indent), available - 1))
    if not expanded and limit > 0 and len(lines) > limit:
        tail_start = len(lines) - limit
        prefix_rows = sum(_wrapped_line_count(l, console, inner_width) for l in lines[:tail_start])
        tail_rows = _highlight_and_wrap(lines, tail_start, console, width, indent=indent, style=style, theme=theme, active_code=active_code, syntax_active=syntax_active, filename=filename, language=language)
        notice = _wrap_card_line(Text(f"{' ' * indent}{hidden_output_notice(prefix_rows + len(tail_rows) - limit, earlier=earlier)}", style=style), console, width, indent=indent, theme=theme)
        return [*notice, *tail_rows[-limit:]]
    rows = _highlight_and_wrap(lines, 0, console, width, indent=indent, style=style, theme=theme, active_code=active_code, syntax_active=syntax_active, filename=filename, language=language)
    notice = _wrap_card_line(Text(f"{' ' * indent}{hidden_output_notice(len(rows) - limit, earlier=earlier)}", style=style), console, width, indent=indent, theme=theme)
    return _fold_output_rows(rows, notice, expanded=expanded, limit=limit)


def _fold_output_rows(rows: list[Text], notice: list[Text], *, expanded: bool, limit: int) -> list[Text]:
    return rows if expanded or len(rows) <= limit else [*notice, *rows[-limit:]]


def _wrap_card_line(
    line: Text, console: Console, width: int, *, indent: int = 2, spine: str = "", theme: TuiTheme = DEFAULT_THEME,
) -> list[Text]:
    available = max(1, width - 2)
    plain = line.plain
    if (
        "\n" not in plain and "\r" not in plain and "\t" not in plain
        and not plain.endswith(" ")
        and (
            (len(plain) <= available and plain.isascii())
            or len(plain) * 2 <= available
        )
    ):
        return [line]
    indent = min(max(0, indent), available - 1)
    prefix, content = line[:indent], line[indent:]
    wrapped = list(content.wrap(console, max(1, available - indent), overflow="fold")) or [Text("")]
    gap, branch_style = " " * max(0, indent - len(spine)), to_rich_style(theme.tokens.tree_branch)
    return [
        Text.assemble(prefix, part) if i == 0
        else (Text.assemble(Text(spine, style=branch_style), Text(gap), part) if spine else Text.assemble(Text(" " * indent, style=line.style), part))
        for i, part in enumerate(wrapped)
    ]


def _tool_status_suffix(status: str, *, failed: bool = False, cancelled: bool = True) -> str:
    if status == "waiting":
        return " — waiting for input"
    if status == "interrupted":
        return " — interrupted (completion unconfirmed)"
    if status == "unconfirmed":
        return " — completion unconfirmed"
    if cancelled and status == "cancelled":
        return " — cancelled"
    return " — failed" if failed else ""


def _tool_status_marker(
    status: str, is_error: bool = False, *, theme: TuiTheme = DEFAULT_THEME, spinner_tick: int | None = None,
) -> tuple[str, str]:
    t = theme.tokens
    if status == "running":
        return spinner_frame(tick=spinner_tick), to_rich_style(t.status_running)
    if status == "waiting":
        return "•", to_rich_style(t.status_waiting)
    if status in {"error", "interrupted", "cancelled", "unconfirmed"} or is_error:
        return "•", to_rich_style(t.status_error)
    return "•", to_rich_style(t.status_completed)


def _spinner_tick() -> int:
    return int(time.monotonic() * 10) % len(_SPINNER_FRAMES)


def spinner_frame(now: float | None = None, *, tick: int | None = None) -> str:
    if tick is not None:
        return _SPINNER_FRAMES[tick % len(_SPINNER_FRAMES)]
    return _SPINNER_FRAMES[_spinner_tick() if now is None else int(now * 10) % len(_SPINNER_FRAMES)]


def _format_bytes(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MiB"
    return f"{size / 1024:.0f} KiB" if size >= 1024 else f"{size} B"


def _render_unit(renderable: Any, width: int) -> RenderedUnit:
    return render_rich_unit(renderable, width)


def _capture(renderable: Any, width: int) -> str:
    return capture_rich_ansi(renderable, width)
