from __future__ import annotations

import time
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import dataclass, field
from io import StringIO
from typing import Any, TypeGuard
from zoneinfo import ZoneInfo

from prompt_toolkit import ANSI
from prompt_toolkit.formatted_text import FormattedText, StyleAndTextTuples, to_formatted_text
from prompt_toolkit.formatted_text.utils import split_lines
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

from agent.cli.previews import (
    CommandExecutionPreview,
    EXPAND_HINT,
    TASK_EXPAND_HINT,
    NUMBER_GUTTER,
    ToolPreview,
    hidden_output_notice,
    aggregate_file_mutations,
    build_tool_preview,
    file_tool_preview,
    normalize_file_mutation,
    split_action_heading,
    tool_group,
)
from agent.cli.highlighting import (
    CodeRenderer,
    HighlightMarkdown,
    code_renderer,
    parse_numbered_change,
)
from agent.cli.state import CliState, MessageBlock, SubtaskView, ToolBlock, TurnSummaryBlock
from agent.cli.theme import ActionCategory, DEFAULT_THEME, TuiTheme, to_rich_color, to_rich_style
from agent.subagents.notifications import is_background_launch
from agent.cli.skills import skill_message_display
from agent.cli.display import DEFAULT_UI_DISPLAY_LIMITS, DEFAULT_UI_TIMEZONE, UiDisplayLimits
from agent.cli.formatting import _truncate_cells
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
    same_owner as _same_owner,
)
from agent.version import package_version


# Diff palette defaults (mirrored from DEFAULT_THEME for backwards-compatible imports).
DIFF_ADD_BG = DEFAULT_THEME.tokens.diff_add_bg
DIFF_DELETE_BG = DEFAULT_THEME.tokens.diff_delete_bg
DIFF_ADD_MARKER = DEFAULT_THEME.tokens.diff_add_marker
DIFF_DELETE_MARKER = DEFAULT_THEME.tokens.diff_delete_marker
DIFF_ADD_STAT = DEFAULT_THEME.tokens.diff_add_stat
DIFF_DELETE_STAT = DEFAULT_THEME.tokens.diff_delete_stat
DIFF_TRAIL_BG = DEFAULT_THEME.tokens.diff_trail_bg
# Shared style for tree leaders (Ran └ output, explore and SubAgent ├ / │ / └).
TREE_BRANCH_STYLE = DEFAULT_THEME.tokens.tree_branch


def _preview_line_styles(theme: TuiTheme = DEFAULT_THEME) -> dict[str, str]:
    t = theme.tokens
    return {
        "plain": "",
        "dim": to_rich_style(t.muted_text),
        "hunk": to_rich_style(t.hunk_header),
        "add": to_rich_style("", fg=t.diff_line_fg, bg=t.diff_add_bg),
        "delete": to_rich_style("", fg=t.diff_line_fg, bg=t.diff_delete_bg),
        "error": to_rich_style(t.error_text),
        "url": to_rich_style(t.url_text),
    }


# PreviewLine style -> Rich style mapping for line-oriented mutation bodies (default theme).
_PREVIEW_LINE_STYLES: dict[str, str] = _preview_line_styles(DEFAULT_THEME)


def _code_renderer_for(theme: TuiTheme = DEFAULT_THEME) -> CodeRenderer:
    if theme.pygments_style() is code_renderer.theme:
        return code_renderer
    return CodeRenderer(theme=theme.pygments_style())


def _styled_action_heading(
    heading: str,
    *,
    action_label: str = "",
    category: ActionCategory = "agent",
    theme: TuiTheme = DEFAULT_THEME,
    operand_style: str | None = None,
) -> Text:
    """Color the leading execution action verb by semantic category and keep the operand crisp."""
    verb, rest = split_action_heading(heading, action_label)
    op_style = to_rich_style(theme.tokens.title_operand) if operand_style is None else operand_style
    parts: list[tuple[str, str]] = []
    if verb:
        parts.append((verb, theme.action_style(category)))
    if rest:
        parts.append((rest, op_style))
    return Text.assemble(*parts)


def _tree_branch(
    label: str | Text,
    *,
    glyph: str = "└",
    indent: str = "  ",
    label_style: str | None = None,
    theme: TuiTheme = DEFAULT_THEME,
) -> Text:
    """Shared `└` / `├` row. Default matches Ran: whole line dim; pass label_style to keep label undimmed."""
    branch_style = to_rich_style(theme.tokens.tree_branch)
    leader = f"{indent}{glyph} "
    if isinstance(label, Text):
        return Text.assemble((leader, branch_style), label)
    if label_style is None:
        return Text(f"{leader}{label}", style=branch_style)
    return Text.assemble((leader, branch_style), (label, label_style))


def _tree_frame(*, last: bool, pad: str = "") -> tuple[str, str, int]:
    """One sibling in the shared tree.

    Every tree uses a short ``├`` / ``└``. ``spine`` continues under every
    non-last sibling. ``text_at`` is where nested title text starts.
    """
    branch = f"  {pad}{'└' if last else '├'} "
    spine = "" if last else f"  {pad}│"
    return branch, spine, len(branch) + 2


def _tree_child_pad(pad: str, *, last: bool) -> str:
    return pad + ("  " if last else "│ ")


def _frame_text(text: Text, *, spine: str, column: int, theme: TuiTheme = DEFAULT_THEME) -> Text:
    """Put ``text`` at ``column``, keeping ``spine`` dim and out of the text style."""
    gap = " " * max(0, column - len(spine))
    branch_style = to_rich_style(theme.tokens.tree_branch)
    return Text.assemble(
        Text(spine, style=branch_style) if spine else Text(""),
        Text(gap),
        text,
    )


def _framed(
    text: Text, *, spine: str, column: int, console: Console, width: int,
    theme: TuiTheme = DEFAULT_THEME,
) -> list[Text]:
    return _wrap_card_line(
        _frame_text(text, spine=spine, column=column, theme=theme),
        console, width, indent=column, spine=spine, theme=theme,
    )


def render_transcript(
    state: CliState,
    width: int,
    timezone: ZoneInfo | None = None,
    *,
    limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    theme: TuiTheme = DEFAULT_THEME,
) -> str:
    return "\n".join(
        _capture(unit.layout(unit.prepare(), width), width) for unit in transcript_units(
            state, timezone, width, limits=limits, theme=theme,
        )
    )


# --- Incremental & virtualized transcript rendering -----------------------
#
# The transcript is split into width-independent render units: the header, one
# message, one tool, or one collapsed group. Each unit follows the generic
# two-stage RenderUnit(prepare, layout) contract from `agent.cli.viewport`:
# `prepare()` is cached across width changes and `layout(model, width)` is only
# rasterized for visible viewport rows in lazy mode.

TranscriptUnit = RenderUnit


@dataclass(frozen=True)
class TranscriptTurn:
    message_id: str
    preview: str
    start: int
    end: int  # Exclusive end of the bubble, before its trailing spacer.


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
        self,
        units: tuple[RenderedUnit, ...] = (),
        starts: tuple[int, ...] = (),
        line_count: int = 0,
        turns: tuple[TranscriptTurn, ...] = (),
        *,
        _virtual: VirtualDocument | None = None,
        _turn_slots: tuple[_TurnSlot, ...] = (),
    ) -> None:
        self._static_units = units
        self._static_starts = starts
        self._static_line_count = line_count
        self._static_turns = turns
        self._virtual = _virtual
        self._turn_slots = _turn_slots
        self._turns_cache: tuple[int, tuple[TranscriptTurn, ...]] | None = None

    @classmethod
    def from_virtual(
        cls,
        virtual: VirtualDocument,
        turn_slots: tuple[_TurnSlot, ...],
    ) -> TranscriptDocument:
        return cls(_virtual=virtual, _turn_slots=turn_slots)

    @property
    def width(self) -> int:
        return self._virtual.width if self._virtual is not None else 0

    @property
    def line_count(self) -> int:
        return self._virtual.line_count if self._virtual is not None else self._static_line_count

    @property
    def units(self) -> tuple[RenderedUnit, ...]:
        if self._virtual is not None:
            return self._virtual.materialized_units()
        return self._static_units

    @property
    def starts(self) -> tuple[int, ...]:
        if self._virtual is not None:
            self._virtual.materialize_all()
            return self._virtual.starts_tuple()
        return self._static_starts

    @property
    def turns(self) -> tuple[TranscriptTurn, ...]:
        if self._virtual is None:
            return self._static_turns
        self._virtual.materialize_all()
        if self._turns_cache is not None and self._turns_cache[0] == self._virtual.version:
            return self._turns_cache[1]
        built: list[TranscriptTurn] = []
        for slot in self._turn_slots:
            unit_start = self._virtual.unit_start(slot.unit_index)
            unit_height = self._virtual.unit_height(slot.unit_index)
            start = unit_start + int(not slot.after_user)
            built.append(TranscriptTurn(slot.message_id, slot.preview, start, unit_start + unit_height - 1))
        result = tuple(built)
        self._turns_cache = (self._virtual.version, result)
        return result

    @property
    def turn_count(self) -> int:
        return len(self._turn_slots) if self._virtual is not None else len(self._static_turns)

    def turn_at(self, row: int) -> int:
        return bisect_right(self.turns, row, key=lambda turn: turn.start) - 1

    def turn_index_at(self, row: int) -> int:
        """O(log T) index of the turn owning `row` without materializing off-screen units."""
        if self._virtual is None:
            return self.turn_at(row)
        if not self._turn_slots or self._virtual.unit_count == 0:
            return -1
        top_unit = self._virtual.unit_index_at(row)
        slot_idx = bisect_right(self._turn_slots, top_unit, key=lambda slot: slot.unit_index) - 1
        if slot_idx < 0:
            return -1
        slot = self._turn_slots[slot_idx]
        if slot.unit_index == top_unit:
            bubble_start = self._virtual.unit_start(slot.unit_index) + int(not slot.after_user)
            if row < bubble_start:
                return slot_idx - 1
        return slot_idx

    def pinned_turn_at(self, top: int) -> tuple[str, int] | None:
        """Return ``(preview, turns_before)`` when the pinned turn bar should display at `top`."""
        if self._virtual is None:
            turns = self._static_turns
            index = self.turn_at(top)
            if index >= 0 and top >= turns[index].end:
                return turns[index].preview, len(turns) - 1 - index
            return None
        if not self._turn_slots or self._virtual.unit_count == 0:
            return None
        slot_idx = self.turn_index_at(top)
        if slot_idx < 0:
            return None
        slot = self._turn_slots[slot_idx]
        top_unit = self._virtual.unit_index_at(top)
        if slot.unit_index < top_unit:
            return slot.preview, len(self._turn_slots) - 1 - slot_idx
        self._virtual.materialize_unit(slot.unit_index)
        unit_start = self._virtual.unit_start(slot.unit_index)
        bubble_end = unit_start + self._virtual.unit_height(slot.unit_index) - 1
        if top >= bubble_end:
            return slot.preview, len(self._turn_slots) - 1 - slot_idx
        return None

    def turn_info(self, index: int) -> tuple[str, int, int]:
        """Return ``(message_id, start_row, end_row)`` for turn `index`, materializing only that unit."""
        if self._virtual is None:
            turn = self._static_turns[index]
            return turn.message_id, turn.start, turn.end
        slot = self._turn_slots[index]
        self._virtual.materialize_unit(slot.unit_index)
        unit_start = self._virtual.unit_start(slot.unit_index)
        start = unit_start + int(not slot.after_user)
        end = unit_start + self._virtual.unit_height(slot.unit_index) - 1
        return slot.message_id, start, end

    def turn_index_by_id(self, message_id: str) -> int | None:
        if self._virtual is None:
            return next((i for i, turn in enumerate(self._static_turns) if turn.message_id == message_id), None)
        return next((i for i, slot in enumerate(self._turn_slots) if slot.message_id == message_id), None)

    def ensure_viewport(
        self,
        anchor: int | None,
        height: int,
        *,
        overscan: int = 20,
        scroll_direction: int = 0,
    ) -> int:
        if self._virtual is None:
            return 0
        return self._virtual.ensure_viewport(
            anchor, height, overscan=overscan, scroll_direction=scroll_direction,
        )

    def capture_anchor(self, row: int) -> UnitAnchor | None:
        if self._virtual is None:
            return None
        return self._virtual.capture_anchor(row)

    def resolve_anchor(self, unit_anchor: UnitAnchor) -> int | None:
        if self._virtual is None:
            return None
        return self._virtual.resolve_anchor(unit_anchor)

    def materialize_all(self) -> None:
        if self._virtual is not None:
            self._virtual.materialize_all()

    def hit_target_at(self, row: int) -> tuple[str, str] | None:
        if self._virtual is None:
            return None
        return self._virtual.hit_target_at(row)

    def get_line(self, index: int) -> StyleAndTextTuples:
        if self._virtual is not None:
            return self._virtual.get_line(index)
        if index < 0 or index >= self._static_line_count:
            raise IndexError(index)
        unit_index = bisect_right(self._static_starts, index) - 1
        return self._static_units[unit_index].get_line(index - self._static_starts[unit_index])


def _render_unit(renderable: Any, width: int) -> RenderedUnit:
    return render_rich_unit(renderable, width)


@dataclass
class TranscriptUnitMemo:
    """The previous structural pass, reused across width changes up to the first mutated block.

    Rebuilding a descriptor per block on every frame allocates enough
    short-lived objects in long sessions to trigger full GC passes.
    """

    settings: tuple[Any, ...] = ()
    header: TranscriptUnit[Any] | None = None
    blocks: list[Any] = field(default_factory=list)
    revisions: list[int] = field(default_factory=list)
    units: list[TranscriptUnit[Any]] = field(default_factory=list)
    # Exclusive end index into ``blocks`` of each unit, ascending.
    ends: list[int] = field(default_factory=list)
    view_revision: int = -1
    collapsed_cards: set[str] = field(default_factory=set)
    card_unit_indices: dict[str, set[int]] = field(default_factory=dict)
    running_unit_indices: list[int] = field(default_factory=list)
    last_spinner_tick: int | None = None
    last_patched_indices: tuple[int, ...] | None = None

    def first_changed(self, blocks: list[Any]) -> int:
        """Index of the first structurally new or mutated block (excludes spinner-only ticks)."""
        limit = min(len(blocks), len(self.blocks))
        prev_blocks = self.blocks
        prev_revs = self.revisions
        for index in range(limit):
            block = blocks[index]
            if (
                block is not prev_blocks[index]
                or getattr(block, "revision", 0) != prev_revs[index]
            ):
                return index
        return limit


def _unit_has_running(unit: RenderUnit[Any]) -> bool:
    owner = unit.owner
    if isinstance(owner, ToolBlock):
        return owner.status == "running"
    if isinstance(owner, tuple):
        return any(isinstance(item, ToolBlock) and item.status == "running" for item in owner)
    return False


def _refresh_toggled_cards(
    memo: TranscriptUnitMemo,
    blocks: list[Any],
    limit_unit: int,
    state: CliState,
    timezone: ZoneInfo,
    limits: UiDisplayLimits,
    *,
    theme: TuiTheme,
    patched_out: list[int] | None = None,
) -> int | None:
    """Rebuild only units whose card disclosure flipped; returns fallback index on boundary drift."""
    toggled = state.collapsed_cards ^ memo.collapsed_cards
    if not toggled:
        return None
    indices = sorted(
        idx
        for card_id in toggled
        for idx in memo.card_unit_indices.get(card_id, ())
        if idx < limit_unit
    )
    for unit_idx in indices:
        start_idx = memo.ends[unit_idx - 1] if unit_idx else 0
        previous = blocks[start_idx - 1] if start_idx else None
        after_user = isinstance(previous, MessageBlock) and previous.kind == "user"
        new_unit, next_idx = _next_unit(
            blocks, start_idx, blocks[start_idx], after_user, state, timezone, limits, theme=theme,
        )
        if next_idx != memo.ends[unit_idx]:
            return unit_idx
        memo.units[unit_idx] = new_unit
        if patched_out is not None:
            patched_out.append(unit_idx)
    return None


def _refresh_running_units(
    memo: TranscriptUnitMemo,
    blocks: list[Any],
    state: CliState,
    timezone: ZoneInfo,
    limits: UiDisplayLimits,
    *,
    theme: TuiTheme,
    patched_out: list[int],
) -> int | None:
    """In-place refresh of units with active running spinners without rebuilding trailing units."""
    for unit_idx in memo.running_unit_indices:
        start_idx = memo.ends[unit_idx - 1] if unit_idx else 0
        previous = blocks[start_idx - 1] if start_idx else None
        after_user = isinstance(previous, MessageBlock) and previous.kind == "user"
        new_unit, next_idx = _next_unit(
            blocks, start_idx, blocks[start_idx], after_user, state, timezone, limits, theme=theme,
        )
        if next_idx != memo.ends[unit_idx]:
            return unit_idx
        memo.units[unit_idx] = new_unit
        patched_out.append(unit_idx)
    return None


def _header_unit(theme: TuiTheme = DEFAULT_THEME) -> TranscriptUnit[Any]:
    return RenderUnit(
        key="header",
        fingerprint=(theme.key,),
        prepare=lambda: Group(*_header(theme=theme)),
        layout=lambda model, _width: model,
        estimated_lines=2,
    )


def transcript_units(
    state: CliState, timezone: ZoneInfo | None = None, width: int = 80,
    *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    memo: TranscriptUnitMemo | None = None,
    theme: TuiTheme = DEFAULT_THEME,
) -> list[TranscriptUnit[Any]]:
    """Structural pass over the timeline. Width-independent and cheap: builds no Rich renderables."""
    del width  # Width is passed at layout time so resizing reuses 100% of unit descriptors.
    timezone = timezone or ZoneInfo(DEFAULT_UI_TIMEZONE)
    # Streaming can create an assistant block before any visible text arrives.
    # An empty Rich Group still occupies a row, adding a second gap above the
    # editor. Keep these placeholders out of the layout until they have content.
    blocks = [
        block for block in state.blocks
        if not (
            isinstance(block, MessageBlock) and block.kind == "assistant"
            and not block.content.strip() and not block.thinking.strip()
        )
    ]
    if memo is None:
        units, _ends = _units_from(blocks, 0, state, timezone, limits, theme=theme)
        return [_header_unit(theme), *units]
    settings = (
        timezone.key, limits, state.thinking_collapsed, state.messages_expanded,
        state.tools_expanded, state.tasks_expanded, state.diffs_expanded, theme.key,
    )
    kept = 0
    memo.last_patched_indices = None
    if memo.settings == settings:
        changed = memo.first_changed(blocks)
        cards_changed = (
            memo.view_revision != state.view_revision
            or memo.collapsed_cards != state.collapsed_cards
        )
        if changed == len(blocks) == len(memo.blocks) and memo.header is not None:
            patched: list[int] = []
            fallback: int | None = None
            if cards_changed:
                fallback = _refresh_toggled_cards(
                    memo, blocks, len(memo.units), state, timezone, limits, theme=theme, patched_out=patched,
                )
            if fallback is None and memo.running_unit_indices:
                current_tick = _spinner_tick()
                if current_tick != memo.last_spinner_tick:
                    fallback = _refresh_running_units(
                        memo, blocks, state, timezone, limits, theme=theme, patched_out=patched,
                    )
                    if fallback is None:
                        memo.last_spinner_tick = current_tick
            if fallback is None:
                if cards_changed:
                    memo.collapsed_cards = set(state.collapsed_cards)
                    memo.view_revision = state.view_revision
                memo.last_patched_indices = tuple(dict.fromkeys(patched))
                return [memo.header, *memo.units]
            kept = fallback
        else:
            # A unit ending right at a changed block may absorb it into its group.
            kept = bisect_left(memo.ends, changed) if changed < len(blocks) else bisect_right(memo.ends, changed)
            if cards_changed and kept > 0:
                fallback = _refresh_toggled_cards(
                    memo, blocks, kept, state, timezone, limits, theme=theme,
                )
                if fallback is not None:
                    kept = min(kept, fallback)
            if memo.running_unit_indices and kept > 0:
                current_tick = _spinner_tick()
                if current_tick != memo.last_spinner_tick:
                    for unit_idx in memo.running_unit_indices:
                        if unit_idx < kept:
                            start_idx = memo.ends[unit_idx - 1] if unit_idx else 0
                            previous = blocks[start_idx - 1] if start_idx else None
                            after_user = isinstance(previous, MessageBlock) and previous.kind == "user"
                            new_unit, next_idx = _next_unit(
                                blocks, start_idx, blocks[start_idx], after_user, state, timezone, limits, theme=theme,
                            )
                            if next_idx != memo.ends[unit_idx]:
                                kept = min(kept, unit_idx)
                                break
                            memo.units[unit_idx] = new_unit
    else:
        memo.settings = settings
        memo.header = None
    if memo.header is None:
        memo.header = _header_unit(theme)
    start = memo.ends[kept - 1] if kept else 0
    units, ends = _units_from(blocks, start, state, timezone, limits, theme=theme)
    if kept == 0:
        memo.card_unit_indices.clear()
        memo.running_unit_indices.clear()
    else:
        for idx in range(kept, len(memo.units)):
            target = memo.units[idx].click_target
            if target is not None and target[0] == "card":
                slots = memo.card_unit_indices.get(target[1])
                if slots is not None:
                    slots.discard(idx)
                    if not slots:
                        del memo.card_unit_indices[target[1]]
        memo.running_unit_indices = [idx for idx in memo.running_unit_indices if idx < kept]
    del memo.units[kept:], memo.ends[kept:]
    for offset, unit in enumerate(units):
        slot = kept + offset
        target = unit.click_target
        if target is not None and target[0] == "card":
            memo.card_unit_indices.setdefault(target[1], set()).add(slot)
        if _unit_has_running(unit):
            memo.running_unit_indices.append(slot)
    memo.units.extend(units)
    memo.ends.extend(ends)
    memo.blocks = blocks
    memo.revisions = [getattr(block, "revision", 0) for block in blocks]
    memo.collapsed_cards = set(state.collapsed_cards)
    memo.view_revision = state.view_revision
    memo.last_spinner_tick = _spinner_tick() if memo.running_unit_indices else None
    return [memo.header, *memo.units]


def _units_from(
    blocks: list[Any], index: int, state: CliState, timezone: ZoneInfo, limits: UiDisplayLimits,
    *, theme: TuiTheme = DEFAULT_THEME,
) -> tuple[list[TranscriptUnit[Any]], list[int]]:
    units: list[TranscriptUnit[Any]] = []
    ends: list[int] = []
    while index < len(blocks):
        block = blocks[index]
        previous = blocks[index - 1] if index else None
        # The user bubble already carries one blank row below it; the next unit
        # drops its own top margin so exactly one blank line separates them.
        after_user = isinstance(previous, MessageBlock) and previous.kind == "user"
        unit, index = _next_unit(blocks, index, block, after_user, state, timezone, limits, theme=theme)
        units.append(unit)
        ends.append(index)
    return units, ends


def _card_id(block: ToolBlock) -> str:
    return f"card:{block.tool_call_id or id(block)}"


def _disclosure_span(disclosure: str, *, theme: TuiTheme = DEFAULT_THEME) -> tuple[str, str]:
    """Global disclosure triangle style: collapsed '▸' uses theme accent (pink), expanded '▾' uses muted gray."""
    if not disclosure:
        return "", ""
    if "▸" in disclosure:
        return disclosure, to_rich_style(theme.palette.accent)
    return disclosure, to_rich_style(theme.tokens.muted_text)


def _single_line_title(title: Text, width: int) -> Text:
    lines = title.split("\n")
    single = lines[0].copy()
    if len(lines) > 1:
        single.append(" …")
    single.truncate(max(1, width - 2), overflow="ellipsis")
    return single


def _card_disclosure(state: CliState, block: ToolBlock) -> tuple[str, bool, tuple[str, str]]:
    card_id = _card_id(block)
    collapsed = card_id in state.collapsed_cards
    return ("▸ " if collapsed else "▾ "), collapsed, ("card", card_id)


def _next_unit(
    blocks: list[Any], index: int, block: Any, after_user: bool,
    state: CliState, timezone: ZoneInfo, limits: UiDisplayLimits,
    *, theme: TuiTheme = DEFAULT_THEME,
) -> tuple[TranscriptUnit[Any], int]:
    """The unit starting at ``index`` and the index just past it."""
    if isinstance(block, MessageBlock):
        return _message_unit(
            block, state.thinking_collapsed, limits, state.messages_expanded, after_user=after_user, theme=theme,
        ), index + 1
    if isinstance(block, TurnSummaryBlock):
        return RenderUnit(
            key=("turn_summary", id(block)),
            fingerprint=(timezone.key, theme.key),
            prepare=lambda block=block: _turn_summary(block, timezone, theme=theme),
            layout=lambda model, _width: model,
            owner=block,
            estimated_lines=1,
        ), index + 1
    if _is_mergeable_create(block):
        group = [block]
        while index + len(group) < len(blocks):
            candidate = blocks[index + len(group)]
            if not _is_mergeable_create(candidate):
                break
            group.append(candidate)
        if len(group) > 1:
            disclosure, collapsed, click_target = _card_disclosure(state, group[0])
            return _file_mutation_group_unit(
                group, state.tools_expanded, limits=limits, after_user=after_user,
                files_full=_files_expanded(state), theme=theme,
                disclosure=disclosure, body_hidden=collapsed, click_target=click_target,
            ), index + len(group)
    if not state.tools_expanded and _is_explore(block):
        group = [block]
        index += 1
        while index < len(blocks):
            next_block = blocks[index]
            if not _is_explore(next_block):
                break
            group.append(next_block)
            index += 1
        disclosure, collapsed, click_target = _card_disclosure(state, group[0])
        return _explore_unit(
            group, limits=limits, after_user=after_user, theme=theme,
            disclosure=disclosure, body_hidden=collapsed, click_target=click_target,
        ), index
    if _is_mergeable_modify(block):
        group = [block]
        while index + len(group) < len(blocks):
            candidate = blocks[index + len(group)]
            if not _is_mergeable_modify(candidate):
                break
            group.append(candidate)
        if len(group) > 1:
            disclosure, collapsed, click_target = _card_disclosure(state, group[0])
            return _file_mutation_group_unit(
                group, state.tools_expanded, limits=limits, after_user=after_user,
                files_full=_files_expanded(state), theme=theme,
                disclosure=disclosure, body_hidden=collapsed, click_target=click_target,
            ), index + len(group)
    if _is_mergeable_overwrite(block):
        group = [block]
        while index + len(group) < len(blocks):
            candidate = blocks[index + len(group)]
            if not _is_mergeable_overwrite(candidate):
                break
            group.append(candidate)
        if len(group) > 1:
            disclosure, collapsed, click_target = _card_disclosure(state, group[0])
            return _file_mutation_group_unit(
                group, state.tools_expanded, limits=limits, after_user=after_user,
                files_full=_files_expanded(state), theme=theme,
                disclosure=disclosure, body_hidden=collapsed, click_target=click_target,
            ), index + len(group)
    disclosure, collapsed, click_target = _card_disclosure(state, block)
    return _tool_unit(
        block, state.tools_expanded, limits=limits, after_user=after_user,
        tasks_expanded=state.tasks_expanded, files_full=_files_expanded(state), theme=theme,
        disclosure=disclosure, body_hidden=collapsed, click_target=click_target,
    ), index + 1


def _files_expanded(state: CliState) -> bool:
    """Ctrl+R and Ctrl+O both reveal every changed line in the existing card."""
    return state.diffs_expanded or state.tools_expanded


def _estimate_message_lines(block: MessageBlock, *, thinking_collapsed: bool, messages_expanded: bool) -> int:
    if block.kind == "user":
        if messages_expanded:
            return max(5, block.content.count("\n") + 5 + len(block.attachments))
        return 5 + len(block.attachments)
    lines = max(2, block.content.count("\n") + 2)
    if block.thinking:
        lines += 4 if thinking_collapsed else max(3, block.thinking.count("\n") + 2)
    return lines


def _message_unit(
    block: MessageBlock, thinking_collapsed: bool, limits: UiDisplayLimits, messages_expanded: bool = False,
    *, after_user: bool = False, theme: TuiTheme = DEFAULT_THEME,
) -> TranscriptUnit[Any]:
    meta = None
    if block.kind == "user" and not block.pending:
        meta = (block.id, _user_preview_text(block), after_user)
    return RenderUnit(
        key=("message", id(block)),
        fingerprint=(
            block.revision, thinking_collapsed, limits,
            messages_expanded if block.kind == "user" else False, after_user, theme.key,
        ),
        prepare=lambda: Group(*_message(
            block, thinking_collapsed, limits=limits, messages_expanded=messages_expanded,
            after_user=after_user, theme=theme,
        )),
        layout=lambda model, _width: model,
        owner=block,
        estimated_lines=_estimate_message_lines(
            block, thinking_collapsed=thinking_collapsed, messages_expanded=messages_expanded,
        ),
        meta=meta,
    )


def _prepare_tool_model(
    block: ToolBlock, *, limits: UiDisplayLimits, full: bool, theme: TuiTheme = DEFAULT_THEME,
) -> tuple[ToolPreview, Any, dict[str, Any] | None]:
    preview = build_tool_preview(block, limits=limits, full=full)
    primary = _mutation_highlighter(preview, theme=theme) if preview.group == "mutation" else None
    section_highlighters: dict[str, Any] | None = None
    mutation = preview.file_mutation
    if mutation is not None and len(mutation.sections) > 1:
        active_code = _code_renderer_for(theme)
        section_highlighters = {
            section.path: active_code.diff_for_path(section.path)
            for section in mutation.sections
        }
    return preview, primary, section_highlighters


def _tool_unit(
    block: ToolBlock, expanded: bool, width: int = 80, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    after_user: bool = False, tasks_expanded: bool = False, files_full: bool = False,
    theme: TuiTheme = DEFAULT_THEME,
    disclosure: str = "", body_hidden: bool = False, click_target: tuple[str, str] | None = None,
) -> TranscriptUnit[Any]:
    del width
    full = expanded or files_full
    return RenderUnit(
        key=("tool", id(block), expanded, tasks_expanded, files_full),
        fingerprint=(
            block.revision, expanded, tasks_expanded, files_full, _live_tick(block),
            limits, after_user, theme.key, disclosure, body_hidden,
        ),
        prepare_fingerprint=(block.revision, expanded, tasks_expanded, files_full, limits, theme.key),
        prepare=lambda: _prepare_tool_model(block, limits=limits, full=full, theme=theme),
        layout=lambda prepared, w: render_tool_preview(
            block, prepared[0], expanded=expanded, width=w, limits=limits,
            after_user=after_user, tasks_expanded=tasks_expanded,
            mutation_highlighter=prepared[1], section_highlighters=prepared[2],
            theme=theme, disclosure=disclosure, body_hidden=body_hidden,
        ),
        owner=block,
        estimated_lines=(1 if after_user else 2) if body_hidden else (4 if not expanded else max(4, min(40, block.output.count("\n") + 3))),
        click_target=click_target,
        click_first_row_only=click_target is not None and not body_hidden,
    )


def _explore_unit(
    blocks: list[ToolBlock], width: int = 80, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    after_user: bool = False, theme: TuiTheme = DEFAULT_THEME,
    disclosure: str = "", body_hidden: bool = False, click_target: tuple[str, str] | None = None,
) -> TranscriptUnit[Any]:
    del width
    members = tuple(blocks)
    tick = next((item for item in (_live_tick(block) for block in members) if item is not None), None)
    revs = tuple(item.revision for item in members)
    return RenderUnit(
        key=("explore", id(members[0])),
        fingerprint=(revs, tick, limits, after_user, theme.key, disclosure, body_hidden),
        prepare_fingerprint=(revs, limits, theme.key),
        prepare=lambda: [build_tool_preview(block, limits=limits) for block in members],
        layout=lambda previews, w: _explore_group(
            members, w, limits=limits, after_user=after_user, previews=previews, theme=theme,
            disclosure=disclosure, body_hidden=body_hidden,
        ),
        owner=members,
        estimated_lines=(1 if after_user else 2) if body_hidden else min(len(members), limits.explore_preview_items) + 4,
        click_target=click_target,
        click_first_row_only=click_target is not None and not body_hidden,
    )


def _is_mergeable_create(block: Any) -> bool:
    return (
        isinstance(block, ToolBlock)
        and block.status == "completed"
        and not block.is_error
        and block.name == "write"
        and isinstance(block.artifact, dict)
        and block.artifact.get("operation") == "create"
    )


def _is_mergeable_modify(block: Any) -> bool:
    return (
        isinstance(block, ToolBlock)
        and block.status == "completed"
        and not block.is_error
        and block.name == "edit"
    )


def _is_mergeable_overwrite(block: Any) -> bool:
    return (
        isinstance(block, ToolBlock)
        and block.status == "completed"
        and not block.is_error
        and block.name == "write"
        and isinstance(block.artifact, dict)
        and block.artifact.get("operation") == "overwrite"
    )


def _created_file_path(block: Any) -> str | None:
    if not _is_mergeable_create(block):
        return None
    mutation = normalize_file_mutation(block)
    return mutation.path if mutation and mutation.operation == "create" else None


def _prepare_file_mutation_group(
    blocks: Sequence[ToolBlock], expanded: bool, *, limits: UiDisplayLimits, files_full: bool,
    theme: TuiTheme = DEFAULT_THEME,
) -> tuple[ToolPreview, Any, dict[str, Any] | None]:
    full = expanded or files_full
    mutations = [item for block in blocks if (item := normalize_file_mutation(block, limits=limits, full=full)) is not None]
    mutation = aggregate_file_mutations(mutations, expanded=full, limits=limits)
    preview = file_tool_preview(mutation)
    primary = _mutation_highlighter(preview, theme=theme)
    active_code = _code_renderer_for(theme)
    section_highlighters = (
        {section.path: active_code.diff_for_path(section.path) for section in mutation.sections}
        if len(mutation.sections) > 1 else None
    )
    return preview, primary, section_highlighters


def _file_mutation_group_unit(
    blocks: list[ToolBlock], expanded: bool, width: int = 80, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    after_user: bool = False, files_full: bool = False, theme: TuiTheme = DEFAULT_THEME,
    disclosure: str = "", body_hidden: bool = False, click_target: tuple[str, str] | None = None,
) -> TranscriptUnit[Any]:
    del width
    members = tuple(blocks)
    revs = tuple(block.revision for block in members)
    member_ids = tuple(id(block) for block in members)
    return RenderUnit(
        key=("file_mutation_group", id(members[0]), expanded, files_full),
        fingerprint=(revs, member_ids, expanded, files_full, limits, after_user, theme.key, disclosure, body_hidden),
        prepare_fingerprint=(revs, member_ids, expanded, files_full, limits, theme.key),
        prepare=lambda: _prepare_file_mutation_group(
            members, expanded, limits=limits, files_full=files_full, theme=theme,
        ),
        layout=lambda prepared, w: render_tool_preview(
            members[-1], prepared[0], expanded=False, width=w, limits=limits, after_user=after_user,
            mutation_highlighter=prepared[1], section_highlighters=prepared[2], theme=theme,
            disclosure=disclosure, body_hidden=body_hidden,
        ),
        owner=members,
        estimated_lines=(1 if after_user else 2) if body_hidden else min(len(members) * (limits.head_lines + 2) + 3, 24),
        click_target=click_target,
        click_first_row_only=click_target is not None and not body_hidden,
    )


def _file_mutation_group(
    blocks: Sequence[ToolBlock], expanded: bool, width: int, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    after_user: bool = False, files_full: bool = False, theme: TuiTheme = DEFAULT_THEME,
) -> Any:
    preview, primary, section_highlighters = _prepare_file_mutation_group(
        blocks, expanded, limits=limits, files_full=files_full, theme=theme,
    )
    return render_tool_preview(
        blocks[-1], preview, expanded=False, width=width, limits=limits, after_user=after_user,
        mutation_highlighter=primary, section_highlighters=section_highlighters, theme=theme,
    )


def _live_tick(block: ToolBlock) -> int | None:
    """Spinner frame for in-flight tools, None once they are frozen."""
    return _spinner_tick() if block.status == "running" else None


class TranscriptRenderer:
    """Per-unit two-stage virtual renderer: frozen history is reused across width changes."""

    def __init__(
        self,
        timezone: ZoneInfo | None = None,
        *,
        limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
        show_header: bool = True,
        theme: TuiTheme = DEFAULT_THEME,
    ) -> None:
        self._show_header = show_header
        self._virtual = VirtualRenderer(
            render_fn=lambda renderable, width: _render_unit(renderable, width),
            post_render=self._attach_user_preview,
        )
        self._units: dict[tuple[bool, bool, bool], TranscriptUnitMemo] = {}
        self._documents: dict[tuple[bool, bool, bool], tuple[tuple[TranscriptUnit[Any], ...], TranscriptDocument]] = {}
        self._width = 0
        self._timezone = timezone or ZoneInfo(DEFAULT_UI_TIMEZONE)
        self._limits = limits
        self._theme = theme

    @property
    def theme(self) -> TuiTheme:
        return self._theme

    def set_theme(self, theme: TuiTheme) -> None:
        """Switch active theme and drop raster caches so only visible viewport units redraw."""
        if theme.key == self._theme.key:
            return
        self._theme = theme
        self._virtual.clear()
        self._units.clear()
        self._documents.clear()

    @staticmethod
    def _attach_user_preview(unit: RenderUnit[Any], rendered: RenderedUnit) -> None:
        if unit.meta is not None:
            rendered.user_preview = unit.meta[1]

    def render_document(self, state: CliState, width: int, *, lazy: bool = False) -> TranscriptDocument:
        if width != self._width:
            # Width changed: preserve unit memos and width-independent prepare models;
            # only drop width-specific document/raster caches (heights stay as estimates).
            self._virtual.set_width(width)
            self._documents.clear()
            self._width = width
        mode = (state.tools_expanded, state.tasks_expanded, state.diffs_expanded)
        memo = self._units.setdefault(mode, TranscriptUnitMemo())
        units = transcript_units(state, self._timezone, width, limits=self._limits, memo=memo, theme=self._theme)
        if not self._show_header:
            units = units[1:]
        # Fast path: in-place patch of only toggled cards or ticking spinners (O(K log N)).
        document_entry = self._documents.get(mode)
        if document_entry is not None and memo.last_patched_indices is not None:
            prev_sig, document = document_entry
            if len(prev_sig) == len(units) and document._virtual is not None:
                if not memo.last_patched_indices:
                    if not lazy:
                        document.materialize_all()
                    return document
                offset = 1 if self._show_header else 0
                doc_indices = tuple(idx + offset for idx in memo.last_patched_indices)
                signature = tuple(units)
                document._virtual.patch_units(doc_indices, signature)
                self._documents[mode] = (signature, document)
                if not lazy:
                    document.materialize_all()
                return document

        signature = tuple(units)
        if document_entry is not None and len(document_entry[0]) == len(signature) and all(
            previous is current for previous, current in zip(document_entry[0], signature)
        ):
            document = document_entry[1]
            if not lazy:
                document.materialize_all()
            return document

        live_ids = {id(block) for block in state.blocks}

        def is_live(key: Any) -> bool:
            return key == "header" or (isinstance(key, tuple) and len(key) > 1 and key[1] in live_ids)

        vdoc = self._virtual.build_document(signature, width, lazy=lazy, is_live=is_live)
        turn_slots = tuple(
            _TurnSlot(index, unit.meta[0], unit.meta[1], unit.meta[2])
            for index, unit in enumerate(signature)
            if unit.meta is not None
        )
        document = TranscriptDocument.from_virtual(vdoc, turn_slots)
        self._documents[mode] = (signature, document)
        return document

    def render(self, state: CliState, width: int) -> tuple[FormattedText, int]:
        document = self.render_document(state, width, lazy=False)
        fragments: StyleAndTextTuples = []
        for index in range(document.line_count):
            if index:
                fragments.append(("", "\n"))
            fragments.extend(document.get_line(index))
        return FormattedText(fragments), document.line_count

    def clear(self) -> None:
        self._virtual.clear()
        self._units.clear()
        self._documents.clear()
        self._width = 0


def render_interaction(controller: Any, width: int, *, theme: TuiTheme = DEFAULT_THEME) -> str:
    if controller is None:
        return ""
    try:
        renderable = controller.render(theme=theme)
    except TypeError:
        renderable = controller.render()
    return _capture(renderable, width)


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
    if isinstance(items[-1], Text) and not items[-1].plain:
        if len(lines) > 1 or (lines and any(text for _, text in lines[0])):
            lines.append([])
    return lines


def _is_blank_str(line: str) -> bool:
    return not line.strip()


def _is_blank_ptk(line: StyleAndTextTuples) -> bool:
    return not any(text.strip() for _, text in line)


def _strip_outer_blank_lines(lines: list[Any], *, is_blank: Callable[[Any], bool] = _is_blank_str) -> list[Any]:
    start = 0
    end = len(lines)
    while start < end and is_blank(lines[start]):
        start += 1
    while end > start and is_blank(lines[end - 1]):
        end -= 1
    return lines[start:end]


def _body_scroll_indicator_label(above: int, below: int) -> str:
    if above > 0 and below > 0:
        return f"↑ {above} above · ↓ {below} below · PgUp/PgDn"
    if below > 0:
        unit = "line" if below == 1 else "lines"
        return f"↓ {below} more {unit} · PgDn"
    unit = "line" if above == 1 else "lines"
    return f"↑ {above} more {unit} above · PgUp"


def _body_scroll_indicator(above: int, below: int, width: int, *, theme: TuiTheme = DEFAULT_THEME) -> str:
    label = _body_scroll_indicator_label(above, below)
    return _capture(Text(label, style=to_rich_style(theme.tokens.muted_text)), width)


def _body_scroll_indicator_ptk(
    above: int, below: int, width: int, *, theme: TuiTheme = DEFAULT_THEME,
) -> StyleAndTextTuples:
    label = _body_scroll_indicator_label(above, below)
    unit = render_rich_unit(Text(label, style=to_rich_style(theme.tokens.muted_text)), width)
    return list(unit.get_line(0))


def _update_body_scroll_state(controller: Any, scroll: int, max_scroll: int, page_size: int) -> None:
    if hasattr(controller, "body_scroll"):
        controller.body_scroll = scroll
    if hasattr(controller, "_body_max_scroll"):
        controller._body_max_scroll = max_scroll
    if hasattr(controller, "_body_page_size"):
        controller._body_page_size = max(1, page_size)


def _slice_scrollable_body(
    controller: Any,
    body_lines: list[Any],
    room: int,
    width: int,
    *,
    theme: TuiTheme = DEFAULT_THEME,
    make_indicator: Callable[[int, int], Any] | None = None,
) -> list[Any]:
    if room <= 0 or not body_lines:
        _update_body_scroll_state(controller, 0, 0, max(1, room))
        return []
    if len(body_lines) <= room:
        _update_body_scroll_state(controller, 0, 0, max(1, room))
        return body_lines
    current_scroll = int(getattr(controller, "body_scroll", 0) or 0)
    if room >= 2:
        visible_rows = room - 1
        max_scroll = max(0, len(body_lines) - visible_rows)
        scroll = max(0, min(current_scroll, max_scroll))
        _update_body_scroll_state(controller, scroll, max_scroll, visible_rows)
        indicator = (
            make_indicator(scroll, max_scroll - scroll)
            if make_indicator is not None
            else _body_scroll_indicator(scroll, max_scroll - scroll, width, theme=theme)
        )
        return [*body_lines[scroll : scroll + visible_rows], indicator]
    max_scroll = max(0, len(body_lines) - 1)
    scroll = max(0, min(current_scroll, max_scroll))
    _update_body_scroll_state(controller, scroll, max_scroll, 1)
    return body_lines[scroll : scroll + 1]


def _layout_interaction_viewport(
    controller: Any,
    width: int,
    height: int,
    offset: int,
    *,
    theme: TuiTheme,
    render_items: Callable[[Sequence[Any]], list[Any]],
    render_option: Callable[[Any], list[Any]],
    render_full: Callable[[], list[Any]],
    is_blank: Callable[[Any], bool],
    empty_line: Any,
    make_indicator: Callable[[int, int], Any],
) -> tuple[list[Any], int]:
    """Shared viewport layout & scrolling engine for both ANSI-string and direct PTK outputs."""
    if controller is None or height <= 0:
        return [], 0
    try:
        header, options, footer = controller.render_sections(theme=theme)
    except TypeError:
        header, options, footer = controller.render_sections()
    title_lines = render_items(header[:1]) if header else []
    body_lines = render_items(header[1:]) if len(header) > 1 else []
    heading = [*title_lines, *body_lines]
    hints = render_items(footer)
    if not options:
        full_lines = render_full()
        if len(full_lines) <= height:
            _update_body_scroll_state(controller, 0, 0, height)
            return full_lines, 0
        pinned_items = [footer[-1]] if footer else []
        extra_footer_items = list(footer[:-1]) if len(footer) > 1 else []
        if getattr(controller, "custom_entry", False) and extra_footer_items:
            while extra_footer_items and isinstance(extra_footer_items[-1], Text) and not extra_footer_items[-1].plain:
                extra_footer_items.pop()
            if extra_footer_items:
                pinned_items.insert(0, extra_footer_items.pop())
        if getattr(controller, "error", "") and extra_footer_items:
            while extra_footer_items and isinstance(extra_footer_items[-1], Text) and not extra_footer_items[-1].plain:
                extra_footer_items.pop()
            if extra_footer_items:
                pinned_items.insert(0, extra_footer_items.pop())
        pinned_hints = render_items(pinned_items)
        hint_budget = max(0, height - (1 if title_lines and height >= 3 else 0) - (1 if height >= 3 else 0))
        if len(pinned_hints) > hint_budget:
            pinned_hints = pinned_hints[-hint_budget:] if hint_budget else []
        title_take = title_lines[: max(1 if title_lines and height >= 2 else 0, height - len(pinned_hints))]
        if len(title_take) + len(pinned_hints) > height:
            title_take = title_take[: max(0, height - len(pinned_hints))]
        scroll_body = _strip_outer_blank_lines(body_lines, is_blank=is_blank)
        notice_lines = _strip_outer_blank_lines(render_items(extra_footer_items), is_blank=is_blank)
        if notice_lines:
            if scroll_body:
                scroll_body = [*scroll_body, empty_line, *notice_lines]
            else:
                scroll_body = notice_lines
        body_room = max(0, height - len(title_take) - len(pinned_hints))
        shown_body = _slice_scrollable_body(
            controller, scroll_body, body_room, width, theme=theme, make_indicator=make_indicator,
        )
        visible = [*title_take, *shown_body, *pinned_hints]
        return visible[:height], 0

    rows = [render_option(option) for option in options]
    option_rows = [line for option in rows for line in option]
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
    list_minimum = min(len(option_rows), max(1, (height - heading_min) // 2))
    total_heading = len(title_lines) + len(body_lines)
    heading_height = min(total_heading, max(heading_min, height - hint_height - list_minimum))
    list_height = max(1, height - hint_height - heading_height)
    selected = min(controller.option_index, len(rows) - 1)
    start = sum(len(option) for option in rows[:selected])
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
        body_room = max(0, heading_height - len(title_take))
        shown_body = _slice_scrollable_body(
            controller, body_lines, body_room, width, theme=theme, make_indicator=make_indicator,
        )
        visible_heading = [*title_take, *shown_body]

    shown_hints = hints[-hint_height:] if hint_height else []
    visible = [*visible_heading, *option_rows[offset : offset + list_height], *shown_hints]
    return visible[:height], offset


def render_interaction_viewport(
    controller: Any, width: int, height: int, offset: int, *, theme: TuiTheme = DEFAULT_THEME,
) -> tuple[str, int]:
    """Keep title, options, and hints visible; scroll overflowing bodies via controller.body_scroll."""
    lines, new_offset = _layout_interaction_viewport(
        controller,
        width,
        height,
        offset,
        theme=theme,
        render_items=lambda items: _capture_renderables(items, width),
        render_option=lambda option: _capture(option, width).splitlines(),
        render_full=lambda: render_interaction(controller, width, theme=theme).splitlines(),
        is_blank=_is_blank_str,
        empty_line="",
        make_indicator=lambda above, below: _body_scroll_indicator(above, below, width, theme=theme),
    )
    return "\n".join(lines), new_offset


def render_interaction_viewport_lines(
    controller: Any, width: int, height: int, offset: int, *, theme: TuiTheme = DEFAULT_THEME,
) -> tuple[list[StyleAndTextTuples], int]:
    """Direct Rich -> prompt_toolkit line renderer for `_InteractionControl` (zero ANSI roundtrip)."""
    def _render_full_ptk() -> list[StyleAndTextTuples]:
        try:
            renderable = controller.render(theme=theme)
        except TypeError:
            renderable = controller.render()
        unit = render_rich_unit(renderable, width)
        return [list(unit.get_line(i)) for i in range(unit.line_count)]

    def _render_option_ptk(option: Any) -> list[StyleAndTextTuples]:
        unit = render_rich_unit(option, width)
        return [list(unit.get_line(i)) for i in range(unit.line_count)]

    return _layout_interaction_viewport(
        controller,
        width,
        height,
        offset,
        theme=theme,
        render_items=lambda items: _render_renderables_ptk(items, width),
        render_option=_render_option_ptk,
        render_full=_render_full_ptk,
        is_blank=_is_blank_ptk,
        empty_line=[],
        make_indicator=lambda above, below: _body_scroll_indicator_ptk(above, below, width, theme=theme),
    )


def _diff_row(
    content: str,
    kind: str,
    width: int,
    *,
    highlighter=None,
    theme: TuiTheme = DEFAULT_THEME,
) -> list[Text]:
    """Wrap a diff line; add/delete highlight from line number through last visible char."""

    available = max(1, width - 1)  # Spare terminal column avoids auto-wrap.
    console = console_for_width(width)
    line_styles = _preview_line_styles(theme)
    if kind not in {"add", "delete"}:
        return list(Text(content, style=line_styles[kind]).wrap(console, available, overflow="fold"))

    t = theme.tokens
    bg = to_rich_color(t.diff_add_bg if kind == "add" else t.diff_delete_bg)
    marker_fg = to_rich_color(t.diff_add_marker if kind == "add" else t.diff_delete_marker)
    line_fg = to_rich_color(t.diff_line_fg)
    trail_bg = to_rich_color(t.diff_trail_bg)
    body_style_str = to_rich_style("", fg=line_fg, bg=bg)
    marker_style_str = to_rich_style("", fg=marker_fg, bg=bg)
    parsed = parse_numbered_change(content) if highlighter is not None else None
    if parsed is None or highlighter is None:
        text = Text(content)
        end = len(content.rstrip())
        matched = re.match(r"^ *([0-9]+)([-+])", content)
        if matched and matched.start(1) < end:
            if body_style_str:
                text.stylize(body_style_str, matched.start(1), end)
            if marker_style_str:
                text.stylize(marker_style_str, matched.start(2), matched.end(2))
        elif end and body_style_str:
            text.stylize(body_style_str, 0, end)
    else:
        indent, number, diff_kind, body = parsed
        mark = "-" if diff_kind == "delete" else "+"
        num_style = Style(color=line_fg or None, bgcolor=bg or None)
        mk_style = Style(color=marker_fg or None, bgcolor=bg or None)
        text = Text()
        text.append(indent)
        text.append(str(number), num_style)
        text.append(mark, mk_style)
        # format_numbered_change: space before body only when body is non-empty.
        if body:
            text.append(" ", num_style)
            styled = highlighter.style_body(diff_kind, number, body)
            if bg:
                styled.stylize(Style(bgcolor=bg), 0, len(styled))
            text.append_text(styled)
    rows = list(text.wrap(console, available, overflow="fold"))
    if trail_bg:
        for row in rows:
            pad = max(0, available - row.cell_len)
            if pad:
                row.append(" " * pad, f"on {trail_bg}")
    return rows


@dataclass(frozen=True)
class _ThinkingDetails:
    """在已扣除缩进的实际宽度内折行，再截取思考正文的末尾显示行。"""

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
        # Fast tail-window wrap: short ASCII lines wrap to exactly 1 row without Text allocation.
        if len(lines) <= self.tail_lines * 2:
            rows = []
            for line in lines:
                rows.extend(Text(line, style=self.body_style).wrap(console, max_w, overflow="fold"))
            hidden = max(0, len(rows) - self.tail_lines)
            tail_rows = rows[-self.tail_lines:]
        else:
            tail_start = max(0, len(lines) - self.tail_lines)
            prefix_rows = 0
            for line in lines[:tail_start]:
                if len(line) <= max_w and line.isascii() and "\t" not in line:
                    prefix_rows += 1
                else:
                    prefix_rows += max(1, len(Text(line).wrap(console, max_w, overflow="fold")))
            tail_wrapped: list[Text] = []
            for line in lines[tail_start:]:
                tail_wrapped.extend(Text(line, style=self.body_style).wrap(console, max_w, overflow="fold"))
            total_rows = prefix_rows + len(tail_wrapped)
            hidden = max(0, total_rows - self.tail_lines)
            tail_rows = tail_wrapped[-self.tail_lines:]
        if hidden:
            yield Text(
                f"… {hidden} earlier thinking lines hidden · Ctrl+T to expand",
                style=self.hint_style, no_wrap=True, overflow="ellipsis",
            )
        for row in tail_rows:
            row.no_wrap = True
            row.overflow = "crop"
            yield row


class _SkillMessageMarkdown(HighlightMarkdown):
    """保留用户正文的 Markdown 格式，在折行前为技能引用添加块样式。"""

    def __init__(
        self,
        text: str,
        labels: tuple[str, ...],
        *,
        renderer: CodeRenderer = code_renderer,
        skill_style: str = "bold #e8f4ff on #254b70",
    ) -> None:
        super().__init__(text, renderer=renderer)
        self._skill_style = skill_style
        self.inlines = self.inlines | {"skill"}
        pattern = re.compile("(" + "|".join(re.escape(label) for label in labels) + ")")

        def style_tokens(tokens):
            styled = []
            for token in tokens:
                if token.children:
                    token.children = style_tokens(token.children)
                if token.type != "text":
                    styled.append(token)
                    continue
                for part in pattern.split(token.content):
                    if not part:
                        continue
                    item = copy(token)
                    item.content = part
                    if part in labels:
                        item.type, item.tag = "skill_inline", "skill"
                    styled.append(item)
            return styled

        self.parsed = style_tokens(self.parsed)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        with console.use_theme(Theme({"markdown.skill": self._skill_style})):
            yield from super().__rich_console__(console, options)


def _user_message_content(text: str, *, theme: TuiTheme = DEFAULT_THEME) -> Markdown:
    displayed, labels = skill_message_display(text)
    active_code = _code_renderer_for(theme)
    if labels:
        skill_style = to_rich_style("", fg=theme.tokens.skill_fg, bg=theme.tokens.skill_bg, bold=True)
        return _SkillMessageMarkdown(displayed, labels, renderer=active_code, skill_style=skill_style)
    return active_code.markdown(text)


@dataclass(frozen=True)
class _UserMessagePreview:
    content: Any
    expanded: bool
    muted_style: str = "dim"

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        rows = console.render_lines(self.content, options.update(overflow="fold", no_wrap=False), pad=False)
        hidden = max(0, len(rows) - 3)
        for row in rows if self.expanded else rows[:3]:
            yield from row
            yield Segment.line()
        if hidden:
            hint = "Ctrl+B to collapse" if self.expanded else f"… Ctrl+B to expand · {hidden} more lines"
            yield Text(hint, style=self.muted_style, no_wrap=True, overflow="ellipsis")


def _queued_messages_renderable(messages: list[str], *, theme: TuiTheme = DEFAULT_THEME) -> Any:
    heading = Text(
        "Messages to be submitted after next tool call (press esc to restore to input, enter twice to interrupt and send immediately)",
        style=to_rich_style(theme.tokens.muted_text),
    )
    rows = [heading]
    for message in messages:
        lines = message.splitlines() or [""]
        rows.append(Text("  ↳ " + lines[0]))
        rows.extend(Text("    " + line) for line in lines[1:])
    return Padding(Group(*rows), (0, 1))


def render_queued_messages(messages: list[str], width: int, *, theme: TuiTheme = DEFAULT_THEME) -> str:
    if not messages:
        return ""
    return _capture(_queued_messages_renderable(messages, theme=theme), width)


def render_queued_messages_unit(messages: list[str], width: int, *, theme: TuiTheme = DEFAULT_THEME) -> RenderedUnit:
    if not messages:
        return RenderedUnit([], 1, ([],))
    return render_rich_unit(_queued_messages_renderable(messages, theme=theme), width)


def _resolve_span_style(span_style: str, theme: TuiTheme) -> str:
    if span_style == "green":
        return to_rich_style(theme.tokens.mcp_connected)
    if span_style == "red":
        return to_rich_style(theme.tokens.mcp_error)
    return span_style


def _message(
    block: MessageBlock, thinking_collapsed: bool, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    *, messages_expanded: bool = False, after_user: bool = False, theme: TuiTheme = DEFAULT_THEME,
) -> list[Any]:
    items: list[Any] = []
    top = 0 if after_user else 1
    t = theme.tokens
    if block.kind == "user":
        bubble_bg = t.user_bubble_pending_bg if block.pending else t.user_bubble_bg
        style = to_rich_style("", fg=t.user_bubble_fg, bg=bubble_bg)
        label = f"⟳ {block.content}" if block.pending else block.content
        message = Table.grid(expand=True, padding=0)
        message.add_column(width=2, no_wrap=True)
        message.add_column(ratio=1)
        message.add_row(
            Text("› "),
            _UserMessagePreview(
                _user_message_content(label, theme=theme),
                messages_expanded,
                muted_style=to_rich_style(t.muted_text),
            ),
        )
        content: list[Any] = [message]
        att_style = to_rich_style(t.user_attachment_fg)
        for index, ref in enumerate(block.attachments, 1):
            content.append(Text(
                f"▣ Image #{index}  {ref.filename} · {_format_bytes(ref.size)}",
                style=att_style,
            ))
        box = Padding(Group(*content), (1, 1, 1, 1), style=style)
        items.append(Padding(box, (top, 0, 1, 0)))
    elif block.kind == "assistant":
        if block.thinking:
            body: list[Any] = [Text("Thinking", style=to_rich_style(t.thinking_title))]
            details = _ThinkingDetails(
                block.thinking,
                thinking_collapsed,
                limits.tail_lines,
                body_style=to_rich_style(t.thinking_body),
                hint_style=to_rich_style(t.thinking_hint),
            )
            body.append(Padding(details, (0, 0, 0, 2)))
            items.append(Padding(Group(*body), (top, 1, 0, 1)))
        if block.content:
            items.append(Padding(
                _code_renderer_for(theme).markdown(block.content),
                (1 if block.thinking else top, 1, 0, 1),
            ))
    elif block.kind == "error":
        items.append(Padding(Text(f"Error: {block.content}", style=to_rich_style(t.error_text)), (top, 1, 0, 1)))
    else:
        body_style = to_rich_style(
            t.system_body if (block.command_title or block.styled_spans or block.status_marker) else t.system_notice
        )
        text = Text(block.content, style=body_style)
        for start, end, span_style in block.styled_spans:
            text.stylize(_resolve_span_style(span_style, theme), start, end)
        if block.status_marker:
            symbol, color = _tool_status_marker(block.status_marker, theme=theme)
            text = Text.assemble((f"{symbol} ", color), text)
        if block.command_title:
            panel = Group(
                Text(block.command_title, style=to_rich_style(t.command_panel_title)),
                Text(""),
                Padding(text, (0, 0, 0, 2)),
            )
            items.append(Padding(panel, (top, 1, 0, 0)))
        else:
            items.append(Padding(text, (top, 1, 0, block.left_padding)))
    return items


def _turn_summary(block: TurnSummaryBlock, timezone: ZoneInfo, *, theme: TuiTheme = DEFAULT_THEME) -> Any:
    elapsed = max(0, int(block.elapsed_seconds))
    hours, remaining = divmod(elapsed, 3600)
    minutes, seconds = divmod(remaining, 60)
    if hours:
        duration = f"{hours}h {minutes}m {seconds}s"
    elif minutes:
        duration = f"{minutes}m {seconds}s"
    else:
        duration = f"{seconds}s"
    finished = block.finished_at.astimezone(timezone).strftime("%H:%M")
    return Padding(
        Text(f"Worked for {duration} · {finished}", style=to_rich_style(theme.tokens.muted_text)),
        (0, 1, 0, 1),
    )


def _header(*, theme: TuiTheme = DEFAULT_THEME) -> list[Any]:
    t = theme.tokens
    muted = to_rich_style(t.muted_text)
    title = Text.assemble(
        ("DeepAgentCLI", to_rich_style(t.header_brand)),
        (f" v{package_version()}", muted),
        ("  terminal coding agent", muted),
    )
    items: list[Any] = [title]
    items.extend([Rule(style=to_rich_style(t.transcript_rule)), Text("")])
    return items


def _is_explore(block: Any) -> TypeGuard[ToolBlock]:
    return isinstance(block, ToolBlock) and tool_group(block.name) == "explore"


def _preview_label(preview: ToolPreview) -> str:
    return preview.title or preview.summary or f"{preview.verb} {preview.target}".strip() or preview.kind


def _explore_group(
    blocks: Sequence[ToolBlock], width: int = 80, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS, after_user: bool = False,
    previews: Sequence[ToolPreview] | None = None, theme: TuiTheme = DEFAULT_THEME,
    disclosure: str = "", body_hidden: bool = False,
) -> Any:
    previews = list(previews) if previews is not None else [build_tool_preview(block, limits=limits) for block in blocks]
    running = any(block.status == "running" for block in blocks)
    waiting = any(block.status == "waiting" for block in blocks)
    interrupted = sum(block.status == "interrupted" for block in blocks)
    suffix = " — waiting for input" if waiting and not running else ""
    failed = [
        (block, preview)
        for block, preview in zip(blocks, previews)
        if block.is_error
    ]
    marker_status = "error" if failed or interrupted else "running" if running else "waiting" if waiting else "completed"
    symbol, color = _tool_status_marker(marker_status, theme=theme)
    muted = to_rich_style(theme.tokens.muted_text)
    branch_style = to_rich_style(theme.tokens.tree_branch)
    count = len(blocks)
    verb = "Exploring" if running else "Explore" if waiting or interrupted or failed else "Explored"
    heading = _styled_action_heading(
        f"{verb} {count} {'item' if count == 1 else 'items'}",
        action_label=verb,
        category="explore",
        theme=theme,
    )
    title = Text.assemble(
        (f"{symbol} ", color),
        *([_disclosure_span(disclosure, theme=theme)] if disclosure else []),
        heading,
        (f" · {len(failed)} failed", muted) if failed else ("", ""),
        (f" · {interrupted} interrupted", muted) if interrupted else ("", ""),
        (suffix, muted),
    )
    title.truncate(max(1, width - 1), overflow="ellipsis")
    if body_hidden:
        return Group(*([] if after_user else [Text("")]), title)
    rows: list[Text] = []
    hidden = count - limits.explore_preview_items
    if hidden > 0:
        row = _tree_branch(f"… {hidden} more", glyph="├", theme=theme)
        row.truncate(max(1, width - 1), overflow="ellipsis")
        rows.append(row)
    shown = previews[-limits.explore_preview_items:]
    for index, preview in enumerate(shown):
        glyph = "└" if index == len(shown) - 1 else "├"
        item_label = _styled_action_heading(
            _preview_label(preview),
            action_label=preview.action_label,
            category=preview.action_category,
            theme=theme,
            operand_style="",
        )
        row = _tree_branch(item_label, glyph=glyph, theme=theme)
        row.truncate(max(1, width - 1), overflow="ellipsis")
        rows.append(row)
    if failed:
        omitted = max(0, len(failed) - limits.explore_failure_items)
        if omitted:
            row = _tree_branch(f"… {omitted} more failed", glyph="├", theme=theme)
            row.truncate(max(1, width - 1), overflow="ellipsis")
            rows.append(row)
        for _block, preview in failed[-limits.explore_failure_items:]:
            reason = preview.detail
            heading_text = preview.title or _preview_label(preview)
            row = Text.assemble(
                (f"  ├ {heading_text}", branch_style),
                (f": {reason}" if reason else "", branch_style),
            )
            row.truncate(max(1, width - 1), overflow="ellipsis")
            rows.append(row)
    hint = Text(f"  {EXPAND_HINT}", style=muted)
    hint.truncate(max(1, width - 1), overflow="ellipsis")
    rows.append(hint)
    # Avoid full-width Padding here: a terminal auto-wrap can leave stale text
    # over the editor when this summary changes.
    return Group(*([] if after_user else [Text("")]), title, *rows)


def _card_output(block: ToolBlock, preview: ToolPreview) -> str:
    """Use sanitized text when the builder set it, including an empty string."""
    if preview.display_output is None:
        return block.output
    return preview.display_output


def _tool(
    block: ToolBlock, expanded: bool, width: int = 80, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
    after_user: bool = False, tasks_expanded: bool = False, files_full: bool = False,
    theme: TuiTheme = DEFAULT_THEME,
) -> Any:
    return render_tool_preview(
        block, build_tool_preview(block, limits=limits, full=expanded or files_full),
        expanded=expanded, width=width, limits=limits,
        after_user=after_user, tasks_expanded=tasks_expanded, theme=theme,
    )


def render_tool_preview(
    block: ToolBlock, preview: ToolPreview, *, expanded: bool, width: int = 80,
    limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS, after_user: bool = False,
    tasks_expanded: bool = False,
    mutation_highlighter: Any = None,
    section_highlighters: dict[str, Any] | None = None,
    theme: TuiTheme = DEFAULT_THEME,
    disclosure: str = "",
    body_hidden: bool = False,
) -> Any:
    """Generic tool card: status, spinner, colors, folding — no tool semantics."""
    if preview.command_execution is not None:
        return _command_card(
            block.output, preview.command_execution, expanded, width,
            limits=limits, after_user=after_user, heading=preview.title,
            action_label=preview.action_label, action_category=preview.action_category,
            theme=theme, disclosure=disclosure, body_hidden=body_hidden,
        )
    if preview.kind == "failure":
        return _failure_card(
            block, preview, expanded, width, after_user=after_user, theme=theme,
            disclosure=disclosure, body_hidden=body_hidden,
        )
    console = console_for_width(width)
    t = theme.tokens
    muted = to_rich_style(t.muted_text)
    error_style = to_rich_style(t.error_text)
    if preview.kind == "task":
        # Same title a nested row uses. Depth only adds the tree prefix.
        title = _subagent_title(
            block.status, preview.target, is_error=block.is_error,
            background=is_background_launch(block.name, block.arguments),
            max_width=max(1, width - 2),
            disclosure=disclosure,
            theme=theme,
        )
    else:
        symbol, color = _tool_status_marker(block.status, block.is_error, theme=theme)
        suffix = "" if preview.omit_status_suffix else _tool_status_suffix(block.status)
        summary = preview.title or f"{preview.verb} {preview.target}".strip()
        styled_summary = _styled_action_heading(
            summary,
            action_label=preview.action_label,
            category=preview.action_category,
            theme=theme,
        )
        title = Text.assemble(
            (f"{symbol} ", color),
            *([_disclosure_span(disclosure, theme=theme)] if disclosure else []),
            styled_summary,
        )
        mutation = preview.file_mutation
        counts = preview.detail if preview.detail.startswith("(+") and preview.detail.endswith(")") else ""
        if mutation is not None and mutation.diff is not None and counts:
            title.append(" (")
            title.append(f"+{mutation.diff.added or 0}", style=to_rich_style(t.diff_add_stat))
            title.append(" ")
            title.append(f"-{mutation.diff.deleted or 0}", style=to_rich_style(t.diff_delete_stat))
            title.append(")")
        elif preview.group == "mutation" and preview.detail:
            title.append(f" {preview.detail}", style=to_rich_style(t.title_operand))
        title.append(suffix, style=muted)
    if body_hidden:
        return Padding(
            Group(_single_line_title(title, width)),
            (0 if after_user else 1, 0, 0, 0),
            expand=False,
        )
    # Same wrap/indent as execute and failure cards: first visual row keeps the
    # status marker; wrapped rows indent under the title text.
    body: list[Any] = list(_wrap_card_line(title, console, width, theme=theme))
    if preview.kind == "task":
        output = block.output.strip()
        if output:
            body.extend(_subagent_result(
                output, console, width, expanded=tasks_expanded, limit=limits.tail_lines,
                error=block.is_error, text_at=2, spine="", theme=theme,
            ))
        body.extend(_subagent_tree(
            block.subtasks, console=console, width=width,
            expanded=tasks_expanded, limit=limits.tail_lines, theme=theme,
        ))
    elif preview.group == "mutation":
        body.extend(_mutation_body(
            preview, width,
            mutation_highlighter=mutation_highlighter,
            section_highlighters=section_highlighters,
            theme=theme,
        ))
    elif preview.lines:
        style = muted if not block.is_error else error_style
        for line in preview.lines:
            body.extend(_wrap_card_line(Text(f"  {line.text}", style=style), console, width, theme=theme))
    elif preview.group == "web" and not expanded and preview.detail:
        body.extend(_wrap_card_line(
            Text(f"  … {preview.detail} · {EXPAND_HINT}", style=muted), console, width, theme=theme,
        ))
    else:
        context = preview.expanded_lines if expanded else preview.collapsed_lines
        for line in context:
            body.extend(_wrap_card_line(Text(f"  {line.text}", style=muted), console, width, theme=theme))
        output = _card_output(block, preview).strip()
        if output:
            error = block.is_error
            syntax = preview.syntax if preview.kind == "read" and not error else None
            body.extend(_output_tail(
                output.splitlines(), console, width,
                expanded=expanded, limit=limits.tail_lines, indent=2,
                style=muted if not error else error_style, earlier=False,
                filename=preview.target if syntax else None,
                language=syntax,
                theme=theme,
                is_error=error,
            ))
    return Padding(Group(*body), (0 if after_user else 1, 0, 0, 0), expand=False)


def _subagent_title(
    status: str,
    description: str,
    *,
    is_error: bool = False,
    background: bool = False,
    max_width: int | None = None,
    disclosure: str = "",
    theme: TuiTheme = DEFAULT_THEME,
) -> Text:
    """The one SubAgent title. Every depth uses it; only the tree prefix changes."""
    description = " ".join(str(description or "").split()) or "Delegated task"
    failed = status not in {"cancelled", "interrupted", "waiting", "unconfirmed"} and (
        is_error or status in {"failed", "error"}
    )
    symbol, color = _tool_status_marker("error" if failed else status, failed, theme=theme)
    marker = f"{symbol} "
    label = "Running SubAgent" if status == "running" else "SubAgent"
    prefix = f"{label} · "
    bg_suffix = " · background" if background else ""
    status_suffix = _tool_status_suffix(status, failed=failed)
    if max_width is not None:
        fixed_width = (
            get_cwidth(marker)
            + get_cwidth(disclosure)
            + get_cwidth(prefix)
            + get_cwidth(bg_suffix)
            + get_cwidth(status_suffix)
        )
        desc_budget = max_width - fixed_width
        if desc_budget > 0:
            description = _truncate_cells(description, desc_budget)
            summary = f"{prefix}{description}{bg_suffix}"
        else:
            summary_budget = max(0, max_width - get_cwidth(marker) - get_cwidth(disclosure) - get_cwidth(status_suffix))
            summary = _truncate_cells(f"{label}{bg_suffix}", summary_budget)
    else:
        summary = f"{prefix}{description}{bg_suffix}"
    styled_summary = _styled_action_heading(
        summary,
        action_label=label,
        category="error" if failed else "agent",
        theme=theme,
    )
    title = Text.assemble(
        (marker, color),
        *([_disclosure_span(disclosure, theme=theme)] if disclosure else []),
        styled_summary,
    )
    if max_width is not None and get_cwidth(title.plain) + get_cwidth(status_suffix) > max_width:
        status_suffix = _truncate_cells(status_suffix, max(0, max_width - get_cwidth(title.plain)))
    title.append(status_suffix, style=to_rich_style(theme.tokens.muted_text))
    return title


def _subagent_result(
    text: str, console: Console, width: int, *, expanded: bool, limit: int,
    error: bool, text_at: int, spine: str, theme: TuiTheme = DEFAULT_THEME,
) -> list[Text]:
    """Fold one task's own result the way other tool output folds, under its title."""
    muted = to_rich_style(theme.tokens.muted_text)
    style = to_rich_style(theme.tokens.error_text) if error else muted
    rows: list[Text] = []
    for line in text.splitlines() or [""]:
        rows.extend(_framed(Text(line, style=style), spine=spine, column=text_at, console=console, width=width, theme=theme))
    hidden = max(0, len(rows) - limit)
    notice = _framed(
        Text(hidden_output_notice(hidden, hint=TASK_EXPAND_HINT), style=muted),
        spine=spine, column=text_at, console=console, width=width, theme=theme,
    )
    return _fold_output_rows(rows, notice, expanded=expanded, limit=limit)


def _subagent_tree(
    nodes: Sequence[SubtaskView], *, console: Console, width: int, expanded: bool, limit: int, pad: str = "",
    theme: TuiTheme = DEFAULT_THEME,
) -> list[Text]:
    """Nest the same SubAgent title and result. `pad` is only the ancestor spine."""
    lines: list[Text] = []
    last = len(nodes) - 1
    branch_style = to_rich_style(theme.tokens.tree_branch)
    for index, node in enumerate(nodes):
        last_sibling = index == last
        branch, spine, text_at = _tree_frame(last=last_sibling, pad=pad)
        failed = node.status in {"failed", "error"}
        title = Text.assemble(
            (branch, branch_style),
            _subagent_title(
                node.status, node.description, is_error=failed,
                max_width=max(1, width - 2 - get_cwidth(branch)),
                theme=theme,
            ),
        )
        lines.extend(_wrap_card_line(title, console, width, indent=text_at, spine=spine, theme=theme))
        body = (node.result or node.reason).strip()
        if body:
            lines.extend(_subagent_result(
                body, console, width, expanded=expanded, limit=limit,
                error=failed, text_at=text_at, spine=spine, theme=theme,
            ))
        if node.children:
            lines.extend(_subagent_tree(
                node.children, console=console, width=width, expanded=expanded, limit=limit,
                pad=_tree_child_pad(pad, last=last_sibling), theme=theme,
            ))
    return lines


def _command_card(
    output: str, preview: CommandExecutionPreview, expanded: bool, width: int, *,
    limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS, after_user: bool = False,
    heading: str = "", action_label: str = "", action_category: ActionCategory = "command",
    theme: TuiTheme = DEFAULT_THEME,
    disclosure: str = "", body_hidden: bool = False,
) -> Any:
    """Render the current output snapshot; every delta rebuilds this card."""
    status = preview.status
    suffix = _tool_status_suffix(status, cancelled=False)
    marker_status = {
        "running": "running", "waiting": "waiting", "succeeded": "completed",
    }.get(status, "error")
    symbol, color = _tool_status_marker(marker_status, theme=theme)
    muted = to_rich_style(theme.tokens.muted_text)
    heading = heading or preview.command
    styled_heading = _styled_action_heading(
        heading,
        action_label=action_label,
        category=action_category,
        theme=theme,
    )
    title = Text.assemble(
        (f"{symbol} ", color),
        *([_disclosure_span(disclosure, theme=theme)] if disclosure else []),
        styled_heading,
        (suffix, muted),
    )
    console = console_for_width(width)
    if body_hidden:
        return Padding(
            Group(_single_line_title(title, width)),
            (0 if after_user else 1, 0, 0, 0),
            expand=False,
        )
    body: list[Any] = []
    command_lines = _wrap_card_line(title, console, width, theme=theme)
    if not expanded and len(command_lines) > limits.head_lines:
        hidden = len(command_lines) - limits.head_lines
        body.extend(command_lines[:limits.head_lines])
        notice = Text(f"  … {hidden} more command lines hidden · {EXPAND_HINT}{suffix}", style=muted)
        body.extend(_wrap_card_line(notice, console, width, theme=theme))
    else:
        body.extend(command_lines)

    display_output = output
    if preview.truncated:
        # The executor embeds a saved-log footer in its returned text. It is
        # still kept in ToolBlock.output, but the card displays one normalized
        # notice with the agent-visible path after the live output.
        display_output = re.sub(
            r"(?:\n\n|^)\[Output truncated(?::|\.)[^\]]*\]",
            "", display_output, count=1, flags=re.DOTALL,
        )
        display_output = display_output.removesuffix("\n\n[output truncated]")
    if status == "failed" and preview.exit_code is not None:
        footer = f"Exit code: {preview.exit_code}"
        display_output = "" if display_output == footer else display_output.removesuffix(f"\n\n{footer}")
    elif status == "cancelled":
        footer = "Cancelled by user."
        display_output = "" if display_output == footer else display_output.removesuffix(f"\n\n{footer}")
    elif status == "timeout":
        display_output = re.sub(
            r"(?:\n\n|^)Error: Command timed out after [0-9.]+ seconds\.$",
            "", display_output,
        )
    lines = display_output.strip().splitlines()
    if not lines and status not in {"running", "waiting", "interrupted"}:
        lines = ["(no output)"]
    if lines:
        body.extend(_wrap_card_line(_tree_branch("output", theme=theme), console, width, theme=theme))
    body.extend(_output_tail(lines, console, width, expanded=expanded, limit=limits.tail_lines, style=muted, theme=theme))

    if preview.truncated:
        if preview.log_error:
            notice = f"Full output could not be saved: {preview.log_error}"
        elif preview.log_path:
            notice = f"Output truncated · full output: {preview.log_path}"
        else:
            notice = "Output truncated"
        body.extend(_wrap_card_line(Text(f"  {notice}", style=muted), console, width, theme=theme))
    return Padding(Group(*body), (0 if after_user else 1, 0, 0, 0), expand=False)


def _mutation_highlighter(preview: ToolPreview, *, theme: TuiTheme = DEFAULT_THEME):
    """Body highlighter: the parsed snippet when present, otherwise the path rules."""
    active_code = _code_renderer_for(theme)
    mutation = preview.file_mutation
    if mutation is not None and mutation.diff is not None and mutation.diff.full_diff:
        return active_code.diff_from_unified(
            mutation.diff.full_diff, path=mutation.diff.path, language=preview.syntax,
        )
    path = mutation.path if mutation is not None else preview.target
    return active_code.diff_for_path(path, language=preview.syntax)


def _section_has_counts(operation: str, section: Any) -> bool:
    if not section.has_diff:
        return False
    if operation == "create" and section.added == 0 and section.deleted == 0:
        return False
    return operation in {"create", "modify", "overwrite"}


def _diff_frame(*, last: bool) -> tuple[str, str, int, int]:
    """One diff sibling: title branch, spine, title column, number-slot column.

    The number slot from ``format_numbered_change`` ends on the title text
    column, so a 1-digit number's digit sits there. Its first column is also
    where a body row starts, which lets a single-path card put ``└`` in the
    glyph column instead of padding ahead of the number.
    """
    branch, spine, text_at = _tree_frame(last=last)
    return branch, spine, text_at, max(0, text_at - (NUMBER_GUTTER - 1))


def _mutation_tree(
    preview: ToolPreview, width: int, *,
    mutation_highlighter: Any = None,
    section_highlighters: dict[str, Any] | None = None,
    theme: TuiTheme = DEFAULT_THEME,
) -> list[Any]:
    """Create/Edit/Overwrite tree. One path starts at └; more use ├ / │ / └."""
    mutation = preview.file_mutation
    if mutation is None:
        return []
    console = console_for_width(width)
    body: list[Any] = []
    sections = mutation.sections
    single = len(sections) == 1
    primary = mutation_highlighter if mutation_highlighter is not None else _mutation_highlighter(preview, theme=theme)
    active_code = _code_renderer_for(theme)
    line_styles = _preview_line_styles(theme)
    branch_style = to_rich_style(theme.tokens.tree_branch)
    add_stat_style = to_rich_style(theme.tokens.diff_add_stat)
    del_stat_style = to_rich_style(theme.tokens.diff_delete_stat)
    last = len(sections) - 1

    for index, section in enumerate(sections):
        branch, spine, text_at, column = _diff_frame(last=index == last)
        # The card title already names a single path, so that body opens on the
        # glyph row; multi-path cards name every path before its rows.
        if not single:
            label = Text(section.path)
            if _section_has_counts(mutation.operation, section):
                label.append(" (")
                label.append(f"+{section.added}", style=add_stat_style)
                label.append(" ")
                label.append(f"-{section.deleted}", style=del_stat_style)
                label.append(")")
            title = Text.assemble((branch, branch_style), label)
            body.extend(_wrap_card_line(title, console, width, indent=text_at, spine=spine, theme=theme))
        if single:
            highlighter = primary
        elif section_highlighters is not None and section.path in section_highlighters:
            highlighter = section_highlighters[section.path]
        else:
            highlighter = active_code.diff_for_path(section.path)
        content_width = max(2, width - column)
        rows: list[Text] = []
        for line in section.lines:
            if line.style in {"add", "delete"}:
                rows.extend(
                    _frame_text(row, spine=spine, column=column, theme=theme)
                    for row in _diff_row(line.text, line.style, content_width, highlighter=highlighter, theme=theme)
                )
            elif line.text:
                rows.extend(_framed(
                    Text(line.text, style=line_styles[line.style]),
                    spine=spine, column=column, console=console, width=width, theme=theme,
                ))
        if single and rows:
            # Same glyph column, same number slot: swap the blank gutter prefix
            # for └ without adding padding.
            rows[0] = Text.assemble((branch[:column], branch_style), rows[0][column:])
        body.extend(rows)

    for line in mutation.footer:
        if not line.text:
            body.append(Text(""))
            continue
        body.extend(_wrap_card_line(
            Text(f"  {line.text}", style=line_styles[line.style]), console, width, theme=theme,
        ))
    return body


def _mutation_body(
    preview: ToolPreview, width: int = 80, *,
    mutation_highlighter: Any = None,
    section_highlighters: dict[str, Any] | None = None,
    theme: TuiTheme = DEFAULT_THEME,
) -> list[Any]:
    mutation = preview.file_mutation
    if mutation is not None and mutation.sections:
        return _mutation_tree(
            preview, width,
            mutation_highlighter=mutation_highlighter,
            section_highlighters=section_highlighters,
            theme=theme,
        )
    body: list[Any] = []
    console = console_for_width(width)
    line_styles = _preview_line_styles(theme)
    primary = mutation_highlighter if mutation_highlighter is not None else _mutation_highlighter(preview, theme=theme)
    for line in preview.lines:
        if not line.text:
            body.append(Text(""))
        elif line.style in {"add", "delete"}:
            body.extend(_diff_row(f"  {line.text}", line.style, width, highlighter=primary, theme=theme))
        else:
            text = Text(f"  {line.text}", style=line_styles[line.style])
            body.extend(text.wrap(console, max(1, width - 2), overflow="fold"))
    return body


def _failure_card(
    block: ToolBlock, preview: ToolPreview, expanded: bool, width: int, *,
    after_user: bool = False, theme: TuiTheme = DEFAULT_THEME,
    disclosure: str = "", body_hidden: bool = False,
) -> Any:
    symbol, color = _tool_status_marker("error", theme=theme)
    muted = to_rich_style(theme.tokens.muted_text)
    heading = preview.title or preview.target
    styled_heading = _styled_action_heading(
        heading,
        action_label=preview.action_label,
        category="error",
        theme=theme,
    )
    title = Text.assemble(
        (f"{symbol} ", color),
        *([_disclosure_span(disclosure, theme=theme)] if disclosure else []),
        styled_heading,
    )
    console = console_for_width(width)
    body: list[Any] = [] if after_user else [Text("")]
    if body_hidden:
        body.append(_single_line_title(title, width))
        return Group(*body)
    body.extend(_wrap_card_line(title, console, width, theme=theme))
    if expanded:
        lines = _card_output(block, preview).strip().splitlines()
    else:
        lines = [line.text for line in preview.lines]
    if lines:
        body.extend(_wrap_card_line(_tree_branch("output", theme=theme), console, width, theme=theme))
        for line in lines:
            body.extend(_wrap_card_line(Text(f"    {line}", style=muted), console, width, indent=4, theme=theme))
    return Group(*body)


def _wrapped_line_count(line: str, console: Console, inner_width: int) -> int:
    """Exact wrapped row count matching Text.wrap(console, inner_width, overflow='fold') in O(1) for short ASCII."""
    if not line:
        return 1
    if len(line) <= inner_width and line.isascii() and "\t" not in line:
        return 1
    return max(1, len(Text(line).wrap(console, inner_width, overflow="fold")))


def _output_tail(
    lines: list[str], console: Console, width: int, *, expanded: bool, limit: int,
    indent: int = 4, style: str = "dim", earlier: bool = True,
    filename: str | None = None, language: str | None = None,
    theme: TuiTheme = DEFAULT_THEME, is_error: bool = False,
) -> list[Text]:
    """Apply the output budget after terminal wrapping, preserving exact hidden counts in O(limit) highlight time."""
    active_code = _code_renderer_for(theme)
    use_syntax = language is not None or (
        filename is not None and active_code.syntax_for_path(filename) is not None
    )
    syntax_active = use_syntax and not is_error and style != "red"
    available = max(1, width - 2)
    eff_indent = min(max(0, indent), available - 1)
    inner_width = max(1, available - eff_indent)

    # Collapsed fast path: only highlight & wrap the trailing window (last `limit` lines);
    # count hidden prefix rows in O(1) per short ASCII line without Pygments or Text objects.
    if not expanded and limit > 0 and len(lines) > limit:
        tail_start = len(lines) - limit
        prefix_rows = 0
        for line in lines[:tail_start]:
            prefix_rows += _wrapped_line_count(line, console, inner_width)
        tail_source = lines[tail_start:]
        if syntax_active:
            # Include up to 24 context lines so multiline strings/comments lex identically.
            ctx_start = max(0, tail_start - 24)
            ctx_blob = "\n".join(lines[ctx_start:])
            highlighted = active_code.render_code(ctx_blob, filename=filename, language=language)
            styled_all = list(highlighted.split("\n"))
            need = len(lines) - ctx_start
            while len(styled_all) < need:
                styled_all.append(Text())
            styled_tail = styled_all[tail_start - ctx_start : need]
            tail_rows: list[Text] = []
            for styled in styled_tail:
                row_text = Text(f"{' ' * indent}")
                row_text.append_text(styled)
                tail_rows.extend(_wrap_card_line(row_text, console, width, indent=indent, theme=theme))
        else:
            tail_rows = [
                row for line in tail_source
                for row in _wrap_card_line(Text(f"{' ' * indent}{line}", style=style), console, width, indent=indent, theme=theme)
            ]
        total_rows = prefix_rows + len(tail_rows)
        hidden = total_rows - limit
        notice = _wrap_card_line(
            Text(f"{' ' * indent}{hidden_output_notice(hidden, earlier=earlier)}", style=style),
            console, width, indent=indent, theme=theme,
        )
        return [*notice, *tail_rows[-limit:]]

    if syntax_active:
        blob = "\n".join(lines)
        highlighted = active_code.render_code(blob, filename=filename, language=language)
        styled_lines = list(highlighted.split("\n"))
        while len(styled_lines) < len(lines):
            styled_lines.append(Text())
        rows: list[Text] = []
        for styled in styled_lines[:len(lines)]:
            line = Text(f"{' ' * indent}")
            line.append_text(styled)
            rows.extend(_wrap_card_line(line, console, width, indent=indent, theme=theme))
    else:
        rows = [
            row for line in lines
            for row in _wrap_card_line(Text(f"{' ' * indent}{line}", style=style), console, width, indent=indent, theme=theme)
        ]
    return _fold_output_rows(
        rows,
        _wrap_card_line(
            Text(f"{' ' * indent}{hidden_output_notice(len(rows) - limit, earlier=earlier)}", style=style),
            console, width, indent=indent, theme=theme,
        ),
        expanded=expanded, limit=limit,
    )


def _fold_output_rows(rows: list[Text], notice: list[Text], *, expanded: bool, limit: int) -> list[Text]:
    """Hint, then the last `limit` wrapped rows. Short and expanded text is unchanged."""
    if expanded or len(rows) <= limit:
        return rows
    return [*notice, *rows[-limit:]]


def _wrap_card_line(
    line: Text, console: Console, width: int, *, indent: int = 2, spine: str = "",
    theme: TuiTheme = DEFAULT_THEME,
) -> list[Text]:
    """Keep the first prefix and indent continuations within the terminal margin.

    Every card and nested row uses this. `spine` keeps `│` in the branch column
    on continuations; without it, continuations indent under the title text.
    """
    available = max(1, width - 2)
    indent = min(max(0, indent), available - 1)
    prefix, content = line[:indent], line[indent:]
    wrapped = list(content.wrap(console, max(1, available - indent), overflow="fold")) or [Text("")]
    gap = " " * max(0, indent - len(spine))
    branch_style = to_rich_style(theme.tokens.tree_branch)
    rows: list[Text] = []
    for index, part in enumerate(wrapped):
        if index == 0:
            rows.append(Text.assemble(prefix, part))
        elif spine:
            rows.append(Text.assemble(Text(spine, style=branch_style), Text(gap), part))
        else:
            rows.append(Text.assemble(Text(" " * indent, style=line.style), part))
    return rows


_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def _tool_status_suffix(status: str, *, failed: bool = False, cancelled: bool = True) -> str:
    """Status words after a tool or SubAgent title."""
    if status == "waiting":
        return " — waiting for input"
    if status == "interrupted":
        return " — interrupted (completion unconfirmed)"
    if status == "unconfirmed":
        return " — completion unconfirmed"
    if cancelled and status == "cancelled":
        return " — cancelled"
    if failed:
        return " — failed"
    return ""


def _tool_status_marker(status: str, is_error: bool = False, *, theme: TuiTheme = DEFAULT_THEME) -> tuple[str, str]:
    """Shared status icon and color for tool cards and grouped tools."""
    dot = "•"
    t = theme.tokens
    if status == "running":
        return _spinner(), to_rich_style(t.status_running)
    if status == "waiting":
        return dot, to_rich_style(t.status_waiting)
    if status in {"error", "interrupted", "cancelled", "unconfirmed"} or is_error:
        return dot, to_rich_style(t.status_error)
    return dot, to_rich_style(t.status_completed)


def _spinner_tick() -> int:
    return int(time.monotonic() * 10) % len(_SPINNER_FRAMES)


def spinner_frame(now: float | None = None) -> str:
    """The braille frame shared by tool cards and the status line."""
    tick = _spinner_tick() if now is None else int(now * 10) % len(_SPINNER_FRAMES)
    return _SPINNER_FRAMES[tick]


def _spinner() -> str:
    return spinner_frame()


def _format_bytes(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MiB"
    if size >= 1024:
        return f"{size / 1024:.0f} KiB"
    return f"{size} B"


def _capture(renderable: Any, width: int) -> str:
    return capture_rich_ansi(renderable, width)
