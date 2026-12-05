"""Reusable, style-agnostic TUI rendering, virtualization, and resize primitives.

This module intentionally has zero dependencies on domain state, tool semantics,
or specific card styles so any scrollable Rich/prompt_toolkit pane (main
transcript, Companion chat, interaction panels, or future views) can reuse it:

1. RichFragmentRenderer (`console_for_width`, `rich_style_to_ptk`, `render_rich_unit`):
   Converts Rich renderables directly from `Segment`s into `prompt_toolkit`
   fragments without an ANSI string encode -> char-by-char parse -> split round-trip.
2. VirtualRenderer / VirtualDocument (`RenderUnit`, `UnitAnchor`):
   Two-stage unit pipeline (`prepare` cached across width changes, `layout`
   rasterized lazily only for visible viewport rows) backed by a Fenwick tree
   for O(log N) prefix sums and zero-jump scroll refinement.
3. CoalescedApplication:
   `prompt_toolkit.Application` subclass that coalesces `SIGWINCH` bursts,
   eliminates full-screen erase flicker, exposes `is_resizing` for downstream
   consumers, and gates auto-refresh ticks when idle.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from io import StringIO
from time import monotonic
from typing import Any, Generic, TypeVar

from prompt_toolkit import ANSI, Application
from prompt_toolkit.data_structures import Point
from prompt_toolkit.formatted_text import StyleAndTextTuples, to_formatted_text
from prompt_toolkit.formatted_text.ansi import _256_colors
from prompt_toolkit.formatted_text.utils import split_lines
from rich.color import Color, ColorType
from rich.console import Console
from rich.segment import Segment
from rich.style import Style

ModelT = TypeVar("ModelT")


# ---------------------------------------------------------------------------
# 1. Direct Rich Segment -> prompt_toolkit Fragment renderer
# ---------------------------------------------------------------------------

_STANDARD_PTK_COLORS: dict[int, str] = {
    0: "ansiblack",
    1: "ansired",
    2: "ansigreen",
    3: "ansiyellow",
    4: "ansiblue",
    5: "ansimagenta",
    6: "ansicyan",
    7: "ansigray",
    8: "ansibrightblack",
    9: "ansibrightred",
    10: "ansibrightgreen",
    11: "ansibrightyellow",
    12: "ansibrightblue",
    13: "ansibrightmagenta",
    14: "ansibrightcyan",
    15: "ansiwhite",
}

_CONSOLE_CACHE_LIMIT = 32
_CONSOLE_CACHE: OrderedDict[int, Console] = OrderedDict()

_STYLE_CACHE_LIMIT = 4096
_STYLE_CACHE: dict[Style, str] = {}


def console_for_width(width: int) -> Console:
    """Return a reusable, stateless truecolor Rich Console configured for `width`."""
    clamped = max(20, int(width))
    console = _CONSOLE_CACHE.get(clamped)
    if console is not None:
        _CONSOLE_CACHE.move_to_end(clamped)
        return console
    console = Console(
        force_terminal=True,
        color_system="truecolor",
        # Preserve semantic diff and status styling regardless of shell NO_COLOR.
        no_color=False,
        width=clamped,
        # Rich ignores an explicit width on TERM=dumb/unknown unless height is set.
        height=25,
    )
    _CONSOLE_CACHE[clamped] = console
    while len(_CONSOLE_CACHE) > _CONSOLE_CACHE_LIMIT:
        _CONSOLE_CACHE.popitem(last=False)
    return console


def _color_to_ptk(color: Color | None) -> str | None:
    if color is None or color.is_default:
        return None
    ctype = color.type
    if ctype is ColorType.STANDARD:
        return _STANDARD_PTK_COLORS.get(color.number) if color.number is not None else None
    if ctype is ColorType.EIGHT_BIT:
        return _256_colors.get(color.number) if color.number is not None else None
    if ctype is ColorType.TRUECOLOR and color.triplet is not None:
        t = color.triplet
        return f"#{t.red:02x}{t.green:02x}{t.blue:02x}"
    return None


def rich_style_to_ptk(style: Style | None) -> str:
    """Convert a Rich Style to the exact prompt_toolkit style string ANSI() produces."""
    if style is None:
        return ""
    cached = _STYLE_CACHE.get(style)
    if cached is not None:
        return cached
    parts: list[str] = []
    fg = _color_to_ptk(style.color)
    if fg:
        parts.append(fg)
    bg = _color_to_ptk(style.bgcolor)
    if bg:
        parts.append("bg:" + bg)
    if style.bold:
        parts.append("bold")
    if style.dim:
        parts.append("dim")
    if style.underline:
        parts.append("underline")
    if style.strike:
        parts.append("strike")
    if style.italic:
        parts.append("italic")
    if style.blink:
        parts.append("blink")
    if style.reverse:
        parts.append("reverse")
    if style.conceal:
        parts.append("hidden")
    result = " ".join(parts)
    if len(_STYLE_CACHE) >= _STYLE_CACHE_LIMIT:
        _STYLE_CACHE.clear()
    _STYLE_CACHE[style] = result
    return result


@dataclass
class RenderedUnit:
    fragments: StyleAndTextTuples
    line_count: int
    _lines: tuple[StyleAndTextTuples, ...] | None = None
    user_preview: str = ""

    def get_line(self, index: int) -> StyleAndTextTuples:
        if self._lines is None:
            self._lines = tuple(list(line) for line in split_lines(self.fragments))
        return self._lines[index]


def capture_rich_ansi(renderable: Any, width: int) -> str:
    """Render a Rich renderable to an ANSI string at `width` (for export/fallback)."""
    stream = StringIO()
    # No soft_wrap: Rich must word-wrap at exactly `width` so one emitted line is
    # one screen row.
    console = Console(
        file=stream,
        force_terminal=True,
        color_system="truecolor",
        no_color=False,
        width=max(20, int(width)),
        height=25,
    )
    console.print(renderable)
    text = stream.getvalue().rstrip("\n")
    # Rich measures U+26A0 + VS16 as two cells while prompt_toolkit's per-codepoint
    # Screen width treats the pair as one. Normalize this display glyph only.
    return text.replace("\u26a0\ufe0f", "\u26a0")


def rendered_unit_from_ansi(text: str) -> RenderedUnit:
    """Build a unit whose line_count matches prompt_toolkit's ANSI split.

    ``text.count("\\n") + 1`` can disagree with ``split_lines(ANSI(text))`` when a
    newline lands inside a CSI sequence (incomplete codes, or Rich wrapping a
    literal escape mid-sequence). The transcript control then asks for a row the
    unit does not have and redraw crashes with ``tuple index out of range``.
    """
    fragments = to_formatted_text(ANSI(text))
    lines = tuple(list(line) for line in split_lines(fragments))
    return RenderedUnit(fragments, len(lines), lines)


def render_rich_unit(renderable: Any, width: int) -> RenderedUnit:
    """Render a Rich renderable directly to cached prompt_toolkit lines.

    Matches ``rendered_unit_from_ansi(capture_rich_ansi(renderable, width))``
    character-for-character and style-for-style, while skipping ANSI string
    encoding and char-by-char coroutine parsing. Automatically falls back to
    the ANSI path if a segment contains literal escape codes.
    """
    console = console_for_width(width)
    segments = list(console.render(renderable, console.options))
    for seg in segments:
        if seg.control:
            continue
        text = seg.text
        if "\x1b" in text or "\x9b" in text or "\x01" in text:
            return rendered_unit_from_ansi(capture_rich_ansi(renderable, width))

    raw_lines = list(Segment.split_lines(segments))
    # Match capture_rich_ansi's `.rstrip("\n")`: drop trailing zero-text lines
    # while keeping at least one line (even for an empty renderable).
    while len(raw_lines) > 1 and not any(seg.text for seg in raw_lines[-1] if not seg.control):
        raw_lines.pop()

    ptk_lines: list[StyleAndTextTuples] = []
    for raw_line in raw_lines:
        row: StyleAndTextTuples = []
        last_style: str | None = None
        last_text = ""
        for seg in raw_line:
            if seg.control or not seg.text:
                continue
            text = seg.text
            if "\u26a0\ufe0f" in text:
                text = text.replace("\u26a0\ufe0f", "\u26a0")
            style = rich_style_to_ptk(seg.style)
            if last_style is None:
                last_style = style
                last_text = text
            elif style == last_style:
                last_text += text
            else:
                row.append((last_style, last_text))
                last_style = style
                last_text = text
        if last_style is not None:
            row.append((last_style, last_text))
        ptk_lines.append(row)

    if not ptk_lines:
        ptk_lines.append([])
    lines_tuple = tuple(ptk_lines)
    return RenderedUnit([], len(lines_tuple), lines_tuple)


# ---------------------------------------------------------------------------
# 2. Generic O(viewport) VirtualRenderer & VirtualDocument
# ---------------------------------------------------------------------------


def same_owner(cached: Any, current: Any) -> bool:
    """Identity comparison for cached owners (including rebuilt tuples of blocks)."""
    if isinstance(cached, tuple) or isinstance(current, tuple):
        return (
            isinstance(cached, tuple)
            and isinstance(current, tuple)
            and len(cached) == len(current)
            and all(left is right for left, right in zip(cached, current))
        )
    return cached is current


@dataclass(frozen=True)
class RenderUnit(Generic[ModelT]):
    """Style-agnostic two-stage render unit.

    - ``prepare()`` builds width-independent intermediate data (e.g. parsed
      Markdown, ToolPreview, DiffHighlighter) and is cached across resizes.
    - ``layout(model, width)`` produces the Rich renderable for ``width`` and
      is only invoked when the unit enters the active viewport (or full export).
    """

    key: Any
    fingerprint: Any
    prepare: Callable[[], ModelT]
    layout: Callable[[ModelT, int], Any]
    owner: Any = None
    estimated_lines: int = 1
    meta: Any = None
    click_target: tuple[str, str] | None = None
    click_first_row_only: bool = False
    prepare_fingerprint: Any = None


@dataclass(frozen=True)
class UnitAnchor:
    """Scroll anchor tied to a logical unit key and its internal line offset."""

    unit_key: Any
    line_offset: int


class _FenwickTree:
    """O(log N) prefix sums and order-statistic lookup over positive unit heights."""

    __slots__ = ("_n", "_max_bit", "_tree")

    def __init__(self, values: Sequence[int]) -> None:
        n = len(values)
        self._n = n
        bit = 1
        while (bit << 1) <= n:
            bit <<= 1
        self._max_bit = bit if n else 0
        tree = [0] * (n + 1)
        for index, value in enumerate(values, 1):
            tree[index] += value
            parent = index + (index & -index)
            if parent <= n:
                tree[parent] += tree[index]
        self._tree = tree

    def add(self, index: int, delta: int) -> None:
        if not delta:
            return
        i = index + 1
        n = self._n
        tree = self._tree
        while i <= n:
            tree[i] += delta
            i += i & -i

    def prefix_sum(self, count: int) -> int:
        """Sum of the first `count` items (i.e. start row of unit `count`)."""
        total = 0
        i = count
        tree = self._tree
        while i > 0:
            total += tree[i]
            i -= i & -i
        return total

    def find_index(self, row: int) -> int:
        """Largest unit index `i` with `prefix_sum(i) <= row` (for `n > 0`)."""
        pos = 0
        acc = 0
        bit = self._max_bit
        n = self._n
        tree = self._tree
        while bit:
            nxt = pos + bit
            if nxt <= n and acc + tree[nxt] <= row:
                pos = nxt
                acc += tree[nxt]
            bit >>= 1
        return pos if pos < n else n - 1


class VirtualRenderer:
    """Two-stage per-unit renderer with width-independent prepare cache.

    - ``_prepared`` survives width changes so Markdown ASTs, syntax highlights,
      and semantic previews are not rebuilt during terminal dragging.
    - ``_rendered`` stores width-specific `RenderedUnit`s; on width change,
      exact line counts are preserved in ``_last_heights`` as near-exact
      estimates for off-screen units while ``_rendered`` is cleared.
    """

    def __init__(
        self,
        *,
        render_fn: Callable[[Any, int], RenderedUnit] | None = None,
        post_render: Callable[[RenderUnit[Any], RenderedUnit], None] | None = None,
    ) -> None:
        self._render_fn = render_fn or render_rich_unit
        self._post_render = post_render
        self._prepared: dict[Any, tuple[Any, Any, Any]] = {}
        self._rendered: dict[Any, tuple[Any, Any, RenderedUnit]] = {}
        self._last_heights: dict[Any, tuple[Any, Any, int]] = {}
        self._width = 0

    @property
    def width(self) -> int:
        return self._width

    def set_width(self, width: int) -> bool:
        """Switch active render width; returns True if width changed."""
        if width == self._width:
            return False
        for key, (owner, fingerprint, rendered) in self._rendered.items():
            self._last_heights[key] = (owner, fingerprint, rendered.line_count)
        self._rendered.clear()
        self._width = width
        return True

    def prune(self, is_live: Callable[[Any], bool]) -> None:
        """Evict cached entries whose keys are no longer live."""
        for cache in (self._rendered, self._prepared):
            dead = [key for key in cache if not is_live(key)]
            for key in dead:
                del cache[key]
        dead_heights = [key for key in self._last_heights if not is_live(key)]
        for key in dead_heights:
            del self._last_heights[key]

    def cached_rendered(self, unit: RenderUnit[Any]) -> RenderedUnit | None:
        entry = self._rendered.get(unit.key)
        if (
            entry is not None
            and same_owner(entry[0], unit.owner)
            and entry[1] == unit.fingerprint
        ):
            return entry[2]
        return None

    def estimated_height(self, unit: RenderUnit[Any]) -> int:
        cached = self._last_heights.get(unit.key)
        if cached is not None and same_owner(cached[0], unit.owner) and cached[1] == unit.fingerprint and cached[2] >= 1:
            return cached[2]
        return max(1, int(unit.estimated_lines))

    def _get_prepared(self, unit: RenderUnit[Any]) -> Any:
        prep_fp = unit.prepare_fingerprint if unit.prepare_fingerprint is not None else unit.fingerprint
        entry = self._prepared.get(unit.key)
        if (
            entry is not None
            and same_owner(entry[0], unit.owner)
            and entry[1] == prep_fp
        ):
            return entry[2]
        model = unit.prepare()
        self._prepared[unit.key] = (unit.owner, prep_fp, model)
        return model

    def materialize(self, unit: RenderUnit[Any], width: int) -> RenderedUnit:
        if width == self._width:
            cached = self.cached_rendered(unit)
            if cached is not None:
                return cached
        model = self._get_prepared(unit)
        renderable = unit.layout(model, width)
        rendered = self._render_fn(renderable, width)
        if self._post_render is not None:
            self._post_render(unit, rendered)
        if width == self._width:
            self._rendered[unit.key] = (unit.owner, unit.fingerprint, rendered)
        self._last_heights[unit.key] = (unit.owner, unit.fingerprint, rendered.line_count)
        return rendered

    def build_document(
        self,
        units: Sequence[RenderUnit[Any]],
        width: int,
        *,
        lazy: bool = False,
        is_live: Callable[[Any], bool] | None = None,
    ) -> VirtualDocument:
        self.set_width(width)
        unit_tuple = tuple(units)
        if is_live is None:
            live_keys = {unit.key for unit in unit_tuple}
            self.prune(live_keys.__contains__)
        else:
            self.prune(is_live)
        doc = VirtualDocument(unit_tuple, self, width)
        if not lazy:
            doc.materialize_all()
        return doc

    def clear(self) -> None:
        self._prepared.clear()
        self._rendered.clear()
        self._last_heights.clear()


class VirtualDocument:
    """Virtualized scrollable document with O(log N) indexing and lazy materialization."""

    def __init__(
        self,
        units: tuple[RenderUnit[Any], ...],
        renderer: VirtualRenderer,
        width: int,
    ) -> None:
        self._units = list(units)
        self._renderer = renderer
        self.width = width
        n = len(units)
        materialized: list[RenderedUnit | None] = [None] * n
        heights: list[int] = [1] * n
        unmaterialized = 0
        total = 0
        for index, unit in enumerate(units):
            cached = renderer.cached_rendered(unit)
            if cached is not None:
                materialized[index] = cached
                height = cached.line_count
            else:
                height = renderer.estimated_height(unit)
                unmaterialized += 1
            heights[index] = height
            total += height
        self._materialized = materialized
        self._heights = heights
        self._bit = _FenwickTree(heights)
        self._line_count = total
        self._unmaterialized = unmaterialized
        self._key_to_index: dict[Any, int] | None = None
        self.version = 0

    @property
    def unit_count(self) -> int:
        return len(self._units)

    @property
    def line_count(self) -> int:
        return self._line_count

    @property
    def is_fully_materialized(self) -> bool:
        return self._unmaterialized == 0

    def is_unit_materialized(self, index: int) -> bool:
        return self._materialized[index] is not None

    def unit_at_index(self, index: int) -> RenderUnit[Any]:
        return self._units[index]

    def unit_start(self, index: int) -> int:
        return self._bit.prefix_sum(index)

    def unit_height(self, index: int) -> int:
        return self._heights[index]

    def unit_index_at(self, row: int) -> int:
        if not self._units:
            return -1
        if row <= 0:
            return 0
        if row >= self._line_count:
            return len(self._units) - 1
        return self._bit.find_index(row)

    def hit_target_at(self, row: int) -> tuple[str, str] | None:
        """Return ``(kind, target_id)`` if ``row`` lands on an interactive disclosure row."""
        if not self._units or row < 0 or row >= self._line_count:
            return None
        unit_index = self.unit_index_at(row)
        if unit_index < 0:
            return None
        unit = self._units[unit_index]
        if unit.click_target is None:
            return None
        self.materialize_unit(unit_index)
        rendered = self._materialized[unit_index]
        if rendered is None:
            return None
        local_row = row - self.unit_start(unit_index)
        if local_row < 0 or local_row >= rendered.line_count:
            return None
        if not any(text.strip() for _, text in rendered.get_line(local_row)):
            return None
        if unit.click_first_row_only:
            first_non_blank = next(
                (i for i in range(rendered.line_count) if any(t.strip() for _, t in rendered.get_line(i))),
                0,
            )
            if local_row != first_non_blank:
                return None
        return unit.click_target

    def materialize_unit(self, index: int) -> int:
        """Ensure unit `index` is rendered at `self.width`; return `new_h - old_h`."""
        if self._materialized[index] is not None:
            return 0
        rendered = self._renderer.materialize(self._units[index], self.width)
        self._materialized[index] = rendered
        self._unmaterialized -= 1
        old_height = self._heights[index]
        new_height = rendered.line_count
        delta = new_height - old_height
        if delta:
            self._heights[index] = new_height
            self._bit.add(index, delta)
            self._line_count += delta
            self.version += 1
        return delta

    def materialize_all(self) -> None:
        if self._unmaterialized == 0:
            return
        for index in range(len(self._units)):
            if self._materialized[index] is None:
                self.materialize_unit(index)

    def ensure_viewport(
        self,
        anchor: int | None,
        height: int,
        *,
        overscan: int = 20,
        scroll_direction: int = 0,
    ) -> int:
        """Materialize only units visible in the viewport plus `overscan` rows.

        Returns ``anchor_delta`` to add to a pinned ``anchor`` so lines already
        in view do not jump when units above refine from estimated to exact height.
        """
        n = len(self._units)
        if n == 0:
            return 0
        viewport_height = max(1, height)
        if anchor is None:
            covered = 0
            target = viewport_height + overscan
            index = n - 1
            while index >= 0 and covered < target:
                self.materialize_unit(index)
                covered += self._heights[index]
                index -= 1
            return 0

        max_scroll = max(0, self._line_count - viewport_height)
        clamped = max(0, min(anchor, max_scroll))
        anchor_unit = self.unit_index_at(clamped)
        offset_in_unit = clamped - self.unit_start(anchor_unit)
        anchor_delta = 0

        unit_delta = self.materialize_unit(anchor_unit)
        new_unit_height = self._heights[anchor_unit]
        if unit_delta:
            if scroll_direction < 0:
                # Scrolling upward into a previously unmaterialized unit: keep
                # distance from the unit's bottom stable.
                new_offset = max(0, min(new_unit_height - 1, offset_in_unit + unit_delta))
                anchor_delta += new_offset - offset_in_unit
                offset_in_unit = new_offset
            elif offset_in_unit >= new_unit_height:
                new_offset = max(0, new_unit_height - 1)
                anchor_delta += new_offset - offset_in_unit
                offset_in_unit = new_offset

        # Materialize overscan above anchor_unit; any height delta shifts anchor_unit's start.
        above = offset_in_unit
        index = anchor_unit - 1
        while index >= 0 and above < overscan:
            delta = self.materialize_unit(index)
            anchor_delta += delta
            above += self._heights[index]
            index -= 1

        # Materialize visible rows + overscan below anchor_unit (cannot shift anchor_unit).
        below = new_unit_height - offset_in_unit
        target_below = viewport_height + overscan
        index = anchor_unit + 1
        while index < n and below < target_below:
            self.materialize_unit(index)
            below += self._heights[index]
            index += 1

        return anchor_delta

    def capture_anchor(self, row: int) -> UnitAnchor | None:
        if not self._units or self._line_count <= 0:
            return None
        clamped = max(0, min(row, self._line_count - 1))
        index = self.unit_index_at(clamped)
        offset = clamped - self.unit_start(index)
        return UnitAnchor(unit_key=self._units[index].key, line_offset=max(0, offset))

    def index_of_key(self, key: Any) -> int | None:
        if self._key_to_index is None:
            self._key_to_index = {unit.key: idx for idx, unit in enumerate(self._units)}
        return self._key_to_index.get(key)

    def resolve_anchor(self, unit_anchor: UnitAnchor) -> int | None:
        index = self.index_of_key(unit_anchor.unit_key)
        if index is None:
            return None
        self.materialize_unit(index)
        offset = min(max(0, unit_anchor.line_offset), max(0, self._heights[index] - 1))
        return self.unit_start(index) + offset

    def patch_units(self, indices: Sequence[int], units: Sequence[RenderUnit[Any]]) -> None:
        """Update specific unit slots in O(K log N) without rebuilding the Fenwick tree."""
        changed = False
        for idx in indices:
            new_unit = units[idx]
            old_unit = self._units[idx]
            if new_unit is old_unit:
                continue
            self._units[idx] = new_unit
            if old_unit.key != new_unit.key:
                self._key_to_index = None
            was_mat = self._materialized[idx] is not None
            cached = self._renderer.cached_rendered(new_unit)
            if cached is not None:
                self._materialized[idx] = cached
                if not was_mat:
                    self._unmaterialized -= 1
                new_height = cached.line_count
            else:
                self._materialized[idx] = None
                if was_mat:
                    self._unmaterialized += 1
                new_height = self._renderer.estimated_height(new_unit)
            old_height = self._heights[idx]
            delta = new_height - old_height
            if delta:
                self._heights[idx] = new_height
                self._bit.add(idx, delta)
                self._line_count += delta
            changed = True
        if changed:
            self.version += 1

    def get_line(self, index: int) -> StyleAndTextTuples:
        if index < 0 or index >= self._line_count:
            raise IndexError(index)
        while True:
            if index >= self._line_count:
                return []
            unit_index = self._bit.find_index(index)
            rendered = self._materialized[unit_index]
            if rendered is None:
                self.materialize_unit(unit_index)
                rendered = self._materialized[unit_index]
                assert rendered is not None
                if index >= self._line_count:
                    return []
                start = self._bit.prefix_sum(unit_index)
                if index < start or index >= start + rendered.line_count:
                    continue
                return rendered.get_line(index - start)
            start = self._bit.prefix_sum(unit_index)
            local = index - start
            if local < 0:
                local = 0
            elif local >= rendered.line_count:
                local = rendered.line_count - 1
            return rendered.get_line(local)

    def materialized_units(self) -> tuple[RenderedUnit, ...]:
        self.materialize_all()
        return tuple(unit for unit in self._materialized if unit is not None)

    def starts_tuple(self) -> tuple[int, ...]:
        starts: list[int] = []
        acc = 0
        for height in self._heights:
            starts.append(acc)
            acc += height
        return tuple(starts)


# ---------------------------------------------------------------------------
# 3. CoalescedApplication: SIGWINCH throttling, flicker-free resize, smart refresh
# ---------------------------------------------------------------------------


class CoalescedApplication(Application[None]):
    """prompt_toolkit Application with throttled SIGWINCH coalescing and idle refresh gating."""

    def __init__(
        self,
        *args: Any,
        resize_coalesce_seconds: float = 0.05,
        resize_leading_delay: float = 0.016,
        resize_settle_seconds: float = 0.15,
        auto_refresh_interval: Callable[[], float | None] | None = None,
        **kwargs: Any,
    ) -> None:
        self._resize_coalesce_seconds = max(0.0, float(resize_coalesce_seconds))
        self._resize_leading_delay = max(0.0, float(resize_leading_delay))
        self._resize_settle_seconds = max(self._resize_coalesce_seconds, float(resize_settle_seconds))
        self._auto_refresh_interval = auto_refresh_interval
        if auto_refresh_interval is not None:
            kwargs["refresh_interval"] = None
        super().__init__(*args, **kwargs)
        self._resize_handle: asyncio.TimerHandle | None = None
        self._resize_settle_handle: asyncio.TimerHandle | None = None
        self._resize_pending = False
        self._resizing = False
        self._last_resize_draw = 0.0
        self._deferred_invalidate = False
        self._refresh_wake: asyncio.Event | None = None
        self._refresh_waiting = False

    @property
    def is_resizing(self) -> bool:
        """True while terminal resize signals are actively arriving (until settled)."""
        return self._resizing

    def _cancel_resize_timers(self) -> None:
        if self._resize_handle is not None:
            self._resize_handle.cancel()
            self._resize_handle = None
        if self._resize_settle_handle is not None:
            self._resize_settle_handle.cancel()
            self._resize_settle_handle = None
        self._resize_pending = False
        self._resizing = False

    def _wake_refresh_on_loop(self) -> None:
        event = self._refresh_wake
        if event is not None:
            event.set()

    def _invalidate_on_loop(self) -> None:
        self._wake_refresh_on_loop()
        if self._resize_handle is not None:
            self._deferred_invalidate = True
            return
        super().invalidate()

    def invalidate(self) -> None:
        loop = self.loop
        if loop is not None and not loop.is_closed():
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            if running_loop is not loop:
                try:
                    loop.call_soon_threadsafe(self._invalidate_on_loop)
                except RuntimeError:
                    pass
                return
        self._invalidate_on_loop()

    def _on_resize(self) -> None:
        loop = self.loop
        if loop is None or loop.is_closed() or not self._is_running:
            super()._on_resize()
            return
        self._resizing = True
        self._resize_pending = True
        if self._resize_settle_handle is not None:
            self._resize_settle_handle.cancel()
        self._resize_settle_handle = loop.call_later(
            self._resize_settle_seconds, self._finish_resize_settle,
        )
        if self._resize_handle is None:
            elapsed = monotonic() - self._last_resize_draw
            if elapsed >= self._resize_coalesce_seconds:
                delay = self._resize_leading_delay
            else:
                delay = self._resize_coalesce_seconds - elapsed
            self._resize_handle = loop.call_later(delay, self._flush_resize_redraw)

    def _flush_resize_redraw(self) -> None:
        self._resize_handle = None
        if not self._is_running or not self._resize_pending:
            self._deferred_invalidate = False
            return
        self._resize_pending = False
        self._deferred_invalidate = False
        self._last_resize_draw = monotonic()
        # Absorb any already-queued invalidate so we never paint twice in one resize tick.
        self._invalidated = False
        if self.full_screen:
            # Buffer absolute cursor reset + force full diff without premature erase/flush
            # or disabling/re-enabling mouse support and bracketed paste on every drag tick.
            self.output.cursor_goto(0, 0)
            self.renderer._cursor_pos = Point(x=0, y=0)
            self.renderer._last_screen = None
            self.renderer._last_style = None
            try:
                self.renderer._min_available_height = self.output.get_size().rows
            except Exception:  # noqa: BLE001
                pass
            self._redraw()
        else:
            super()._on_resize()
        if self._deferred_invalidate and self._resize_handle is None:
            self._deferred_invalidate = False
            super().invalidate()

    def _finish_resize_settle(self) -> None:
        self._resize_settle_handle = None
        self._resizing = False
        if not self._is_running:
            return
        if self._resize_pending:
            self._flush_resize_redraw()
        else:
            super().invalidate()

    def _start_auto_refresh_task(self) -> None:
        if self._auto_refresh_interval is None:
            super()._start_auto_refresh_task()
            return
        wake = asyncio.Event()
        self._refresh_wake = wake

        async def smart_auto_refresh() -> None:
            try:
                while self._is_running:
                    interval = self._auto_refresh_interval()
                    wake.clear()
                    self._refresh_waiting = True
                    try:
                        if interval is None or interval <= 0:
                            await wake.wait()
                            continue
                        try:
                            await asyncio.wait_for(wake.wait(), timeout=interval)
                            # Woken early by invalidate() (e.g. idle -> running transition);
                            # re-check interval without issuing a duplicate invalidate.
                            continue
                        except TimeoutError:
                            pass
                    finally:
                        self._refresh_waiting = False
                    if self._is_running and self._resize_handle is None:
                        super(CoalescedApplication, self).invalidate()
            finally:
                self._refresh_waiting = False
                if self._refresh_wake is wake:
                    self._refresh_wake = None

        self.create_background_task(smart_auto_refresh())

    def exit(self, *args: Any, **kwargs: Any) -> None:
        self._cancel_resize_timers()
        self._wake_refresh_on_loop()
        super().exit(*args, **kwargs)
