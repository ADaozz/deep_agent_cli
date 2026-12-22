"""Reusable, style-agnostic TUI rendering, virtualization, and resize primitives."""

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
from rich.cells import cell_len
from rich.color import Color, ColorType
from rich.console import Console, Group
from rich.segment import Segment
from rich.style import Style
from rich.text import Text

ModelT = TypeVar("ModelT")

_STANDARD_PTK_COLORS: dict[int, str] = {
    0: "ansiblack", 1: "ansired", 2: "ansigreen", 3: "ansiyellow",
    4: "ansiblue", 5: "ansimagenta", 6: "ansicyan", 7: "ansigray",
    8: "ansibrightblack", 9: "ansibrightred", 10: "ansibrightgreen", 11: "ansibrightyellow",
    12: "ansibrightblue", 13: "ansibrightmagenta", 14: "ansibrightcyan", 15: "ansiwhite",
}
_STYLE_ATTRS = (
    ("bold", "bold"), ("dim", "dim"), ("underline", "underline"), ("strike", "strike"),
    ("italic", "italic"), ("blink", "blink"), ("reverse", "reverse"), ("conceal", "hidden"),
)
_CONSOLE_CACHE_LIMIT = 32
_CONSOLE_CACHE: OrderedDict[int, Console] = OrderedDict()
_STYLE_CACHE_LIMIT = 4096
_STYLE_CACHE: dict[Style, str] = {}
_STYLE_SPEC_CACHE: dict[Any, Style] = {}
_STYLE_PAIR_PTK_CACHE: dict[tuple[Any, Any], str] = {}
_NULL_STYLE = Style.null()


def console_for_width(width: int) -> Console:
    clamped = max(1, int(width))
    if (console := _CONSOLE_CACHE.get(clamped)) is not None:
        _CONSOLE_CACHE.move_to_end(clamped)
        return console
    console = Console(force_terminal=True, color_system="truecolor", no_color=False, width=clamped, height=25)
    _CONSOLE_CACHE[clamped] = console
    while len(_CONSOLE_CACHE) > _CONSOLE_CACHE_LIMIT:
        _CONSOLE_CACHE.popitem(last=False)
    return console


def _color_to_ptk(color: Color | None) -> str | None:
    if color is None or color.is_default:
        return None
    if color.type is ColorType.STANDARD and color.number is not None:
        return _STANDARD_PTK_COLORS.get(color.number)
    if color.type is ColorType.EIGHT_BIT:
        return _256_colors.get(color.number) if color.number is not None else None
    if color.type is ColorType.TRUECOLOR and color.triplet is not None:
        t = color.triplet
        return f"#{t.red:02x}{t.green:02x}{t.blue:02x}"
    return None


def rich_style_to_ptk(style: Style | None) -> str:
    if style is None:
        return ""
    if (cached := _STYLE_CACHE.get(style)) is not None:
        return cached
    parts: list[str] = []
    if fg := _color_to_ptk(style.color):
        parts.append(fg)
    if bg := _color_to_ptk(style.bgcolor):
        parts.append("bg:" + bg)
    for attr, ptk_name in _STYLE_ATTRS:
        if getattr(style, attr):
            parts.append(ptk_name)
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
    stream = StringIO()
    Console(
        file=stream, force_terminal=True, color_system="truecolor",
        no_color=False, width=max(1, int(width)), height=25,
    ).print(renderable)
    return stream.getvalue().rstrip("\n").replace("\u26a0\ufe0f", "\u26a0")


def rendered_unit_from_ansi(text: str) -> RenderedUnit:
    fragments = to_formatted_text(ANSI(text))
    lines = tuple(list(line) for line in split_lines(fragments))
    return RenderedUnit(fragments, len(lines), lines)


def _parse_rich_style(spec: Any) -> Style | None:
    if spec is None or spec == "":
        return _NULL_STYLE
    if isinstance(spec, Style):
        return spec
    if (cached := _STYLE_SPEC_CACHE.get(spec)) is not None:
        return cached
    try:
        parsed = Style.parse(spec)
    except Exception:  # noqa: BLE001
        return None
    if len(_STYLE_SPEC_CACHE) >= _STYLE_CACHE_LIMIT:
        _STYLE_SPEC_CACHE.clear()
    _STYLE_SPEC_CACHE[spec] = parsed
    return parsed


def _style_pair_ptk(base: Any, span: Any) -> str | None:
    key = (base, span)
    if (cached := _STYLE_PAIR_PTK_CACHE.get(key)) is not None:
        return cached
    b = _parse_rich_style(base)
    s = _parse_rich_style(span)
    if b is None or s is None:
        return None
    combined = b if s is _NULL_STYLE or s == _NULL_STYLE else (s if b is _NULL_STYLE or b == _NULL_STYLE else b + s)
    result = rich_style_to_ptk(combined)
    if len(_STYLE_PAIR_PTK_CACHE) >= _STYLE_CACHE_LIMIT:
        _STYLE_PAIR_PTK_CACHE.clear()
    _STYLE_PAIR_PTK_CACHE[key] = result
    return result


def _try_render_text_unit_fast(renderable: Any, width: int) -> RenderedUnit | None:
    if isinstance(renderable, Text):
        items: Sequence[Any] = (renderable,)
    elif isinstance(renderable, Group):
        raw_items = renderable.renderables
        if not raw_items or not all(isinstance(r, Text) for r in raw_items):
            return None
        items = raw_items
    else:
        return None
    ptk_lines: list[StyleAndTextTuples] = []
    for item in items:
        if item.overflow == "ellipsis" or item.justify is not None or item.no_wrap is True or item.end != "\n":
            return None
        plain = item.plain
        if (
            "\n" in plain or "\r" in plain or "\t" in plain
            or "\x1b" in plain or "\x9b" in plain or "\x01" in plain
            or "\u26a0\ufe0f" in plain
        ):
            return None
        plen = len(plain)
        if plen > width:
            return None
        if plen and not plain.isascii() and plen * 2 > width and cell_len(plain) > width:
            return None
        base = item.style
        base_ptk = _style_pair_ptk(base, "")
        if base_ptk is None:
            return None
        spans = item._spans
        if not spans:
            ptk_lines.append([(base_ptk, plain)] if plain else [])
            continue
        row: StyleAndTextTuples = []
        last_style: str | None = None
        last_text = ""
        pos = 0
        for sp in spans:
            s_start, s_end = sp.start, sp.end
            if s_start < pos or s_end < s_start or s_end > plen:
                return None
            if s_start > pos:
                chunk = plain[pos:s_start]
                if last_style is None:
                    last_style, last_text = base_ptk, chunk
                elif base_ptk == last_style:
                    last_text += chunk
                else:
                    row.append((last_style, last_text))
                    last_style, last_text = base_ptk, chunk
            if s_end > s_start:
                sp_ptk = _style_pair_ptk(base, sp.style)
                if sp_ptk is None:
                    return None
                chunk = plain[s_start:s_end]
                if last_style is None:
                    last_style, last_text = sp_ptk, chunk
                elif sp_ptk == last_style:
                    last_text += chunk
                else:
                    row.append((last_style, last_text))
                    last_style, last_text = sp_ptk, chunk
            pos = s_end
        if pos < plen:
            chunk = plain[pos:]
            if last_style is None:
                last_style, last_text = base_ptk, chunk
            elif base_ptk == last_style:
                last_text += chunk
            else:
                row.append((last_style, last_text))
                last_style, last_text = base_ptk, chunk
        if last_style is not None:
            row.append((last_style, last_text))
        ptk_lines.append(row)
    while len(ptk_lines) > 1 and not ptk_lines[-1]:
        ptk_lines.pop()
    lines_tuple = tuple(ptk_lines) if ptk_lines else ([],)
    return RenderedUnit([], len(lines_tuple), lines_tuple)


def render_rich_unit(renderable: Any, width: int) -> RenderedUnit:
    clamped = max(1, int(width))
    if (fast := _try_render_text_unit_fast(renderable, clamped)) is not None:
        return fast
    console = console_for_width(clamped)
    segments = list(console.render(renderable, console.options))
    for seg in segments:
        if not seg.control and ("\x1b" in seg.text or "\x9b" in seg.text or "\x01" in seg.text):
            return rendered_unit_from_ansi(capture_rich_ansi(renderable, width))
    raw_lines = list(Segment.split_lines(segments))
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
            text = seg.text.replace("\u26a0\ufe0f", "\u26a0") if "\u26a0\ufe0f" in seg.text else seg.text
            style = rich_style_to_ptk(seg.style)
            if last_style is None:
                last_style, last_text = style, text
            elif style == last_style:
                last_text += text
            else:
                row.append((last_style, last_text))
                last_style, last_text = style, text
        if last_style is not None:
            row.append((last_style, last_text))
        ptk_lines.append(row)
    lines_tuple = tuple(ptk_lines) if ptk_lines else ([],)
    return RenderedUnit([], len(lines_tuple), lines_tuple)


def same_owner(cached: Any, current: Any) -> bool:
    if isinstance(cached, tuple) or isinstance(current, tuple):
        return (
            isinstance(cached, tuple) and isinstance(current, tuple)
            and len(cached) == len(current)
            and all(l is r for l, r in zip(cached, current))
        )
    return cached is current


@dataclass(frozen=True)
class RenderUnit(Generic[ModelT]):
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
    height_fingerprint: Any = None


@dataclass(frozen=True)
class UnitAnchor:
    unit_key: Any
    line_offset: int


class _FenwickTree:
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
            if (parent := index + (index & -index)) <= n:
                tree[parent] += tree[index]
        self._tree = tree

    def add(self, index: int, delta: int) -> None:
        if not delta:
            return
        i, n, tree = index + 1, self._n, self._tree
        while i <= n:
            tree[i] += delta
            i += i & -i

    def prefix_sum(self, count: int) -> int:
        total, i, tree = 0, count, self._tree
        while i > 0:
            total += tree[i]
            i -= i & -i
        return total

    def find_index(self, row: int) -> int:
        pos = acc = 0
        bit, n, tree = self._max_bit, self._n, self._tree
        while bit:
            nxt = pos + bit
            if nxt <= n and acc + tree[nxt] <= row:
                pos, acc = nxt, acc + tree[nxt]
            bit >>= 1
        return pos if pos < n else n - 1


class VirtualRenderer:
    """Two-stage per-unit renderer with width-independent prepare cache."""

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

    @staticmethod
    def _height_fingerprint(unit: RenderUnit[Any]) -> Any:
        return unit.fingerprint if unit.height_fingerprint is None else unit.height_fingerprint

    def set_width(self, width: int) -> bool:
        if width == self._width:
            return False
        self._rendered.clear()
        self._width = width
        return True

    def prune(self, is_live: Callable[[Any], bool]) -> None:
        for cache in (self._rendered, self._prepared, self._last_heights):
            for key in [k for k in cache if not is_live(k)]:
                del cache[key]

    def cached_rendered(self, unit: RenderUnit[Any]) -> RenderedUnit | None:
        entry = self._rendered.get(unit.key)
        return entry[2] if entry is not None and same_owner(entry[0], unit.owner) and entry[1] == unit.fingerprint else None

    def estimated_height(self, unit: RenderUnit[Any]) -> int:
        c = self._last_heights.get(unit.key)
        hfp = self._height_fingerprint(unit)
        if c is not None and same_owner(c[0], unit.owner) and c[1] == hfp and c[2] >= 1:
            return c[2]
        return max(1, int(unit.estimated_lines))

    def _get_prepared(self, unit: RenderUnit[Any]) -> Any:
        prep_fp = unit.prepare_fingerprint if unit.prepare_fingerprint is not None else unit.fingerprint
        entry = self._prepared.get(unit.key)
        if entry is not None and same_owner(entry[0], unit.owner) and entry[1] == prep_fp:
            return entry[2]
        model = unit.prepare()
        self._prepared[unit.key] = (unit.owner, prep_fp, model)
        return model

    def materialize(self, unit: RenderUnit[Any], width: int) -> RenderedUnit:
        if width == self._width and (cached := self.cached_rendered(unit)) is not None:
            return cached
        rendered = self._render_fn(unit.layout(self._get_prepared(unit), width), width)
        if self._post_render is not None:
            self._post_render(unit, rendered)
        if width == self._width:
            self._rendered[unit.key] = (unit.owner, unit.fingerprint, rendered)
        self._last_heights[unit.key] = (unit.owner, self._height_fingerprint(unit), rendered.line_count)
        return rendered

    def build_document(
        self, units: Sequence[RenderUnit[Any]], width: int, *, lazy: bool = False,
        is_live: Callable[[Any], bool] | None = None,
    ) -> VirtualDocument:
        self.set_width(width)
        unit_tuple = tuple(units)
        self.prune({u.key for u in unit_tuple}.__contains__ if is_live is None else is_live)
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

    def __init__(self, units: tuple[RenderUnit[Any], ...], renderer: VirtualRenderer, width: int) -> None:
        self._units = list(units)
        self._renderer = renderer
        self.width = width
        n = len(units)
        materialized: list[RenderedUnit | None] = [None] * n
        heights: list[int] = [1] * n
        unmaterialized = total = 0
        for idx, unit in enumerate(units):
            if (cached := renderer.cached_rendered(unit)) is not None:
                materialized[idx], h = cached, cached.line_count
            else:
                h = renderer.estimated_height(unit)
                unmaterialized += 1
            heights[idx] = h
            total += h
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
        return len(self._units) - 1 if row >= self._line_count else self._bit.find_index(row)

    def hit_target_at(self, row: int) -> tuple[str, str] | None:
        if not self._units or row < 0 or row >= self._line_count:
            return None
        if (unit_index := self.unit_index_at(row)) < 0:
            return None
        unit = self._units[unit_index]
        if unit.click_target is None:
            return None
        self.materialize_unit(unit_index)
        if (rendered := self._materialized[unit_index]) is None:
            return None
        local_row = row - self.unit_start(unit_index)
        if local_row < 0 or local_row >= rendered.line_count or not any(t.strip() for _, t in rendered.get_line(local_row)):
            return None
        if unit.click_first_row_only:
            first_non_blank = next((i for i in range(rendered.line_count) if any(t.strip() for _, t in rendered.get_line(i))), 0)
            if local_row != first_non_blank:
                return None
        return unit.click_target

    def materialize_unit(self, index: int) -> int:
        if self._materialized[index] is not None:
            return 0
        rendered = self._renderer.materialize(self._units[index], self.width)
        self._materialized[index] = rendered
        self._unmaterialized -= 1
        delta = rendered.line_count - self._heights[index]
        if delta:
            self._heights[index] = rendered.line_count
            self._bit.add(index, delta)
            self._line_count += delta
            self.version += 1
        return delta

    def materialize_all(self) -> None:
        if self._unmaterialized:
            for idx in range(len(self._units)):
                if self._materialized[idx] is None:
                    self.materialize_unit(idx)

    def ensure_viewport(
        self, anchor: int | None, height: int, *, overscan: int = 20, scroll_direction: int = 0,
    ) -> int:
        n = len(self._units)
        if n == 0:
            return 0
        viewport_height = max(1, height)
        if anchor is None:
            covered, target, idx = 0, viewport_height + overscan, n - 1
            while idx >= 0 and covered < target:
                self.materialize_unit(idx)
                covered += self._heights[idx]
                idx -= 1
            return 0

        clamped = max(0, min(anchor, max(0, self._line_count - viewport_height)))
        anchor_unit = self.unit_index_at(clamped)
        offset_in_unit = clamped - self.unit_start(anchor_unit)
        anchor_delta = 0
        unit_delta = self.materialize_unit(anchor_unit)
        new_h = self._heights[anchor_unit]
        if unit_delta:
            if scroll_direction < 0:
                new_off = max(0, min(new_h - 1, offset_in_unit + unit_delta))
                anchor_delta += new_off - offset_in_unit
                offset_in_unit = new_off
            elif offset_in_unit >= new_h:
                new_off = max(0, new_h - 1)
                anchor_delta += new_off - offset_in_unit
                offset_in_unit = new_off

        above, idx = offset_in_unit, anchor_unit - 1
        while idx >= 0 and above < overscan:
            anchor_delta += self.materialize_unit(idx)
            above += self._heights[idx]
            idx -= 1

        below, target_below, idx = new_h - offset_in_unit, viewport_height + overscan, anchor_unit + 1
        while idx < n and below < target_below:
            self.materialize_unit(idx)
            below += self._heights[idx]
            idx += 1
        return anchor_delta

    def capture_anchor(self, row: int) -> UnitAnchor | None:
        if not self._units or self._line_count <= 0:
            return None
        clamped = max(0, min(row, self._line_count - 1))
        idx = self.unit_index_at(clamped)
        return UnitAnchor(unit_key=self._units[idx].key, line_offset=max(0, clamped - self.unit_start(idx)))

    def index_of_key(self, key: Any) -> int | None:
        if self._key_to_index is None:
            self._key_to_index = {unit.key: idx for idx, unit in enumerate(self._units)}
        return self._key_to_index.get(key)

    def resolve_anchor(self, unit_anchor: UnitAnchor) -> int | None:
        if (idx := self.index_of_key(unit_anchor.unit_key)) is None:
            return None
        self.materialize_unit(idx)
        return self.unit_start(idx) + min(max(0, unit_anchor.line_offset), max(0, self._heights[idx] - 1))

    def patch_units(self, indices: Sequence[int], units: Sequence[RenderUnit[Any]]) -> None:
        changed = False
        for idx in indices:
            new_unit, old_unit = units[idx], self._units[idx]
            if new_unit is old_unit:
                continue
            self._units[idx] = new_unit
            if old_unit.key != new_unit.key:
                self._key_to_index = None
            was_mat = self._materialized[idx] is not None
            if (cached := self._renderer.cached_rendered(new_unit)) is not None:
                self._materialized[idx] = cached
                self._unmaterialized -= int(not was_mat)
                new_h = cached.line_count
            else:
                self._materialized[idx] = None
                self._unmaterialized += int(was_mat)
                new_h = self._renderer.estimated_height(new_unit)
            if delta := new_h - self._heights[idx]:
                self._heights[idx] = new_h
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
            local = max(0, min(rendered.line_count - 1, index - self._bit.prefix_sum(unit_index)))
            return rendered.get_line(local)

    def materialized_units(self) -> tuple[RenderedUnit, ...]:
        self.materialize_all()
        return tuple(u for u in self._materialized if u is not None)

    def starts_tuple(self) -> tuple[int, ...]:
        starts: list[int] = []
        acc = 0
        for h in self._heights:
            starts.append(acc)
            acc += h
        return tuple(starts)


class CoalescedApplication(Application[None]):
    """prompt_toolkit Application with throttled SIGWINCH coalescing and idle refresh gating."""

    def __init__(
        self, *args: Any, resize_coalesce_seconds: float = 0.05, resize_leading_delay: float = 0.016,
        resize_settle_seconds: float = 0.15, auto_refresh_interval: Callable[[], float | None] | None = None,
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
        self._resize_pending = self._resizing = self._deferred_invalidate = self._refresh_waiting = False
        self._last_resize_draw = 0.0
        self._refresh_wake: asyncio.Event | None = None

    @property
    def is_resizing(self) -> bool:
        return self._resizing

    def _cancel_resize_timers(self) -> None:
        for attr in ("_resize_handle", "_resize_settle_handle"):
            if (handle := getattr(self, attr)) is not None:
                handle.cancel()
                setattr(self, attr, None)
        self._resize_pending = self._resizing = False

    def _wake_refresh_on_loop(self) -> None:
        if self._refresh_wake is not None:
            self._refresh_wake.set()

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
        self._resizing = self._resize_pending = True
        if self._resize_settle_handle is not None:
            self._resize_settle_handle.cancel()
        self._resize_settle_handle = loop.call_later(self._resize_settle_seconds, self._finish_resize_settle)
        if self._resize_handle is None:
            elapsed = monotonic() - self._last_resize_draw
            delay = self._resize_leading_delay if elapsed >= self._resize_coalesce_seconds else self._resize_coalesce_seconds - elapsed
            self._resize_handle = loop.call_later(delay, self._flush_resize_redraw)

    def _flush_resize_redraw(self) -> None:
        self._resize_handle = None
        if not self._is_running or not self._resize_pending:
            self._deferred_invalidate = False
            return
        self._resize_pending = self._deferred_invalidate = self._invalidated = False
        self._last_resize_draw = monotonic()
        if self.full_screen:
            self.output.cursor_goto(0, 0)
            self.renderer._cursor_pos = Point(x=0, y=0)
            self.renderer._last_screen = self.renderer._last_style = None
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
        if self._is_running:
            self._flush_resize_redraw() if self._resize_pending else super().invalidate()

    def _start_auto_refresh_task(self) -> None:
        if self._auto_refresh_interval is None:
            super()._start_auto_refresh_task()
            return
        wake = asyncio.Event()
        self._refresh_wake = wake

        async def _smart_auto_refresh() -> None:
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

        self.create_background_task(_smart_auto_refresh())

    def exit(self, *args: Any, **kwargs: Any) -> None:
        self._cancel_resize_timers()
        self._wake_refresh_on_loop()
        super().exit(*args, **kwargs)
