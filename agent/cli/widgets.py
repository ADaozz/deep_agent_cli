"""Terminal controls used to assemble the CLI view."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from itertools import islice
from typing import Any

from prompt_toolkit import ANSI
from prompt_toolkit.formatted_text import to_formatted_text
from prompt_toolkit.formatted_text.utils import split_lines
from prompt_toolkit.layout import BufferControl, Container, HSplit, VSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl, UIContent, UIControl
from prompt_toolkit.layout.dimension import AnyDimension
from prompt_toolkit.layout.mouse_handlers import MouseHandlers
from prompt_toolkit.layout.screen import Char, Screen, WritePosition
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.layout.processors import Processor, Transformation, TransformationInput
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType

from agent.cli.completion import format_completion_menu
from agent.cli.pasted_content import PastedContentDraft
from agent.cli.skills import SkillDraft
from agent.cli.formatting import _truncate_cells
from agent.cli.rendering import render_interaction_viewport_lines
from agent.cli.text_selection import TextSelection
from agent.cli.theme import DEFAULT_THEME, TuiTheme, to_ptk_style


def interaction_render_key(
    controller: Any,
    width: int,
    height: int | None = None,
    offset: int = 0,
    *,
    theme_key: Any = None,
) -> tuple[Any, ...]:
    """Safe display-only cache key for InteractionController (never reads secrets)."""
    fields = getattr(controller, "fields", ())
    current = controller.current if fields else {}
    field_id = str(current.get("id") or "")
    values = getattr(controller, "values", None)
    selected = values.get(field_id) if isinstance(values, dict) else None
    if isinstance(selected, (list, set)):
        selected = tuple(selected)
    custom_values = getattr(controller, "custom_values", None)
    custom_val = custom_values.get(field_id) if isinstance(custom_values, dict) else None
    return (
        getattr(controller, "_render_id", id(controller)),
        field_id,
        len(fields),
        getattr(controller, "index", 0),
        getattr(controller, "option_index", 0),
        getattr(controller, "custom_entry", False),
        getattr(controller, "error", ""),
        getattr(controller, "body_scroll", 0),
        selected,
        custom_val,
        width,
        height,
        offset,
        theme_key,
    )


EDITOR_PROMPT = "› "
EDITOR_PADDING_LINES = 1


def build_input_editor(
    editor: BufferControl,
    *,
    height: AnyDimension,
    prompt_style: str | Callable[[], str] = "",
    wrap_lines: bool = True,
    box_style: str = "class:editor",
    border_style: str | None = None,
) -> HSplit:
    pad_char = "─" if border_style else " "
    pad_style = border_style or box_style
    prompt_text: Any = (
        (lambda: [(prompt_style(), EDITOR_PROMPT)])
        if callable(prompt_style)
        else [(prompt_style, EDITOR_PROMPT)]
    )
    return HSplit([
        Window(height=EDITOR_PADDING_LINES, char=pad_char, style=pad_style),
        VSplit([
            Window(FormattedTextControl(prompt_text),
                   width=get_cwidth(EDITOR_PROMPT), style=box_style),
            Window(editor, height=height, wrap_lines=wrap_lines, dont_extend_height=True, style=box_style),
        ]),
        Window(height=EDITOR_PADDING_LINES, char=pad_char, style=pad_style),
    ])


class _SelectablePane(VSplit):
    """Select the visible characters across the windows in a read-mostly pane."""

    def __init__(
        self, child: Container, *, copy_selection: Callable[[str], None],
        invalidate: Callable[[], None], selection_scope: Callable[[], int],
    ) -> None:
        super().__init__([child])
        self.selection = TextSelection()
        self._copy_selection = copy_selection
        self._invalidate = invalidate
        self._selection_scope = selection_scope
        self._selection_key = None

    def write_to_screen(
        self, screen: Screen, mouse_handlers: MouseHandlers, write_position: WritePosition,
        parent_style: str, erase_bg: bool, z_index: int | None,
    ) -> None:
        super().write_to_screen(screen, mouse_handlers, write_position, parent_style, erase_bg, z_index)
        left, top = write_position.xpos, write_position.ypos
        width, height = write_position.width, write_position.height
        key = (self._selection_scope(), left, top, width, height)
        if key != self._selection_key:
            self._selection_key = key
            self.selection.clear_selection()

        self._highlight_selection(screen, write_position)
        right, bottom = left + width, top + height
        handlers = mouse_handlers.mouse_handlers
        original = {
            y: [handlers[y][x] for x in range(left, right)]
            for y in range(top, bottom)
        }

        def get_line(row: int) -> list[tuple[str, str]]:
            painted = screen.data_buffer[top + row]
            return [(painted[x].style, painted[x].char) for x in range(left, right)]

        def handle(event: MouseEvent):
            x, y = event.position.x, event.position.y
            normal = original[y][x - left]
            kind = event.event_type
            if kind in (MouseEventType.SCROLL_UP, MouseEventType.SCROLL_DOWN):
                self.selection.clear_selection()
                return normal(event)
            if not self.selection.update_pointer((y - top, x - left), kind, event.button):
                return normal(event)
            self._invalidate()
            if kind is MouseEventType.MOUSE_DOWN:
                return normal(event)
            if kind is MouseEventType.MOUSE_UP:
                if self.selection.selection_bounds() is None:
                    return normal(event)
                text = self.selection.selected_text(get_line, height)
                if text.strip():
                    self._copy_selection(text)
            return None

        mouse_handlers.set_mouse_handler_for_range(left, right, top, bottom, handle)

    def _highlight_selection(self, screen: Screen, position: WritePosition) -> None:
        bounds = self.selection.selection_bounds()
        if bounds is None:
            return
        for y in range(bounds[0][0], bounds[1][0] + 1):
            start, end = self.selection.selection_span(y, bounds)
            row = screen.data_buffer[position.ypos + y]
            for x in range(position.width):
                cell = row[position.xpos + x]
                if cell.width and x < end and x + cell.width > start:
                    row[position.xpos + x] = Char(cell.char, f"{cell.style} class:transcript-selection")


class _ScrollableTextControl(FormattedTextControl):
    """Formatted text that consumes clicks and routes wheel events to the transcript."""

    def __init__(self, *args: Any, on_scroll: Any = None, on_select_outside: Any = None, **kwargs: Any) -> None:
        self._on_scroll = on_scroll
        self._on_select_outside = on_select_outside
        super().__init__(*args, **kwargs)

    def mouse_handler(self, mouse_event):  # type: ignore[no-untyped-def]
        if self._on_select_outside is not None and self._on_select_outside(mouse_event):
            return None
        if self._on_scroll is not None:
            if mouse_event.event_type is MouseEventType.SCROLL_UP:
                self._on_scroll(-3)
                return None
            if mouse_event.event_type is MouseEventType.SCROLL_DOWN:
                self._on_scroll(3)
                return None
        return None


class _InteractionControl(_ScrollableTextControl):
    """A fixed heading and footer around a selection-following option list."""

    def __init__(
        self,
        *args: Any,
        controller: Any,
        on_body_scroll: Any = None,
        theme_provider: Callable[[], TuiTheme] | None = None,
        **kwargs: Any,
    ) -> None:
        self._controller = controller
        self._on_body_scroll = on_body_scroll
        self._theme_provider = theme_provider
        self._option_offset = 0
        self._selection_context: Any = None
        self._render_cache: tuple[tuple[Any, ...], list[Any], int] | None = None
        super().__init__(*args, **kwargs)

    def preferred_width(self, max_available_width: int) -> int | None:
        # Layout always assigns full pane width; bypass FormattedTextControl's ANSI text() scan.
        return None

    def create_content(self, width: int, height: int | None = None) -> UIContent:
        controller = self._controller()
        if controller is None:
            self._render_cache = None
            self._selection_context = None
            return UIContent(get_line=lambda _i: [], line_count=0, show_cursor=False)
        theme = self._theme_provider() if self._theme_provider is not None else DEFAULT_THEME
        context = (getattr(controller, "_render_id", id(controller)), controller.index if controller else None, width)
        if context != self._selection_context:
            self._option_offset = 0
            self._selection_context = context
        key = interaction_render_key(controller, width, height or 1, self._option_offset, theme_key=theme.key)
        cached = self._render_cache
        if cached is not None and cached[0] == key:
            lines = cached[1]
            self._option_offset = cached[2]
        else:
            lines, self._option_offset = render_interaction_viewport_lines(
                controller, width, height or 1, self._option_offset, theme=theme,
            )
            final_key = interaction_render_key(controller, width, height or 1, self._option_offset, theme_key=theme.key)
            self._render_cache = (final_key, lines, self._option_offset)
        return UIContent(get_line=lines.__getitem__, line_count=len(lines), show_cursor=False)

    def mouse_handler(self, mouse_event):  # type: ignore[no-untyped-def]
        controller = self._controller()
        if controller is not None and getattr(controller, "has_body_overflow", False):
            if mouse_event.event_type is MouseEventType.SCROLL_UP:
                if self._on_body_scroll is not None:
                    self._on_body_scroll(-3)
                else:
                    controller.scroll_body(-3)
                return None
            if mouse_event.event_type is MouseEventType.SCROLL_DOWN:
                if self._on_body_scroll is not None:
                    self._on_body_scroll(3)
                else:
                    controller.scroll_body(3)
                return None
        return super().mouse_handler(mouse_event)


class _BackToBottomControl(_ScrollableTextControl):
    """Make the whole return-to-bottom hint clickable without stealing wheel events."""

    def __init__(self, *args: Any, on_click: Any, **kwargs: Any) -> None:
        self._on_click = on_click
        super().__init__(*args, **kwargs)

    def mouse_handler(self, mouse_event):  # type: ignore[no-untyped-def]
        if mouse_event.event_type is MouseEventType.MOUSE_DOWN and mouse_event.button is MouseButton.LEFT:
            self._on_click()
            return None
        return super().mouse_handler(mouse_event)


class _InlineCompletionControl(UIControl):
    """Borderless two-column inline slash command completion list rendered under the editor."""

    def __init__(
        self,
        *,
        buffer: Any,
        max_visible: int,
        on_accept: Callable[[], None],
        invalidate: Callable[[], None],
        terminal_rows: Callable[[], int],
        on_select_outside: Callable[[Any], bool] | None = None,
    ) -> None:
        self._buffer = buffer
        self.max_visible = max(1, int(max_visible))
        self._on_accept = on_accept
        self._invalidate = invalidate
        self._terminal_rows = terminal_rows
        self._on_select_outside = on_select_outside
        self._scroll_top = 0
        self._last_state: Any = None
        self._last_limit: int | None = None

    def _sync_state(self, state: Any) -> None:
        if state is not self._last_state:
            self._last_state = state
            self._scroll_top = 0

    def effective_limit(self) -> int:
        try:
            rows = int(self._terminal_rows())
        except Exception:  # noqa: BLE001
            rows = 30
        return min(self.max_visible, max(1, rows - 10))

    def move(self, delta: int) -> bool:
        """Move completion highlight clamped at list boundaries without mutating buffer text."""
        state = self._buffer.complete_state
        if state is None or not state.completions:
            return False
        self._sync_state(state)
        total = len(state.completions)
        current = 0 if state.complete_index is None else state.complete_index
        nxt = max(0, min(total - 1, current + delta))
        state.go_to_index(nxt)
        limit = min(total, self.effective_limit())
        if nxt < self._scroll_top:
            self._scroll_top = nxt
        elif nxt >= self._scroll_top + limit:
            self._scroll_top = nxt - limit + 1
        self._invalidate()
        return True

    def preferred_height(
        self,
        width: int,
        max_available_height: int,
        wrap_lines: bool,
        get_line_prefix: Any,
    ) -> int:
        state = self._buffer.complete_state
        if state is None or not state.completions:
            return 0
        total = len(state.completions)
        limit = min(total, self.effective_limit())
        rows = limit + (1 if total > limit else 0)
        return min(max_available_height, rows)

    def preferred_width(self, max_available_width: int) -> int | None:
        # Layout always assigns full pane width; bypass FormattedTextControl's ANSI text() scan.
        return None

    def create_content(self, width: int, height: int | None = None) -> UIContent:
        state = self._buffer.complete_state
        if state is None or not state.completions:
            self._last_state = None
            self._scroll_top = 0
            self._last_limit = None
            return UIContent(get_line=lambda _i: [], line_count=0, show_cursor=False)
        self._sync_state(state)
        selected = 0 if state.complete_index is None else state.complete_index
        limit = self.effective_limit()
        total = len(state.completions)
        if height is not None and height > 0:
            if height == 1:
                limit = 1
            elif total > height:
                limit = min(limit, max(1, height - 1))
            else:
                limit = min(limit, height)
        self._last_limit = min(total, limit)
        lines, self._scroll_top = format_completion_menu(
            state.completions,
            selected_index=selected,
            scroll_top=self._scroll_top,
            max_visible=limit,
            width=width,
        )
        if height is not None and height > 0 and len(lines) > height:
            lines = lines[:height]
        return UIContent(get_line=lines.__getitem__, line_count=len(lines), show_cursor=False)

    def mouse_handler(self, mouse_event):  # type: ignore[no-untyped-def]
        if self._on_select_outside is not None and self._on_select_outside(mouse_event):
            return None
        state = self._buffer.complete_state
        if state is None or not state.completions:
            return None
        if mouse_event.event_type is MouseEventType.SCROLL_UP:
            self.move(-1)
            return None
        if mouse_event.event_type is MouseEventType.SCROLL_DOWN:
            self.move(1)
            return None
        if mouse_event.event_type is MouseEventType.MOUSE_DOWN and mouse_event.button is MouseButton.LEFT:
            self._sync_state(state)
            total = len(state.completions)
            limit = min(total, self._last_limit if self._last_limit is not None else self.effective_limit())
            row = mouse_event.position.y
            if 0 <= row < limit and self._scroll_top + row < total:
                state.go_to_index(self._scroll_top + row)
                self._on_accept()
            elif row == limit and total > limit:
                below = total - (self._scroll_top + limit)
                self.move(1 if below > 0 else -1)
            return None
        return None


class _TranscriptControl(UIControl):
    """Expose cached transcript lines to prompt_toolkit without splitting them again."""

    def __init__(self, document: Any, cursor: Any, on_scroll: Any, on_select: Any, selected_line: Any) -> None:
        self._document = document
        self._active_document: Any = None
        self._cursor = cursor
        self._on_scroll = on_scroll
        self._on_select = on_select
        self._selected_line = selected_line

    @contextmanager
    def use_document(self, document: Any) -> Iterator[None]:
        previous = self._active_document
        self._active_document = document
        try:
            yield
        finally:
            self._active_document = previous

    def create_content(self, width: int, height: int) -> UIContent:
        document = self._active_document if self._active_document is not None else self._document()

        def get_line(row: int):
            # Lazy layout can shrink the document while prompt_toolkit is
            # still painting with the line count captured in this UIContent.
            if not 0 <= row < document.line_count:
                return []
            return self._selected_line(row, document.get_line(row))

        return UIContent(
            get_line=get_line,
            line_count=document.line_count,
            cursor_position=self._cursor(),
            show_cursor=False,
        )

    def preferred_height(self, width: int, max_available_height: int, wrap_lines: bool, get_line_prefix: Any) -> int:
        return min(max_available_height, self._document().line_count)

    def mouse_handler(self, mouse_event):  # type: ignore[no-untyped-def]
        if mouse_event.event_type is MouseEventType.SCROLL_UP:
            self._on_scroll(-3)
        elif mouse_event.event_type is MouseEventType.SCROLL_DOWN:
            self._on_scroll(3)
        elif mouse_event.event_type in {MouseEventType.MOUSE_DOWN, MouseEventType.MOUSE_MOVE, MouseEventType.MOUSE_UP}:
            self._on_select(mouse_event)
        return None


class _EditorScrollControl(BufferControl):
    """Input box: wheel scrolls the transcript instead of the empty editor."""

    def __init__(self, *args: Any, on_scroll: Any = None, on_select_outside: Any = None, **kwargs: Any) -> None:
        self._on_scroll = on_scroll
        self._on_select_outside = on_select_outside
        super().__init__(*args, **kwargs)

    def _visual_rows(self, width: int) -> Iterator[tuple[int, int]]:
        """Yield ranges of cursor positions, including the trailing cursor cell."""
        start = column = 0
        text = self.buffer.text
        for index, char in enumerate(text):
            if char == "\n":
                yield start, index + 1
                start, column = index + 1, 0
                continue
            cells = get_cwidth(Char.display_mappings.get(char, char))
            if column and column + cells > width:
                yield start, index
                start, column = index, 0
            column += cells
        if column >= width:
            yield start, len(text)
            start = len(text)
        yield start, len(text) + 1

    def visible_rows(self, width: int, maximum: int) -> int:
        return sum(1 for _ in islice(self._visual_rows(width), maximum))

    def move_vertical(self, direction: int, width: int) -> None:
        buffer = self.buffer
        rows = self._visual_rows(width)
        previous = None
        for start, end in rows:
            if buffer.cursor_position >= end:
                previous = (start, end)
                continue
            target = previous if direction < 0 else next(rows, None)
            if target is None:
                return
            preferred = buffer.preferred_column
            if preferred is None:
                preferred = sum(get_cwidth(Char.display_mappings.get(c, c))
                                for c in buffer.text[start:buffer.cursor_position])
            index, stop = target
            column = 0
            while index + 1 < stop:
                char = buffer.text[index]
                cells = get_cwidth(Char.display_mappings.get(char, char))
                if column + cells > preferred:
                    break
                column += cells
                index += 1
            buffer.cursor_position = index
            buffer.preferred_column = preferred
            return

    def mouse_handler(self, mouse_event):  # type: ignore[no-untyped-def]
        if self._on_select_outside is not None and self._on_select_outside(mouse_event):
            return None
        if self._on_scroll is not None and mouse_event.event_type in {
            MouseEventType.SCROLL_UP, MouseEventType.SCROLL_DOWN,
        }:
            self._on_scroll(-3 if mouse_event.event_type is MouseEventType.SCROLL_UP else 3)
            return None
        return super().mouse_handler(mouse_event)


class _PastedContentProcessor(Processor):
    """为输入块标记添加样式，保持编辑文本和光标位置不变。"""

    def __init__(self, draft: PastedContentDraft | SkillDraft, style: str = "pasted-content") -> None:
        self._draft = draft
        self._style = style

    def apply_transformation(self, transformation_input: TransformationInput) -> Transformation:
        fragments = transformation_input.fragments
        plain = "".join(fragment[1] for fragment in fragments)
        ranges: list[tuple[int, int]] = []
        for label in self._draft.labels:
            if not label:
                continue
            pos = 0
            while (index := plain.find(label, pos)) >= 0:
                ranges.append((index, index + len(label)))
                pos = index + len(label)
        if not ranges:
            return Transformation(fragments)
        styled = []
        index = 0
        for fragment in fragments:
            style, text, *rest = fragment
            for char in text:
                char_style = style + " class:" + self._style if any(
                    start <= index < end for start, end in ranges
                ) else style
                styled.append((char_style, char, *rest))
                index += 1
        return Transformation(styled)


class _TranscriptWindow(Window):
    """Transcript viewport whose scroll offset is authoritative, not cursor-derived.

    prompt_toolkit's scrollers only ever move ``vertical_scroll`` far enough to keep
    a cursor visible. Disguising the scroll anchor as a cursor therefore left the
    viewport stuck: ``max(previous_scroll, ...)`` blocked downward movement and
    ``min(..., get_max_vertical_scroll())`` blocked upward movement, so the
    viewport barely responded in either direction. This window computes the offset
    outright and skips the cursor-chasing arithmetic entirely.
    """

    def __init__(self, *args: Any, viewport: Any = None, scroll_offset: Any = None, **kwargs: Any) -> None:
        self._viewport = viewport
        self._scroll_offset = scroll_offset
        super().__init__(*args, **kwargs)

    def _scroll(self, ui_content: Any, width: int, height: int) -> None:
        self.horizontal_scroll = 0
        self.vertical_scroll_2 = 0
        maximum = max(0, ui_content.line_count - height)
        if self._scroll_offset is not None:
            self.vertical_scroll = self._scroll_offset(maximum)
        else:
            self.vertical_scroll = self._viewport.transcript_offset(maximum) if self._viewport is not None else maximum


class _TurnTranscriptWindow(_TranscriptWindow):
    """Allocate a pinned prompt using the actual viewport size on each paint."""

    def __init__(self, *args: Any, document: Any, theme_provider: Callable[[], TuiTheme] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._document = document
        self._theme_provider = theme_provider
        self.preview: list[tuple[str, str]] = []
        self._preview_window = Window(
            _ScrollableTextControl(lambda: self.preview, on_scroll=self._viewport.scroll_transcript),
            style="class:pinned-turn", wrap_lines=False,
        )

    def write_to_screen(self, screen, mouse_handlers, write_position, parent_style, erase_bg, z_index):
        pos = write_position
        document = self._document()
        if hasattr(self._viewport, "sync_document"):
            self._viewport.sync_document(document)
        anchor = self._viewport.transcript_anchor
        direction = self._viewport.consume_scroll_direction() if hasattr(self._viewport, "consume_scroll_direction") else 0
        if hasattr(document, "ensure_viewport"):
            delta = document.ensure_viewport(anchor, pos.height, scroll_direction=direction)
            if anchor is not None and delta and hasattr(self._viewport, "adjust_anchor"):
                self._viewport.adjust_anchor(delta)
            self._viewport.transcript_line_count = document.line_count
        maximum = max(0, document.line_count - pos.height)
        anchor = self._viewport.transcript_anchor
        top = maximum if anchor is None else min(anchor, maximum)
        if hasattr(self._viewport, "record_unit_anchor"):
            self._viewport.record_unit_anchor(document, top)
        self.preview = []
        pinned = document.pinned_turn_at(top) if (pos.height > 1 and hasattr(document, "pinned_turn_at")) else None
        self._viewport.transcript_line_count = document.line_count
        if pinned is not None:
            summary, turns_before = pinned
            label = f"{turns_before} before" if turns_before else "current"
            line = _truncate_cells(f"{label} {EDITOR_PROMPT}{summary}", pos.width)
            theme = self._theme_provider() if self._theme_provider is not None else DEFAULT_THEME
            label_style = to_ptk_style(theme.tokens.pinned_turn_label)
            self.preview = [(label_style, line[:len(label)]), ("", line[len(label):])]
            self._preview_window.write_to_screen(
                screen, mouse_handlers, WritePosition(pos.xpos, pos.ypos, pos.width, 1),
                parent_style, erase_bg, z_index,
            )
            pos = WritePosition(pos.xpos, pos.ypos + 1, pos.width, pos.height - 1)
            if anchor is None and hasattr(self._viewport, "record_unit_anchor"):
                self._viewport.record_unit_anchor(document, max(0, document.line_count - pos.height))
        if hasattr(self.content, "use_document"):
            with self.content.use_document(document):
                super().write_to_screen(screen, mouse_handlers, pos, parent_style, erase_bg, z_index)
        else:
            super().write_to_screen(screen, mouse_handlers, pos, parent_style, erase_bg, z_index)
