"""Native prompt_toolkit layout for the auxiliary pane."""

from bisect import bisect_left
from datetime import datetime

from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.layout import HSplit, VSplit, Window, WindowAlign
from prompt_toolkit.layout.controls import FormattedTextControl, UIContent, UIControl
from prompt_toolkit.mouse_events import MouseEventType
from prompt_toolkit.utils import get_cwidth
from rich.markdown import Markdown
from rich.padding import Padding

from agent.cli.formatting import _truncate_cells
from agent.cli.theme import CompanionPalette, to_ptk_style, to_rich_style
from agent.cli.viewport import RenderUnit, RenderedUnit, VirtualDocument, VirtualRenderer, render_rich_unit

from agent.companion.chart import ACTIVITY_HEIGHT
from agent.companion.theme import (
    ACCENT,
    BACKGROUND,
    BORDER,
    LAIN_BUBBLE,
    MUTED,
    TEXT,
    USER_BUBBLE,
)
from agent.execution.environment import detect_runtime_environment, host_distribution


_DEFAULT_COMPANION_PALETTE = CompanionPalette(
    background=BACKGROUND,
    border=BORDER,
    accent=ACCENT,
    muted=MUTED,
    text=TEXT,
    lain_bubble=LAIN_BUBBLE,
    user_bubble=USER_BUBBLE,
)


def geometry(columns: int, rows: int, *, editor_bottom_rows: int = 0) -> tuple[int, int]:
    """Return the auxiliary width and animation height in terminal cells."""
    if columns < 120 or rows < 32:
        return 0, 0
    width = round(columns * 0.28)
    capacity = rows - 25 - editor_bottom_rows
    height = min(capacity, round((rows - 2) * 0.36))
    if height >= 12:
        height = min(height, capacity - 2)
    # Leave room for the expanded service list, full heatmap, chat and editor padding.
    detail_rows = 3 if capacity >= 7 else 2
    return width, max(1, min(height - 1, capacity - detail_rows - 1))


class Rows(UIControl):
    def __init__(self, draw, scroll=None, *, muted=None):
        self.draw = draw
        self.scroll = scroll
        self._muted = muted

    def create_content(self, width, height):
        try:
            lines = self.draw(width, height)
        except Exception:
            color = self._muted() if callable(self._muted) else (self._muted or MUTED)
            lines = [[(color, "Unavailable")]]
        return UIContent(
            get_line=lambda i: lines[i], line_count=len(lines), show_cursor=False
        )

    def mouse_handler(self, event):
        if self.scroll and event.event_type in (
            MouseEventType.SCROLL_UP,
            MouseEventType.SCROLL_DOWN,
        ):
            self.scroll(-1 if event.event_type == MouseEventType.SCROLL_UP else 1)
        return None


def rule(style=BORDER):
    return Window(height=1, char="─", style=style)


def aligned(left, right, width):
    size = sum(get_cwidth(s) for _, s in left + right)
    if size > width:
        return left
    return [*left, ("", " " * (width - size)), *right]


class ChatRows(Rows):
    """Keep the first visible wrapped line anchored across appends, eviction, and resize.

    Reuses the shared `VirtualRenderer` / `VirtualDocument` engine from
    `agent.cli.viewport` so sidebar resizing stays O(viewport) and Markdown
    parsing is cached across width changes.
    """

    def __init__(self, companion, *, theme_provider=None):
        super().__init__(self.visible_lines, self.scroll_lines, muted=lambda: self._palette().muted)
        self.companion = companion
        self._theme_provider = theme_provider
        self._renderer = VirtualRenderer(render_fn=self._rasterize_entry)
        self._units_key = None
        self._units: tuple[RenderUnit, ...] = ()
        self._sequences: tuple[int, ...] = ()
        self._last_doc: VirtualDocument | None = None
        self._last_palette: CompanionPalette | None = None
        self.top = self.maximum = 0

    def _palette(self) -> CompanionPalette:
        return self._theme_provider() if self._theme_provider is not None else _DEFAULT_COMPANION_PALETTE

    def invalidate_theme(self) -> None:
        self._renderer.clear()
        self._units_key = None
        self._last_doc = None
        self._last_palette = None

    @staticmethod
    def _prepare_entry(stamp, speaker, message, palette: CompanionPalette = _DEFAULT_COMPANION_PALETTE):
        if speaker == "Status" or message is None:
            return (stamp, speaker, message, None, palette)
        user = speaker == "You"
        bubble = palette.user_bubble if user else palette.lain_bubble
        style = to_rich_style("", fg=palette.text, bg=bubble)
        renderable = Padding(Markdown(message), (0, 1), style=style)
        return (stamp, speaker, message, renderable, palette)

    @staticmethod
    def _rasterize_entry(prepared, width: int) -> RenderedUnit:
        stamp, speaker, message, renderable, palette = prepared
        if speaker == "Status":
            text = "" if message is None else " ".join(message.split())
            rows = ChatRows._wrap_muted(f"{stamp} | INFO     | {text}", width, muted=palette.muted)
            return RenderedUnit([], len(rows), tuple(rows))
        user = speaker == "You"
        name = {"You": "你", "Lain": "玲音"}.get(speaker, speaker)
        suffix = stamp if stamp.startswith("·") else f"· {stamp[:5]}"
        label = [(palette.accent if speaker in ("You", "Lain") else palette.muted, f"{name} {suffix}")]
        rows = [aligned([], label, width) if user else label]
        if renderable is not None:
            unit = render_rich_unit(renderable, max(4, width))
            body = [list(unit.get_line(i)) for i in range(unit.line_count)]
            if user and body:
                size = max(sum(get_cwidth(text) for _, text in line) for line in body)
                indent = " " * max(0, width - size)
                body = [[("", indent), *line] for line in body]
            rows.extend(body)
        return RenderedUnit([], len(rows), tuple(rows))

    def _build_units(self, preview, palette: CompanionPalette):
        c = self.companion
        if self._last_palette is not None and self._last_palette != palette:
            self._renderer.clear()
        self._last_palette = palette
        key = (c.session_generation, c.log_sequence, len(c.logs), preview, palette)
        if key == self._units_key:
            return self._units, self._sequences
        units: list[RenderUnit] = []
        sequences: list[int] = []
        first = c.log_sequence - len(c.logs) + 1
        for sequence, (stamp, speaker, message) in enumerate(c.logs, first):
            est = 1 if speaker == "Status" or message is None else max(2, message.count("\n") + 2)
            units.append(RenderUnit(
                key=("log", c.session_generation, sequence),
                fingerprint=(stamp, speaker, message, palette),
                prepare=lambda st=stamp, sp=speaker, msg=message, pal=palette: self._prepare_entry(st, sp, msg, pal),
                layout=lambda model, _w: model,
                estimated_lines=est,
                meta=sequence,
            ))
            sequences.append(sequence)
        if preview is not None:
            stamp, speaker, message = preview
            preview_seq = c.log_sequence + 1
            est = 1 if message is None else max(2, message.count("\n") + 2)
            units.append(RenderUnit(
                key=("preview", c.session_generation, preview_seq),
                fingerprint=(stamp, speaker, message, palette),
                prepare=lambda st=stamp, sp=speaker, msg=message, pal=palette: self._prepare_entry(st, sp, msg, pal),
                layout=lambda model, _w: model,
                estimated_lines=est,
                meta=preview_seq,
            ))
            sequences.append(preview_seq)
        self._units_key = key
        self._units = tuple(units)
        self._sequences = tuple(sequences)
        return self._units, self._sequences

    def visible_lines(self, width, height):
        c = self.companion
        palette = self._palette()
        preview = c.chat_preview()
        units, sequences = self._build_units(preview, palette)
        doc = self._renderer.build_document(units, width, lazy=True)
        self._last_doc = doc
        if not units:
            self.maximum = self.top = 0
            if height:
                return [[(palette.muted, _truncate_cells("Watching current session...", width))]]
            return []

        if c.anchor is None:
            doc.ensure_viewport(None, height, overscan=10)
            self.maximum = max(0, doc.line_count - height)
            self.top = self.maximum
        else:
            seq, local_row = c.anchor
            unit_idx = bisect_left(sequences, seq)
            if unit_idx < len(sequences):
                doc.materialize_unit(unit_idx)
                if sequences[unit_idx] == seq:
                    row_in_unit = min(max(0, local_row), max(0, doc.unit_height(unit_idx) - 1))
                else:
                    row_in_unit = 0
                desired = doc.unit_start(unit_idx) + row_in_unit
            else:
                desired = max(0, doc.line_count - height)
            delta = doc.ensure_viewport(desired, height, overscan=10)
            desired = max(0, desired + delta)
            self.maximum = max(0, doc.line_count - height)
            self.top = min(self.maximum, desired)

        end = min(doc.line_count, self.top + height)
        return [list(doc.get_line(row)) for row in range(self.top, end)]

    @staticmethod
    def _wrap_muted(text: str, width: int, *, muted: str = MUTED) -> list[list[tuple[str, str]]]:
        """Plain muted lines for Status/log entries (no Markdown bubble)."""
        width = max(1, width)
        rows: list[list[tuple[str, str]]] = []
        for paragraph in text.splitlines() or [""]:
            if not paragraph:
                rows.append([(muted, "")])
                continue
            line, used = [], 0
            for char in paragraph:
                char_width = get_cwidth(char)
                if line and used + char_width > width:
                    rows.append([(muted, "".join(line))])
                    line, used = [], 0
                line.append(char)
                used += char_width
            if line:
                rows.append([(muted, "".join(line))])
        return rows or [[(muted, "")]]

    @staticmethod
    def _message_rows(stamp, speaker, message, width, palette: CompanionPalette = _DEFAULT_COMPANION_PALETTE):
        prepared = ChatRows._prepare_entry(stamp, speaker, message, palette)
        unit = ChatRows._rasterize_entry(prepared, width)
        return [list(unit.get_line(i)) for i in range(unit.line_count)]

    def scroll_lines(self, direction):
        top = min(self.maximum, max(0, self.top + direction * 3))
        doc = self._last_doc
        if top == self.maximum or doc is None or doc.line_count == 0:
            self.companion.anchor = None
        else:
            unit_index = doc.unit_index_at(top)
            sequence = doc.unit_at_index(unit_index).meta
            local_row = top - doc.unit_start(unit_index)
            self.companion.anchor = (sequence, local_row)
        self.companion.invalidate()


def build_panel(companion, git_summary, chart, editor, *, footer_rows, theme_provider=None):
    def pal() -> CompanionPalette:
        return theme_provider() if theme_provider is not None else _DEFAULT_COMPANION_PALETTE

    def muted_color() -> str:
        return pal().muted

    def status(w, h):
        return [[(pal().accent, companion.behavior.upper())]]

    def resource_width(index):
        # Three one-cell dividers, with one cell of padding on either side.
        width = max(0, companion.geometry()[0] - 9)
        base, remainder = divmod(width, 4)
        return base + (index < remainder)

    def workspace_left_width():
        # CPU, GPU, the first divider and the three spaces before the second divider.
        return resource_width(0) + resource_width(1) + 4

    def resource(index, name):
        def draw(w, h):
            p = pal()
            color = p.accent
            value = companion.metrics[index]
            capacity = max(0, w - 2)
            filled = (
                0
                if value is None
                else min(capacity, max(0, round(capacity * value / 100)))
            )
            bar = "[" + "█" * filled + "░" * (capacity - filled) + "]"
            percent = "N/A" if value is None else f"{value}%"
            if w < 8:
                return [[(color, name)], [(p.text, percent)]]
            return [aligned([(color, name)], [(p.text, percent)], w), [(color, bar)]]

        return Window(Rows(draw, muted=muted_color), width=lambda: resource_width(index))

    def git(w, h):
        p = pal()
        g = git_summary()
        detail = g.label().removeprefix("⎇ ") or "No repository"
        if g.available and get_cwidth(detail) > w:
            branch, _, state = detail.rpartition(" · ")
            room = w - get_cwidth(state) - 3
            detail = f"{_truncate_cells(branch, room)} · {state}" if room > 0 else state
        return [[(p.accent, "GIT")], [(p.muted if g.error else p.text, _truncate_cells(detail, w))]]

    def service_rows(w, h):
        p = pal()
        items = companion.services
        connected = getattr(companion, "telemetry_connected", True)
        target = getattr(companion, "telemetry_target", "local")
        heading = "SERVICES · OFFLINE" if not connected else "SERVICES"
        subtitle = "SSH disconnected" if not connected else f"{len(items)} running"
        lines = [[(p.accent, _truncate_cells(heading, w))], [(p.muted if not connected else p.text, _truncate_cells(subtitle, w))]]
        for row in items[:max(0, h - 2)]:
            is_ssh = str(getattr(row, "target", "local")).startswith("ssh:")
            if is_ssh:
                pid = f"ssh:{row.pid}"
            else:
                pid = f"{'ns:' if row.sandbox else 'PID '}{row.pid}"
            fwd_by_remote: dict[int, list[int]] = {}
            for local_port, remote_port in getattr(row, "forwarded_ports", ()) or ():
                fwd_by_remote.setdefault(int(remote_port), []).append(int(local_port))
            port_tokens = []
            for port in row.ports:
                lports = fwd_by_remote.get(int(port))
                if lports:
                    port_tokens.append(f" :{port}→{lports[0]}")
                else:
                    port_tokens.append(f" :{port}")
            ports = "".join(port_tokens)
            if not row.sandbox and get_cwidth(row.name + " " + pid + ports) > w:
                pid = str(row.pid)
            detail = _truncate_cells(pid + ports, w - 2)
            label = _truncate_cells(row.name, w - get_cwidth(detail) - 1)
            lines.append(aligned([(p.text, label)], [(p.muted, detail)], w))
        return lines

    def separator():
        return Window(width=1, char="│", style=lambda: pal().border)

    workspace = VSplit(
        [
            Window(Rows(git, muted=muted_color), width=workspace_left_width),
            separator(),
            Window(width=1),
            Window(Rows(service_rows, muted=muted_color)),
        ],
        height=lambda: 2 + min(len(companion.services), 3 if companion.geometry()[1] >= 5 else 2),
    )

    def chat_header(w, h):
        return [[(pal().accent, "Talk TO Lain")]]

    local_runtime = detect_runtime_environment()
    local_distribution = host_distribution()
    time_placeholder = "0000-00-00 00:00:00"

    def current_header_env() -> tuple[str, str]:
        override = companion.target_header() if hasattr(companion, "target_header") else None
        if override is not None:
            return override
        return local_runtime, local_distribution

    def header_height():
        runtime, distribution = current_header_env()
        suffix = f" · {distribution}" if distribution else ""
        full_width = (
            get_cwidth("Companion Agent [ Lain Iwakura ]") + 1
            + get_cwidth(f"{time_placeholder} · {runtime}{suffix}")
        )
        return 2 if distribution and companion.geometry()[0] < full_width else 1

    def header(w, h):
        p = pal()
        runtime, distribution = current_header_env()
        suffix = f" · {distribution}" if distribution else ""
        full_width = (
            get_cwidth("Companion Agent [ Lain Iwakura ]") + 1
            + get_cwidth(f"{time_placeholder} · {runtime}{suffix}")
        )
        title = [(p.accent, "Companion Agent"), (p.text, " [ Lain Iwakura ]")]
        now = datetime.now(companion.timezone).strftime("%Y-%m-%d %H:%M:%S")
        context = f"{now} · {runtime}"
        if w >= full_width:
            return [aligned(title, [(p.muted, context + suffix)], w)]
        rows = []
        for heading in (title, [(p.accent, "Lain Iwakura")], [(p.accent, "Lain")]):
            if sum(get_cwidth(text) for _, text in heading) + 1 + get_cwidth(context) <= w:
                rows.append(aligned(heading, [(p.muted, context)], w))
                break
        else:
            short_runtime = "容器" if runtime == "container" else runtime
            rows.append(aligned([(p.accent, "Lain")], [(p.muted, f"{now}·{short_runtime}")], w))
        if distribution:
            rows.append(aligned([], [(p.muted, _truncate_cells(distribution, w))], w))
        return rows

    def heatmap_rows(w, h):
        return chart.draw(w, ACTIVITY_HEIGHT)

    def heatmap_height():
        return len(chart.draw(companion.geometry()[0], ACTIVITY_HEIGHT))

    def portrait_frame():
        p = pal()
        accent, muted = p.accent, p.muted
        return FormattedText([
            (accent if style == ACCENT else (muted if style == MUTED else style), text)
            for style, text in companion.frame
        ])

    chat_rows = ChatRows(companion, theme_provider=theme_provider)

    content = HSplit(
        [
            Window(Rows(header, muted=muted_color), height=header_height),
            rule(lambda: pal().accent),
            Window(
                FormattedTextControl(portrait_frame),
                height=lambda: companion.geometry()[1],
            ),
            Window(Rows(status, muted=muted_color), height=1, align=WindowAlign.CENTER),
            rule(lambda: pal().accent),
            VSplit(
                [
                    resource(0, "CPU"),
                    separator(),
                    resource(1, "GPU"),
                    separator(),
                    resource(2, "RAM"),
                    separator(),
                    resource(3, "DISK"),
                ],
                height=2,
                padding=1,
            ),
            rule(lambda: pal().accent),
            workspace,
            rule(lambda: pal().accent),
            Window(Rows(heatmap_rows, muted=muted_color), height=heatmap_height),
            rule(lambda: pal().accent),
            Window(Rows(chat_header, muted=muted_color), height=1),
            Window(chat_rows),
            editor,
            Window(height=footer_rows),
        ]
    )
    pane = VSplit(
        [Window(width=2), content, Window(width=2)],
        width=lambda: companion.geometry()[0] + 4,
        style=lambda: to_ptk_style("", bg=pal().background, fg=pal().text),
    )
    pane.chat_rows = chat_rows  # type: ignore[attr-defined]
    return pane
