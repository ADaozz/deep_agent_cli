"""Native prompt_toolkit layout for the auxiliary pane."""

from __future__ import annotations

from bisect import bisect_left
from datetime import datetime

from prompt_toolkit.layout import HSplit, VSplit, Window
from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.mouse_events import MouseEventType
from prompt_toolkit.utils import get_cwidth
from rich.markdown import Markdown
from rich.padding import Padding

from agent.cli.formatting import _truncate_cells
from agent.cli.theme import CompanionPalette, to_ptk_style, to_rich_style
from agent.cli.viewport import RenderUnit, RenderedUnit, VirtualDocument, VirtualRenderer, render_rich_unit

from agent.companion.chart import ACTIVITY_HEIGHT
from agent.companion.monitor import format_bytes, format_rate, sparkline
from agent.companion.pixel_icon import (
    ICON_HEIGHT,
    ICON_WIDTH,
    behavior_hud,
    render_pixel_icon,
)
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


NARROW_BANNER_THRESHOLD = 40
MAX_SERVICE_PANEL_ROWS = 12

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
    """Return the auxiliary width and banner height in terminal cells."""
    if columns < 120 or rows < 32:
        return 0, 0
    width = round(columns * 0.28)
    inner_w = max(0, width - 4)
    use_icon = inner_w >= NARROW_BANNER_THRESHOLD and (rows - editor_bottom_rows) >= 36
    return width, ICON_HEIGHT if use_icon else 2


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


def _fit_cell_width(spans: list[tuple[str, str]], width: int) -> list[tuple[str, str]]:
    """Truncate or right-pad a list of styled spans to exact terminal cell ``width``."""
    if width <= 0:
        return []
    out: list[tuple[str, str]] = []
    used = 0
    for style, text in spans:
        if used >= width:
            break
        w = get_cwidth(text)
        if used + w <= width:
            out.append((style, text))
            used += w
        else:
            clipped = _truncate_cells(text, width - used)
            if clipped:
                out.append((style, clipped))
                used += get_cwidth(clipped)
            break
    if used < width:
        out.append(("", " " * (width - used)))
    return out


def _mini_bar(value: float | None, width: int) -> str:
    if width <= 0:
        return ""
    if value is None:
        return "░" * width
    ratio = min(1.0, max(0.0, float(value) / 100.0))
    filled = min(width, max(0, round(width * ratio)))
    return "█" * filled + "░" * (width - filled)


def _format_ports(row, *, include_forward: bool = True) -> str:
    fwd_by_remote: dict[int, list[int]] = {}
    for local_port, remote_port in getattr(row, "forwarded_ports", ()) or ():
        fwd_by_remote.setdefault(int(remote_port), []).append(int(local_port))
    tokens: list[str] = []
    for port in getattr(row, "ports", ()) or ():
        lports = fwd_by_remote.get(int(port)) if include_forward else None
        if lports:
            tokens.append(f":{port}→{lports[0]}")
        else:
            tokens.append(f":{port}")
    return " ".join(tokens)


def _service_key(row) -> str:
    key = getattr(row, "key", None)
    if isinstance(key, str) and key:
        return key
    target = getattr(row, "target", "local")
    host_pid = getattr(row, "host_pid", getattr(row, "pid", 0))
    started = getattr(row, "started", "0")
    return f"{target}:{host_pid}:{started}"


class ServiceRows(UIControl):
    """Full-width clickable SERVICES list with compact rows and up to 2 expanded 4-dim cards."""

    def __init__(self, companion, *, theme_provider=None):
        self.companion = companion
        self._theme_provider = theme_provider
        self._row_keys: list[str | None] = []
        self._scroll = 0
        self._max_scroll = 0

    def _palette(self) -> CompanionPalette:
        return self._theme_provider() if self._theme_provider is not None else _DEFAULT_COMPANION_PALETTE

    def _expanded_set(self) -> set[str]:
        if hasattr(self.companion, "expanded_service_keys"):
            return set(self.companion.expanded_service_keys())
        return set()

    def desired_height(self) -> int:
        items = getattr(self.companion, "services", ()) or ()
        if not items:
            return 2
        expanded = self._expanded_set()
        body_rows = sum(4 if _service_key(r) in expanded else 1 for r in items)
        return min(MAX_SERVICE_PANEL_ROWS, 1 + body_rows)

    def _compact_row(self, row, width: int, p: CompanionPalette) -> list[tuple[str, str]]:
        count = getattr(row, "proc_count", 1) or 1
        ext = bool(getattr(row, "external", False))
        cnt_tag = f"×{count}" if count > 1 else ""
        ext_tag = "*" if ext else ""
        ports = _format_ports(row, include_forward=True)

        vram = getattr(row, "vram_bytes", None)
        gpu_pct = getattr(row, "gpu_pct", None)
        cpu_pct = getattr(row, "cpu_pct", None)
        ram_bytes = getattr(row, "ram_bytes", None)

        metric_parts: list[str] = []
        if ports:
            metric_parts.append(ports)
        if vram is not None or gpu_pct is not None:
            if gpu_pct is not None:
                metric_parts.append(f"G{gpu_pct}%")
            if vram is not None:
                metric_parts.append(format_bytes(vram))
            elif ram_bytes is not None:
                metric_parts.append(format_bytes(ram_bytes))
        else:
            if cpu_pct is not None:
                metric_parts.append(f"C{cpu_pct:.0f}%")
            if ram_bytes is not None:
                metric_parts.append(format_bytes(ram_bytes))
            elif not ports:
                is_ssh = str(getattr(row, "target", "local")).startswith("ssh:")
                pid_str = f"ssh:{row.pid}" if is_ssh else (f"ns:{row.pid}" if row.sandbox else f"PID {row.pid}")
                metric_parts.append(pid_str)

        detail_raw = " ".join(metric_parts)
        detail = _truncate_cells(detail_raw, max(6, width // 2 + 4))
        name_budget = max(4, width - get_cwidth(detail) - 3)
        name_text = _truncate_cells(f"{ext_tag}{row.name}{cnt_tag}", name_budget)
        left = [(p.accent if ext else p.muted, "▸ "), (p.text, name_text)]
        right = [(p.accent if vram is not None else p.muted, detail)] if detail else []
        return aligned(left, right, width)

    def _expanded_card(self, row, width: int, p: CompanionPalette) -> list[list[tuple[str, str]]]:
        key = _service_key(row)
        count = getattr(row, "proc_count", 1) or 1
        ext = bool(getattr(row, "external", False))
        cnt_tag = f"×{count}" if count > 1 else ""
        ext_tag = "*" if ext else ""
        is_ssh = str(getattr(row, "target", "local")).startswith("ssh:")
        pid_str = f"ssh:{row.pid}" if is_ssh else (f"ns:{row.pid}" if row.sandbox else f"#{row.pid}")
        ports = _format_ports(row, include_forward=True)
        meta_raw = f"{pid_str} {ports}".strip()
        badge = "[PIN]"
        right_text = f"{meta_raw} {badge}".strip()
        right_str = _truncate_cells(right_text, max(8, width - 8))
        name_budget = max(4, width - get_cwidth(right_str) - 3)
        head_left = [(p.accent, "▾ "), (p.text, _truncate_cells(f"{ext_tag}{row.name}{cnt_tag}", name_budget))]
        head_right = [(p.muted, meta_raw + " "), (p.accent, badge)] if get_cwidth(right_text) <= width - 7 else [(p.accent, badge)]
        line0 = aligned(head_left, head_right, width)

        # Adaptive column split: left metric + bar + sparkline │ right companion metric
        div_w = 3  # " │ "
        right_w = max(11, min(17, (width - div_w) * 40 // 100))
        left_w = max(14, width - div_w - right_w)
        spark_w = 0 if left_w < 20 else (4 if left_w < 25 else (6 if left_w < 30 else 8))
        bar_w = max(4, min(8, left_w - 11 - (spark_w + 1 if spark_w else 0)))

        history_map = getattr(self.companion, "service_history", {}) or {}
        hist = list(history_map.get(key, ()))
        cpu_hist = [pt[0] for pt in hist]
        gpu_hist = [pt[1] for pt in hist]

        # Line 1: CPU + sparkline │ RAM
        cpu_pct = getattr(row, "cpu_pct", None)
        cpu_num = "  …" if cpu_pct is None else (f"{cpu_pct:3.0f}%" if cpu_pct < 1000 else f"{cpu_pct:.0f}%")
        cpu_bar = _mini_bar(min(100.0, cpu_pct) if cpu_pct is not None else None, bar_w)
        cpu_sp = f" {sparkline(cpu_hist, spark_w, ceiling=100.0)}" if spark_w else ""
        left1: list[tuple[str, str]] = [
            (p.accent, "CPU "),
            (p.accent if cpu_pct is not None else p.muted, f"[{cpu_bar}]"),
            (p.text, f" {cpu_num}"),
        ]
        if cpu_sp:
            left1.append((p.muted, cpu_sp))

        ram_bytes = getattr(row, "ram_bytes", None)
        ram_pct = getattr(row, "ram_pct", None)
        ram_val = format_bytes(ram_bytes)
        if ram_pct is not None and right_w >= 14:
            ram_val = f"{ram_val} {ram_pct:.0f}%"
        right1 = [(p.accent, "RAM "), (p.text if ram_bytes is not None else p.muted, ram_val)]
        line1 = _fit_cell_width(left1, left_w) + [(p.border, " │ ")] + _fit_cell_width(right1, right_w)

        # Line 2: GPU + sparkline │ VRAM
        gpu_pct = getattr(row, "gpu_pct", None)
        vram = getattr(row, "vram_bytes", None)
        vram_tot = getattr(row, "vram_total_bytes", None)
        has_gpu = gpu_pct is not None or vram is not None
        gpu_bar_val: float | None = float(gpu_pct) if gpu_pct is not None else (
            100.0 * vram / vram_tot if (vram is not None and vram_tot) else None
        )
        gpu_num = " --" if not has_gpu else (f"{gpu_pct:3d}%" if gpu_pct is not None else "  …")
        gpu_bar = _mini_bar(gpu_bar_val, bar_w)
        gpu_sp = f" {sparkline(gpu_hist, spark_w, ceiling=100.0)}" if (spark_w and has_gpu) else ""
        left2: list[tuple[str, str]] = [
            (p.accent if has_gpu else p.muted, "GPU "),
            (p.accent if gpu_bar_val is not None else p.muted, f"[{gpu_bar}]"),
            (p.text if has_gpu else p.muted, f" {gpu_num}"),
        ]
        if gpu_sp:
            left2.append((p.muted, gpu_sp))

        if vram is not None and vram_tot:
            full_vram = f"{format_bytes(vram)}/{format_bytes(vram_tot)}"
            if get_cwidth(full_vram) + 4 <= right_w:
                vram_text = full_vram
            else:
                used_g = vram / (1024**3)
                tot_g = vram_tot / (1024**3)
                vram_text = (
                    f"{used_g:.0f}/{tot_g:.0f}G"
                    if tot_g >= 1.0
                    else f"{format_bytes(vram).rstrip('GMK')}/{format_bytes(vram_tot)}"
                )
        elif vram is not None:
            vram_text = format_bytes(vram)
        else:
            vram_text = "--"
        right2 = [(p.accent if has_gpu else p.muted, "VRM "), (p.text if vram is not None else p.muted, vram_text)]
        line2 = _fit_cell_width(left2, left_w) + [(p.border, " │ ")] + _fit_cell_width(right2, right_w)

        # Line 3: Disk I/O throughput │ Cumulative R/W
        io_r = getattr(row, "io_read_bps", None)
        io_w = getattr(row, "io_write_bps", None)
        io_rt = getattr(row, "io_read_total", None)
        io_wt = getattr(row, "io_write_total", None)
        has_io = any(v is not None for v in (io_r, io_w, io_rt, io_wt))
        if not has_io:
            io_left_str = "N/A"
            io_right_str = "--"
        else:
            if left_w >= 23:
                io_left_str = f"R:{format_rate(io_r)} W:{format_rate(io_w)}"
            else:
                tot_bps = (io_r or 0.0) + (io_w or 0.0) if (io_r is not None or io_w is not None) else None
                io_left_str = format_rate(tot_bps)
            io_right_str = f"{format_bytes(io_rt)}/{format_bytes(io_wt)}"
        left3 = [(p.accent if has_io else p.muted, "I/O "), (p.text if has_io else p.muted, io_left_str)]
        right3 = [(p.muted, "Σ "), (p.text if has_io else p.muted, io_right_str)]
        line3 = _fit_cell_width(left3, left_w) + [(p.border, " │ ")] + _fit_cell_width(right3, right_w)

        return [line0, line1, line2, line3]

    def draw(self, width: int, height: int) -> list[list[tuple[str, str]]]:
        p = self._palette()
        items = getattr(self.companion, "services", ()) or ()
        connected = getattr(self.companion, "telemetry_connected", True)
        watches = getattr(self.companion, "watches", ()) or ()
        expanded = self._expanded_set()

        heading = "SERVICES · OFFLINE" if not connected else "SERVICES"
        if not connected:
            subtitle = "SSH disconnected"
        else:
            pin_note = f" · {len(expanded)}/2 pin" if items else ""
            subtitle = f"{len(items)} running{pin_note}"
        header_line = aligned(
            [(p.accent, _truncate_cells(heading, max(8, width - 10)))],
            [(p.muted, _truncate_cells(subtitle, max(6, width - 10)))],
            width,
        )

        body_lines: list[list[tuple[str, str]]] = []
        body_keys: list[str | None] = []
        if not items:
            if not connected:
                hint = "Remote monitoring paused"
            elif watches:
                hint = f"Watching: {', '.join(watches)} (waiting…)"
            else:
                hint = "No active services (/watch <pid|name>)"
            body_lines.append([(p.muted, _truncate_cells(hint, width))])
            body_keys.append(None)
        else:
            for row in items:
                key = _service_key(row)
                if key in expanded:
                    card = self._expanded_card(row, width, p)
                    body_lines.extend(card)
                    body_keys.extend([key] * len(card))
                else:
                    body_lines.append(self._compact_row(row, width, p))
                    body_keys.append(key)

        body_capacity = max(0, height - 1)
        self._max_scroll = max(0, len(body_lines) - body_capacity)
        self._scroll = min(self._max_scroll, max(0, self._scroll))
        visible_body = body_lines[self._scroll : self._scroll + body_capacity]
        visible_keys = body_keys[self._scroll : self._scroll + body_capacity]

        self._row_keys = [None, *visible_keys]
        return [header_line, *visible_body]

    def create_content(self, width, height):
        try:
            lines = self.draw(width, height)
        except Exception:
            lines = [[(self._palette().muted, "Unavailable")]]
            self._row_keys = [None]
        return UIContent(
            get_line=lambda i: lines[i], line_count=len(lines), show_cursor=False
        )

    def mouse_handler(self, event):
        if event.event_type in (MouseEventType.SCROLL_UP, MouseEventType.SCROLL_DOWN):
            delta = -1 if event.event_type == MouseEventType.SCROLL_UP else 1
            nxt = min(self._max_scroll, max(0, self._scroll + delta))
            if nxt != self._scroll:
                self._scroll = nxt
                self.companion.invalidate()
            return None
        if event.event_type == MouseEventType.MOUSE_UP:
            row_y = event.position.y
            if 0 <= row_y < len(self._row_keys):
                key = self._row_keys[row_y]
                if key is not None and hasattr(self.companion, "toggle_expand"):
                    self.companion.toggle_expand(key)
        return None


def _is_ssh_companion(companion) -> bool:
    if hasattr(companion, "is_remote_ssh"):
        return bool(companion.is_remote_ssh())
    if str(getattr(companion, "telemetry_target", "local") or "").startswith("ssh:"):
        return True
    if hasattr(companion, "target_header"):
        override = companion.target_header()
        return bool(override and str(override[0]).startswith("SSH"))
    return False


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
    def _prepare_entry(
        stamp,
        speaker,
        message,
        palette: CompanionPalette = _DEFAULT_COMPANION_PALETTE,
        companion_label: str = "玲音",
    ):
        if speaker == "Status" or message is None:
            return (stamp, speaker, message, None, palette, companion_label)
        user = speaker == "You"
        bubble = palette.user_bubble if user else palette.lain_bubble
        style = to_rich_style("", fg=palette.text, bg=bubble)
        renderable = Padding(Markdown(message), (0, 1), style=style)
        return (stamp, speaker, message, renderable, palette, companion_label)

    @staticmethod
    def _rasterize_entry(prepared, width: int) -> RenderedUnit:
        stamp, speaker, message, renderable, palette, companion_label = prepared
        if speaker == "Status":
            text = "" if message is None else " ".join(message.split())
            rows = ChatRows._wrap_muted(f"{stamp} | INFO     | {text}", width, muted=palette.muted)
            return RenderedUnit([], len(rows), tuple(rows))
        user = speaker == "You"
        name = {"You": "你", "Lain": companion_label}.get(speaker, speaker)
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
        companion_label = "Muko Aoi" if _is_ssh_companion(c) else "玲音"
        if self._last_palette is not None and self._last_palette != palette:
            self._renderer.clear()
        self._last_palette = palette
        key = (c.session_generation, c.log_sequence, len(c.logs), preview, palette, companion_label)
        if key == self._units_key:
            return self._units, self._sequences
        units: list[RenderUnit] = []
        sequences: list[int] = []
        first = c.log_sequence - len(c.logs) + 1
        for sequence, (stamp, speaker, message) in enumerate(c.logs, first):
            est = 1 if speaker == "Status" or message is None else max(2, message.count("\n") + 2)
            units.append(RenderUnit(
                key=("log", c.session_generation, sequence),
                fingerprint=(stamp, speaker, message, palette, companion_label),
                prepare=lambda st=stamp, sp=speaker, msg=message, pal=palette, lbl=companion_label: self._prepare_entry(st, sp, msg, pal, lbl),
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
                fingerprint=(stamp, speaker, message, palette, companion_label),
                prepare=lambda st=stamp, sp=speaker, msg=message, pal=palette, lbl=companion_label: self._prepare_entry(st, sp, msg, pal, lbl),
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

    def active_icon() -> str:
        if hasattr(companion, "active_icon_name"):
            return str(companion.active_icon_name())
        return "aoi" if _is_ssh_companion(companion) else "lain"

    def banner_height() -> int:
        w, avail_h = companion.geometry()
        if w >= NARROW_BANNER_THRESHOLD and avail_h >= ICON_HEIGHT:
            return ICON_HEIGHT
        return 2

    def banner(w, h):
        if hasattr(companion, "_advance_behavior"):
            companion._advance_behavior()
        p = pal()
        kaomoji, hud_label, phrase = behavior_hud(getattr(companion, "behavior", "idle"))
        is_ssh = _is_ssh_companion(companion)
        icon_name = active_icon()
        target = str(getattr(companion, "telemetry_target", "local") or "local")
        connected = bool(getattr(companion, "telemetry_connected", True))
        if target.startswith("ssh:"):
            alias = target.removeprefix("ssh:")
        elif is_ssh:
            rt = current_header_env()[0]
            alias = rt.removeprefix("SSH·").split()[0] if rt.startswith("SSH·") else "remote"
        else:
            alias = ""
        mode_text = f"SSH·{alias}" + ("" if connected else " [OFF]") if is_ssh else "LOCAL"
        hud_prefix = "AOI" if is_ssh else "NAVI"
        items = getattr(companion, "services", ()) or ()
        expanded_n = len(companion.expanded_service_keys()) if hasattr(companion, "expanded_service_keys") else 0
        link_state = str(getattr(companion, "connection", "STARTING") or "STARTING")

        # Wide banner: 24x24 TrueColor half-block pixel icon (12 rows) + vertically centered HUD.
        if w >= NARROW_BANNER_THRESHOLD and h >= ICON_HEIGHT:
            icon_rows = render_pixel_icon(icon_name, bg=p.background)
            gap = "  " if w >= ICON_WIDTH + 18 else " "
            info_w = max(4, w - ICON_WIDTH - len(gap))
            proc_text = f"{len(items)} svc · {expanded_n}/2 pin" if items else "0 active"
            hud_core: list[list[tuple[str, str]]] = [
                [(p.accent, _truncate_cells(f"{hud_prefix} // {hud_label}", info_w))],
                [(p.text, _truncate_cells(phrase, info_w))],
                [(p.border, "╌" * min(info_w, 24))],
                [(p.muted, "MODE "), (p.accent if is_ssh else p.text, _truncate_cells(mode_text, max(2, info_w - 5)))],
                [(p.muted, "PROC "), (p.text, _truncate_cells(proc_text, max(2, info_w - 5)))],
                [(p.muted, "LINK "), (p.accent if link_state == "CONNECTED" else p.muted, _truncate_cells(link_state, max(2, info_w - 5)))],
                [(p.muted, _truncate_cells("click svc · /watch", info_w))],
            ]
            top_pad = max(0, (ICON_HEIGHT - len(hud_core)) // 2)
            hud_lines: list[list[tuple[str, str]]] = [[] for _ in range(top_pad)] + hud_core
            out: list[list[tuple[str, str]]] = []
            for idx in range(ICON_HEIGHT):
                left_spans = icon_rows[idx] if idx < len(icon_rows) else [("", " " * ICON_WIDTH)]
                right_spans = hud_lines[idx] if idx < len(hud_lines) else []
                out.append([*left_spans, ("", gap), *right_spans])
            return out

        # Narrow fallback: compact 2-line Kaomoji HUD (Scheme A).
        top_right = [(p.accent if is_ssh else p.muted, mode_text)]
        top_left = [(p.accent, _truncate_cells(f"{kaomoji} {hud_prefix} // {hud_label}", max(8, w - get_cwidth(mode_text) - 1)))]
        svc_badge = f"{len(items)} svc" if items else link_state
        bot_left = [(p.text, _truncate_cells(phrase, max(6, w - get_cwidth(svc_badge) - 1)))]
        bot_right = [(p.muted, svc_badge)]
        return [
            aligned(top_left, top_right, w),
            aligned(bot_left, bot_right, w),
        ]

    def resource_width(index):
        # Three one-cell dividers, with one cell of padding on either side.
        width = max(0, companion.geometry()[0] - 9)
        base, remainder = divmod(width, 4)
        return base + (index < remainder)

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

    def git_line(w, h):
        p = pal()
        g = git_summary()
        detail = g.label().removeprefix("⎇ ") or "No repository"
        avail = max(4, w - 5)
        if g.available and get_cwidth(detail) > avail:
            branch, _, state = detail.rpartition(" · ")
            room = avail - get_cwidth(state) - 3
            detail = f"{_truncate_cells(branch, room)} · {state}" if room > 0 else state
        return [[(p.accent, "GIT  "), (p.muted if g.error else p.text, _truncate_cells(detail, avail))]]

    def separator():
        return Window(width=1, char="│", style=lambda: pal().border)

    def chat_header(w, h):
        target_name = "Muko Aoi" if _is_ssh_companion(companion) else "Lain"
        return [[(pal().accent, f"Talk TO {target_name}")]]

    local_runtime = detect_runtime_environment()
    local_distribution = host_distribution()
    time_placeholder = "0000-00-00 00:00:00"

    def current_header_env() -> tuple[str, str]:
        override = companion.target_header() if hasattr(companion, "target_header") else None
        if override is not None:
            return override
        return local_runtime, local_distribution

    def _persona_titles() -> tuple[str, str]:
        if _is_ssh_companion(companion):
            return "Muko Aoi", "Aoi"
        return "Lain Iwakura", "Lain"

    def header_height():
        runtime, distribution = current_header_env()
        full_name, _ = _persona_titles()
        suffix = f" · {distribution}" if distribution else ""
        full_width = (
            get_cwidth(f"Companion Agent [ {full_name} ]") + 1
            + get_cwidth(f"{time_placeholder} · {runtime}{suffix}")
        )
        return 2 if distribution and companion.geometry()[0] < full_width else 1

    def header(w, h):
        p = pal()
        runtime, distribution = current_header_env()
        full_name, short_name = _persona_titles()
        suffix = f" · {distribution}" if distribution else ""
        full_width = (
            get_cwidth(f"Companion Agent [ {full_name} ]") + 1
            + get_cwidth(f"{time_placeholder} · {runtime}{suffix}")
        )
        title = [(p.accent, "Companion Agent"), (p.text, f" [ {full_name} ]")]
        now = datetime.now(companion.timezone).strftime("%Y-%m-%d %H:%M:%S")
        context = f"{now} · {runtime}"
        if w >= full_width:
            return [aligned(title, [(p.muted, context + suffix)], w)]
        rows = []
        for heading in (title, [(p.accent, full_name)], [(p.accent, short_name)]):
            if sum(get_cwidth(text) for _, text in heading) + 1 + get_cwidth(context) <= w:
                rows.append(aligned(heading, [(p.muted, context)], w))
                break
        else:
            short_runtime = "容器" if runtime == "container" else runtime
            rows.append(aligned([(p.accent, short_name)], [(p.muted, f"{now}·{short_runtime}")], w))
        if distribution:
            rows.append(aligned([], [(p.muted, _truncate_cells(distribution, w))], w))
        return rows

    def heatmap_rows(w, h):
        return chart.draw(w, ACTIVITY_HEIGHT)

    def heatmap_height():
        return len(chart.draw(companion.geometry()[0], ACTIVITY_HEIGHT))

    service_rows = ServiceRows(companion, theme_provider=theme_provider)
    chat_rows = ChatRows(companion, theme_provider=theme_provider)

    content = HSplit(
        [
            Window(Rows(header, muted=muted_color), height=header_height),
            rule(lambda: pal().accent),
            Window(Rows(banner, muted=muted_color), height=banner_height),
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
            Window(Rows(git_line, muted=muted_color), height=1),
            rule(lambda: pal().border),
            Window(service_rows, height=service_rows.desired_height),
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
    pane.service_rows = service_rows  # type: ignore[attr-defined]
    return pane
