"""Native prompt_toolkit layout for the auxiliary pane."""

from __future__ import annotations

from bisect import bisect_left
from datetime import datetime

from prompt_toolkit.layout import Dimension, HSplit, VSplit, Window
from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.mouse_events import MouseEventType
from prompt_toolkit.utils import get_cwidth
from rich.markdown import Markdown
from rich.padding import Padding

from agent.cli.formatting import _truncate_cells
from agent.cli.theme import CompanionPalette, to_ptk_style, to_rich_style
from agent.cli.viewport import RenderUnit, RenderedUnit, VirtualDocument, VirtualRenderer, render_rich_unit
from agent.companion.avatar import Avatar
from agent.companion.chart import ACTIVITY_HEIGHT
from agent.companion.config import ACCENT, BACKGROUND, BORDER, LAIN_BUBBLE, MUTED, TEXT, USER_BUBBLE
from agent.companion.monitor import format_bytes, format_rate, sparkline
from agent.companion.pixel_icon import ICON_HEIGHT, ICON_WIDTH, behavior_hud
from agent.execution.environment import detect_runtime_environment, host_distribution

NARROW_BANNER_THRESHOLD = 40
MAX_SERVICE_PANEL_ROWS = 12
SERVICE_CARD_ROWS = 4
_DEFAULT_COMPANION_PALETTE = CompanionPalette(
    background=BACKGROUND, border=BORDER, accent=ACCENT, muted=MUTED,
    text=TEXT, lain_bubble=LAIN_BUBBLE, user_bubble=USER_BUBBLE,
)


def geometry(columns: int, rows: int, *, editor_bottom_rows: int = 0) -> tuple[int, int]:
    if columns < 120 or rows < 32:
        return 0, 0
    width = round(columns * 0.28)
    use_icon = max(0, width - 4) >= NARROW_BANNER_THRESHOLD and (rows - editor_bottom_rows) >= 36
    return width, ICON_HEIGHT if use_icon else 2


class Rows(UIControl):
    def __init__(self, draw, scroll=None, *, muted=None) -> None:
        self.draw, self.scroll, self._muted = draw, scroll, muted

    def create_content(self, width, height):
        try:
            lines = self.draw(width, height)
        except Exception:
            color = self._muted() if callable(self._muted) else (self._muted or MUTED)
            lines = [[(color, "Unavailable")]]
        return UIContent(get_line=lambda i: lines[i], line_count=len(lines), show_cursor=False)

    def mouse_handler(self, event):
        if self.scroll and event.event_type in (MouseEventType.SCROLL_UP, MouseEventType.SCROLL_DOWN):
            self.scroll(-1 if event.event_type == MouseEventType.SCROLL_UP else 1)
        return None


def rule(style=BORDER):
    return Window(height=1, char="─", style=style)


def aligned(left, right, width):
    size = sum(get_cwidth(s) for _, s in left + right)
    return left if size > width else [*left, ("", " " * (width - size)), *right]


def _fit_cell_width(spans: list[tuple[str, str]], width: int) -> list[tuple[str, str]]:
    if width <= 0:
        return []
    out, used = [], 0
    for style, text in spans:
        if used >= width:
            break
        w = get_cwidth(text)
        if used + w <= width:
            out.append((style, text))
            used += w
        else:
            if clipped := _truncate_cells(text, width - used):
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
    filled = min(width, max(0, round(width * min(1.0, max(0.0, float(value) / 100.0)))))
    return "█" * filled + "░" * (width - filled)


def _format_ports(row, *, include_forward: bool = True) -> str:
    fwd: dict[int, list[int]] = {}
    for lp, rp in getattr(row, "forwarded_ports", ()) or ():
        fwd.setdefault(int(rp), []).append(int(lp))
    return " ".join(
        f":{p}→{lps[0]}" if (include_forward and (lps := fwd.get(int(p)))) else f":{p}"
        for p in getattr(row, "ports", ()) or ()
    )


def _service_key(row) -> str:
    if isinstance(key := getattr(row, "key", None), str) and key:
        return key
    return f"{getattr(row, 'target', 'local')}:{getattr(row, 'host_pid', getattr(row, 'pid', 0))}:{getattr(row, 'started', '0')}"


class ServiceRows(UIControl):
    """Full-width clickable SERVICES list with compact rows and up to 2 expanded 4-dim cards."""

    def __init__(self, companion, *, theme_provider=None) -> None:
        self.companion, self._theme_provider = companion, theme_provider
        self._row_keys: list[str | None] = []
        self._scroll = self._max_scroll = 0

    def _palette(self) -> CompanionPalette:
        return self._theme_provider() if self._theme_provider is not None else _DEFAULT_COMPANION_PALETTE

    def _expanded_set(self) -> set[str]:
        return set(self.companion.expanded_service_keys()) if hasattr(self.companion, "expanded_service_keys") else set()

    @staticmethod
    def _body_height(items, expanded):
        return len(items) + (SERVICE_CARD_ROWS - 1) * len(expanded)

    def desired_height(self) -> int:
        if not getattr(self.companion, "telemetry_connected", True):
            return 1
        items = getattr(self.companion, "services", ()) or ()
        return min(MAX_SERVICE_PANEL_ROWS, 1 + self._body_height(items, self._expanded_set()))

    def _compact_row(self, row, width: int, p: CompanionPalette) -> list[tuple[str, str]]:
        count, ext = getattr(row, "proc_count", 1) or 1, bool(getattr(row, "external", False))
        ports = _format_ports(row, include_forward=True)
        vram, gpu_pct, cpu_pct, ram = (getattr(row, k, None) for k in ("vram_bytes", "gpu_pct", "cpu_pct", "ram_bytes"))
        parts: list[str] = [ports] if ports else []
        if vram is not None or gpu_pct is not None:
            if gpu_pct is not None:
                parts.append(f"G{gpu_pct}%")
            if vram is not None or ram is not None:
                parts.append(format_bytes(vram if vram is not None else ram))
        else:
            if cpu_pct is not None:
                parts.append(f"C{cpu_pct:.0f}%")
            if ram is not None:
                parts.append(format_bytes(ram))
            elif not ports:
                is_ssh = str(getattr(row, "target", "local")).startswith("ssh:")
                parts.append(f"ssh:{row.pid}" if is_ssh else (f"ns:{row.pid}" if row.sandbox else f"PID {row.pid}"))
        detail = _truncate_cells(" ".join(parts), max(6, width // 2 + 4))
        name = _truncate_cells(f"{'*' if ext else ''}{row.name}{f'×{count}' if count > 1 else ''}", max(4, width - get_cwidth(detail) - 3))
        return aligned([(p.accent if ext else p.muted, "▸ "), (p.text, name)], [(p.accent if vram is not None else p.muted, detail)] if detail else [], width)

    def _expanded_card(self, row, width: int, p: CompanionPalette) -> list[list[tuple[str, str]]]:
        key = _service_key(row)
        count, ext = getattr(row, "proc_count", 1) or 1, bool(getattr(row, "external", False))
        is_ssh = str(getattr(row, "target", "local")).startswith("ssh:")
        pid_str = f"ssh:{row.pid}" if is_ssh else (f"ns:{row.pid}" if row.sandbox else f"#{row.pid}")
        meta_raw = f"{pid_str} {_format_ports(row, include_forward=True)}".strip()
        right_text = f"{meta_raw} [PIN]".strip()
        name_budget = max(4, width - get_cwidth(_truncate_cells(right_text, max(8, width - 8))) - 3)
        head_left = [(p.accent, "▾ "), (p.text, _truncate_cells(f"{'*' if ext else ''}{row.name}{f'×{count}' if count > 1 else ''}", name_budget))]
        head_right = [(p.muted, meta_raw + " "), (p.accent, "[PIN]")] if get_cwidth(right_text) <= width - 7 else [(p.accent, "[PIN]")]
        line0 = aligned(head_left, head_right, width)

        right_w = max(11, min(17, (width - 3) * 40 // 100))
        left_w = max(14, width - 3 - right_w)
        spark_w = 0 if left_w < 20 else (4 if left_w < 25 else (6 if left_w < 30 else 8))
        bar_w = max(4, min(8, left_w - 11 - (spark_w + 1 if spark_w else 0)))
        hist = list((getattr(self.companion, "service_history", {}) or {}).get(key, ()))

        def _row(l_spans, r_spans):
            return _fit_cell_width(l_spans, left_w) + [(p.border, " │ ")] + _fit_cell_width(r_spans, right_w)

        cpu_pct = getattr(row, "cpu_pct", None)
        cpu_num = "  …" if cpu_pct is None else (f"{cpu_pct:3.0f}%" if cpu_pct < 1000 else f"{cpu_pct:.0f}%")
        left1 = [(p.accent, "CPU "), (p.accent if cpu_pct is not None else p.muted, f"[{_mini_bar(min(100.0, cpu_pct) if cpu_pct is not None else None, bar_w)}]"), (p.text, f" {cpu_num}")]
        if spark_w:
            left1.append((p.muted, f" {sparkline([pt[0] for pt in hist], spark_w, ceiling=100.0)}"))
        ram_bytes, ram_pct = getattr(row, "ram_bytes", None), getattr(row, "ram_pct", None)
        ram_val = format_bytes(ram_bytes) + (f" {ram_pct:.0f}%" if ram_pct is not None and right_w >= 14 else "")
        line1 = _row(left1, [(p.accent, "RAM "), (p.text if ram_bytes is not None else p.muted, ram_val)])

        gpu_pct, vram, vram_tot = getattr(row, "gpu_pct", None), getattr(row, "vram_bytes", None), getattr(row, "vram_total_bytes", None)
        has_gpu = gpu_pct is not None or vram is not None
        gpu_val = float(gpu_pct) if gpu_pct is not None else (100.0 * vram / vram_tot if (vram is not None and vram_tot) else None)
        gpu_num = " --" if not has_gpu else (f"{gpu_pct:3d}%" if gpu_pct is not None else "  …")
        left2 = [(p.accent if has_gpu else p.muted, "GPU "), (p.accent if gpu_val is not None else p.muted, f"[{_mini_bar(gpu_val, bar_w)}]"), (p.text if has_gpu else p.muted, f" {gpu_num}")]
        if spark_w and has_gpu:
            left2.append((p.muted, f" {sparkline([pt[1] for pt in hist], spark_w, ceiling=100.0)}"))
        if vram is not None and vram_tot:
            full_vram = f"{format_bytes(vram)}/{format_bytes(vram_tot)}"
            if get_cwidth(full_vram) + 4 <= right_w:
                vram_text = full_vram
            else:
                ug, tg = vram / (1024**3), vram_tot / (1024**3)
                vram_text = f"{ug:.0f}/{tg:.0f}G" if tg >= 1.0 else f"{format_bytes(vram).rstrip('GMK')}/{format_bytes(vram_tot)}"
        else:
            vram_text = format_bytes(vram) if vram is not None else "--"
        line2 = _row(left2, [(p.accent if has_gpu else p.muted, "VRM "), (p.text if vram is not None else p.muted, vram_text)])

        io_r, io_w, io_rt, io_wt = (getattr(row, k, None) for k in ("io_read_bps", "io_write_bps", "io_read_total", "io_write_total"))
        has_io = any(v is not None for v in (io_r, io_w, io_rt, io_wt))
        if not has_io:
            io_l, io_r_txt = "N/A", "--"
        else:
            io_l = f"R:{format_rate(io_r)} W:{format_rate(io_w)}" if left_w >= 23 else format_rate((io_r or 0.0) + (io_w or 0.0) if (io_r is not None or io_w is not None) else None)
            io_r_txt = f"{format_bytes(io_rt)}/{format_bytes(io_wt)}"
        line3 = _row([(p.accent if has_io else p.muted, "I/O "), (p.text if has_io else p.muted, io_l)], [(p.muted, "Σ "), (p.text if has_io else p.muted, io_r_txt)])
        return [line0, line1, line2, line3]

    def draw(self, width: int, height: int) -> list[list[tuple[str, str]]]:
        p = self._palette()
        connected = getattr(self.companion, "telemetry_connected", True)
        items = (getattr(self.companion, "services", ()) or ()) if connected else ()
        watches = getattr(self.companion, "watches", ())
        expanded = self._expanded_set() if items else set()
        if not connected:
            status, color = "SSH disconnected", p.failed
        elif items:
            status, color = f"{len(items)} running", p.text
            if expanded:
                status += f" · {len(expanded)}/2 pin"
        elif watches:
            status, color = "Waiting · " + ", ".join(watches), p.accent
        else:
            status, color = "Idle · /watch", p.muted
        header_line = aligned([(p.accent, "Services")], [(color, _truncate_cells(status, width - 9))], width)
        cap = max(0, height - 1)
        self._max_scroll = max(0, self._body_height(items, expanded) - cap)
        self._scroll = min(self._max_scroll, max(0, self._scroll))
        lines, self._row_keys = [header_line], [None]
        skip = self._scroll
        for row in items:
            if len(lines) >= height:
                break
            key = _service_key(row)
            size = SERVICE_CARD_ROWS if key in expanded else 1
            if skip >= size:
                skip -= size
                continue
            card = self._expanded_card(row, width, p) if key in expanded else [self._compact_row(row, width, p)]
            visible = card[skip:skip + height - len(lines)]
            lines.extend(visible)
            self._row_keys.extend([key] * len(visible))
            skip = 0
        return lines

    def create_content(self, width, height):
        try:
            lines = self.draw(width, height)
        except Exception:
            lines, self._row_keys = [[(self._palette().muted, "Unavailable")]], [None]
        return UIContent(get_line=lambda i: lines[i], line_count=len(lines), show_cursor=False)

    def mouse_handler(self, event):
        if event.event_type in (MouseEventType.SCROLL_UP, MouseEventType.SCROLL_DOWN):
            nxt = min(self._max_scroll, max(0, self._scroll + (-1 if event.event_type == MouseEventType.SCROLL_UP else 1)))
            if nxt != self._scroll:
                self._scroll = nxt
                self.companion.invalidate()
        elif event.event_type == MouseEventType.MOUSE_UP and 0 <= event.position.y < len(self._row_keys):
            if (key := self._row_keys[event.position.y]) is not None and hasattr(self.companion, "toggle_expand"):
                self.companion.toggle_expand(key)
        return None


def _is_ssh_companion(companion) -> bool:
    if hasattr(companion, "is_remote_ssh"):
        return bool(companion.is_remote_ssh())
    if str(getattr(companion, "telemetry_target", "local") or "").startswith("ssh:"):
        return True
    override = companion.target_header() if hasattr(companion, "target_header") else None
    return bool(override and str(override[0]).startswith("SSH"))


class ChatRows(Rows):
    def __init__(self, companion, *, theme_provider=None) -> None:
        super().__init__(self.visible_lines, self.scroll_lines, muted=lambda: self._palette().muted)
        self.companion, self._theme_provider = companion, theme_provider
        self._renderer = VirtualRenderer(render_fn=self._rasterize_entry)
        self._units_key = self._last_doc = self._last_palette = None
        self._units: tuple[RenderUnit, ...] = ()
        self._sequences: tuple[int, ...] = ()
        self.top = self.maximum = 0

    def _palette(self) -> CompanionPalette:
        return self._theme_provider() if self._theme_provider is not None else _DEFAULT_COMPANION_PALETTE

    def invalidate_theme(self) -> None:
        self._renderer.clear()
        self._units_key = self._last_doc = self._last_palette = None

    @staticmethod
    def _prepare_entry(stamp, speaker, message, palette: CompanionPalette = _DEFAULT_COMPANION_PALETTE, companion_label: str = "玲音"):
        if speaker == "Status" or message is None:
            return (stamp, speaker, message, None, palette, companion_label)
        bubble = palette.user_bubble if speaker == "You" else palette.lain_bubble
        return (stamp, speaker, message, Padding(Markdown(message), (0, 1), style=to_rich_style("", fg=palette.text, bg=bubble)), palette, companion_label)

    @staticmethod
    def _rasterize_entry(prepared, width: int) -> RenderedUnit:
        stamp, speaker, message, renderable, palette, companion_label = prepared
        if speaker == "Status":
            rows = ChatRows._wrap_muted(f"{stamp} | INFO     | {'' if message is None else ' '.join(message.split())}", width, muted=palette.muted)
            return RenderedUnit([], len(rows), tuple(rows))
        user = speaker == "You"
        name = {"You": "你", "Lain": companion_label}.get(speaker, speaker)
        label = [(palette.accent if speaker in ("You", "Lain") else palette.muted, f"{name} {stamp if stamp.startswith('·') else f'· {stamp[:5]}'}")]
        rows = [aligned([], label, width) if user else label]
        if renderable is not None:
            unit = render_rich_unit(renderable, max(4, width))
            body = [list(unit.get_line(i)) for i in range(unit.line_count)]
            if user and body:
                indent = " " * max(0, width - max(sum(get_cwidth(t) for _, t in line) for line in body))
                body = [[("", indent), *line] for line in body]
            rows.extend(body)
        return RenderedUnit([], len(rows), tuple(rows))

    def _build_units(self, preview, palette: CompanionPalette):
        c = self.companion
        label = "Muko Aoi" if _is_ssh_companion(c) else "玲音"
        if self._last_palette is not None and self._last_palette != palette:
            self._renderer.clear()
        self._last_palette = palette
        key = (c.session_generation, c.log_sequence, len(c.logs), preview, palette, label)
        if key == self._units_key:
            return self._units, self._sequences
        units, sequences = [], []
        first = c.log_sequence - len(c.logs) + 1
        entries = [("log", seq, st, sp, msg) for seq, (st, sp, msg) in enumerate(c.logs, first)]
        if preview is not None:
            entries.append(("preview", c.log_sequence + 1, *preview))
        for kind, seq, st, sp, msg in entries:
            est = 1 if (sp == "Status" or msg is None) else max(2, msg.count("\n") + 2)
            units.append(RenderUnit(
                key=(kind, c.session_generation, seq), fingerprint=(st, sp, msg, palette, label),
                prepare=lambda s=st, p=sp, m=msg, pal=palette, lb=label: self._prepare_entry(s, p, m, pal, lb),
                layout=lambda model, _w: model, estimated_lines=est, meta=seq,
            ))
            sequences.append(seq)
        self._units_key, self._units, self._sequences = key, tuple(units), tuple(sequences)
        return self._units, self._sequences

    def visible_lines(self, width, height):
        c, palette = self.companion, self._palette()
        units, sequences = self._build_units(c.chat_preview(), palette)
        doc = self._renderer.build_document(units, width, lazy=True)
        self._last_doc = doc
        if not units:
            self.maximum = self.top = 0
            return []
        if c.anchor is None:
            doc.ensure_viewport(None, height, overscan=10)
            self.maximum = self.top = max(0, doc.line_count - height)
        else:
            seq, local_row = c.anchor
            idx = bisect_left(sequences, seq)
            if idx < len(sequences):
                doc.materialize_unit(idx)
                row_in_unit = min(max(0, local_row), max(0, doc.unit_height(idx) - 1)) if sequences[idx] == seq else 0
                desired = doc.unit_start(idx) + row_in_unit
            else:
                desired = max(0, doc.line_count - height)
            desired = max(0, desired + doc.ensure_viewport(desired, height, overscan=10))
            self.maximum = max(0, doc.line_count - height)
            self.top = min(self.maximum, desired)
        return [list(doc.get_line(r)) for r in range(self.top, min(doc.line_count, self.top + height))]

    @staticmethod
    def _wrap_muted(text: str, width: int, *, muted: str = MUTED) -> list[list[tuple[str, str]]]:
        width, rows = max(1, width), []
        for para in text.splitlines() or [""]:
            if not para:
                rows.append([(muted, "")])
                continue
            line, used = [], 0
            for ch in para:
                cw = get_cwidth(ch)
                if line and used + cw > width:
                    rows.append([(muted, "".join(line))])
                    line, used = [], 0
                line.append(ch)
                used += cw
            if line:
                rows.append([(muted, "".join(line))])
        return rows or [[(muted, "")]]

    @staticmethod
    def _message_rows(stamp, speaker, message, width, palette: CompanionPalette = _DEFAULT_COMPANION_PALETTE):
        unit = ChatRows._rasterize_entry(ChatRows._prepare_entry(stamp, speaker, message, palette), width)
        return [list(unit.get_line(i)) for i in range(unit.line_count)]

    def scroll_lines(self, direction) -> None:
        top, doc = min(self.maximum, max(0, self.top + direction * 3)), self._last_doc
        if top == self.maximum or doc is None or doc.line_count == 0:
            self.companion.anchor = None
        else:
            ui = doc.unit_index_at(top)
            self.companion.anchor = (doc.unit_at_index(ui).meta, top - doc.unit_start(ui))
        self.companion.invalidate()


def build_panel(companion, git_summary, chart, editor, *, footer_rows, theme_provider=None):
    avatar = Avatar()
    pal = lambda: theme_provider() if theme_provider is not None else _DEFAULT_COMPANION_PALETTE  # noqa: E731
    muted_color = lambda: pal().muted  # noqa: E731
    local_runtime, local_distribution = detect_runtime_environment(), host_distribution()
    time_placeholder = "0000-00-00 00:00:00"

    def _header_env() -> tuple[str, str]:
        override = companion.target_header() if hasattr(companion, "target_header") else None
        return override if override is not None else (local_runtime, local_distribution)

    def _persona_titles() -> tuple[str, str]:
        return ("Muko Aoi", "Aoi") if _is_ssh_companion(companion) else ("Lain Iwakura", "Lain")

    def _banner_height() -> int:
        w, avail_h = companion.geometry()
        return ICON_HEIGHT if w >= NARROW_BANNER_THRESHOLD and avail_h >= ICON_HEIGHT else 2

    def _banner(w, h):
        if hasattr(companion, "_advance_behavior"):
            companion._advance_behavior()
        p = pal()
        kaomoji, hud_label, phrase = behavior_hud(getattr(companion, "behavior", "idle"))
        is_ssh = _is_ssh_companion(companion)
        icon_name = str(companion.active_icon_name()) if hasattr(companion, "active_icon_name") else ("aoi" if is_ssh else "lain")
        target, connected = str(getattr(companion, "telemetry_target", "local") or "local"), bool(getattr(companion, "telemetry_connected", True))
        if target.startswith("ssh:"):
            alias = target.removeprefix("ssh:")
        elif is_ssh:
            rt = _header_env()[0]
            alias = rt.removeprefix("SSH·").split()[0] if rt.startswith("SSH·") else "remote"
        else:
            alias = ""
        mode_text = f"SSH·{alias}{'' if connected else ' [OFF]'}" if is_ssh else "LOCAL"
        hud_prefix = "AOI" if is_ssh else "NAVI"
        link_state = str(getattr(companion, "connection", "STARTING") or "STARTING")
        if w >= NARROW_BANNER_THRESHOLD and h >= ICON_HEIGHT:
            icon_rows = avatar.rows(icon_name, getattr(companion, "behavior", "idle"), p.background)
            gap = "  " if w >= ICON_WIDTH + 18 else " "
            info_w = max(4, w - ICON_WIDTH - len(gap))
            heading = f"{hud_prefix} // {hud_label}"
            hud_core = [
                [(p.accent, heading if get_cwidth(heading) <= info_w else hud_label)],
                [(p.text, _truncate_cells(phrase, info_w))],
                [(p.border, "╌" * min(info_w, 24))],
                [(p.muted, "MODE "), (p.accent if is_ssh else p.text, _truncate_cells(mode_text, max(2, info_w - 5)))],
                [(p.muted, "LINK "), (p.accent if link_state == "CONNECTED" else p.muted, _truncate_cells(link_state, max(2, info_w - 5)))],
            ]
            hud_lines = [[] for _ in range(max(0, (ICON_HEIGHT - len(hud_core)) // 2))] + hud_core
            return [
                [*(icon_rows[i] if i < len(icon_rows) else [("", " " * ICON_WIDTH)]), ("", gap), *(hud_lines[i] if i < len(hud_lines) else [])]
                for i in range(ICON_HEIGHT)
            ]
        heading = f"{kaomoji} {hud_prefix} // {hud_label}"
        if get_cwidth(heading + mode_text) >= w:
            heading = f"{kaomoji} {hud_label}"
        mode = _truncate_cells(mode_text, w - get_cwidth(heading) - 1)
        return [
            aligned([(p.accent, heading)], [(p.accent if is_ssh else p.muted, mode)], w),
            aligned([(p.text, phrase)], [(p.muted, _truncate_cells(link_state, w - get_cwidth(phrase) - 1))], w),
        ]

    def _resource(index: int, name: str):
        def _draw(w, h):
            p, value = pal(), companion.metrics[index]
            cap = max(0, w - 2)
            filled = 0 if value is None else min(cap, max(0, round(cap * value / 100)))
            pct = "N/A" if value is None else f"{value}%"
            if w < 8:
                return [[(p.accent, name)], [(p.text, pct)]]
            return [aligned([(p.accent, name)], [(p.text, pct)], w), [(p.accent, "[" + "█" * filled + "░" * (cap - filled) + "]")]]

        def _width():
            base, rem = divmod(max(0, companion.geometry()[0] - 9), 4)
            return base + (index < rem)

        return Window(Rows(_draw, muted=muted_color), width=_width)

    def _git_line(w, h):
        p, g = pal(), git_summary()
        detail = g.label().removeprefix("⎇ ") or "No repository"
        color = p.failed if g.error else p.accent if g.available and g.changed else p.muted
        if g.available:
            branch, _, state = detail.rpartition(" · ")
            room = w - 4 - get_cwidth(state) - 3
            right = [(p.text, _truncate_cells(branch, room)), (p.border, " · "), (color, state)] if room > 0 else []
        else:
            state, right = detail, []
        return [aligned([(p.accent, "Git")], right or [(color, _truncate_cells(state, w - 4))], w)]

    def _chat_heading(w, h):
        p = pal()
        title, name = "✦ Talk To Companion", _persona_titles()[1]
        line = "─" * max(0, w - get_cwidth(title + name) - 2)
        return [[(p.accent, title), (p.border, f" {line} "), (p.text, name)]]

    def _service_height():
        rows = service_rows.desired_height()
        return Dimension(min=min(2, rows), preferred=rows, max=rows)

    def _header_height() -> int:
        rt, dist = _header_env()
        full_name, _ = _persona_titles()
        full_w = get_cwidth(f"Companion [ {full_name} ]") + 1 + get_cwidth(f"{time_placeholder} · {rt}{f' · {dist}' if dist else ''}")
        return 2 if dist and companion.geometry()[0] < full_w else 1

    def _header(w, h):
        p = pal()
        rt, dist = _header_env()
        full_name, short_name = _persona_titles()
        suffix = f" · {dist}" if dist else ""
        full_w = get_cwidth(f"Companion [ {full_name} ]") + 1 + get_cwidth(f"{time_placeholder} · {rt}{suffix}")
        title = [(p.accent, "Companion"), (p.text, f" [ {full_name} ]")]
        now = datetime.now(companion.timezone).strftime("%Y-%m-%d %H:%M:%S")
        context = f"{now} · {rt}"
        if w >= full_w:
            return [aligned(title, [(p.muted, context + suffix)], w)]
        rows = []
        for heading in (title, [(p.accent, full_name)], [(p.accent, short_name)]):
            if sum(get_cwidth(t) for _, t in heading) + 1 + get_cwidth(context) <= w:
                rows.append(aligned(heading, [(p.muted, context)], w))
                break
        else:
            rows.append(aligned([(p.accent, short_name)], [(p.muted, f"{now}·{'容器' if rt == 'container' else rt}")], w))
        if dist:
            rows.append(aligned([], [(p.muted, _truncate_cells(dist, w))], w))
        return rows

    sep = lambda: Window(width=1, char="│", style=lambda: pal().border)  # noqa: E731
    service_rows, chat_rows = ServiceRows(companion, theme_provider=theme_provider), ChatRows(companion, theme_provider=theme_provider)
    avatar.window = Window(Rows(_banner, muted=muted_color), height=_banner_height)
    content = HSplit([
        Window(Rows(_header, muted=muted_color), height=_header_height),
        rule(lambda: pal().accent), avatar.window, rule(lambda: pal().accent),
        VSplit([_resource(0, "CPU"), sep(), _resource(1, "GPU"), sep(), _resource(2, "RAM"), sep(), _resource(3, "DISK")], height=2, padding=1),
        rule(lambda: pal().accent), Window(Rows(_git_line, muted=muted_color), height=1),
        Window(service_rows, height=_service_height, wrap_lines=False),
        Window(Rows(lambda w, h: chart.draw(w, ACTIVITY_HEIGHT), muted=muted_color),
               height=lambda: len(chart.draw(companion.geometry()[0], ACTIVITY_HEIGHT)), wrap_lines=False),
        Window(Rows(_chat_heading, muted=muted_color), height=1),
        Window(chat_rows, height=Dimension(min=2)), editor, Window(height=footer_rows),
    ])
    pane = VSplit([Window(width=2), content, Window(width=2)], width=lambda: companion.geometry()[0] + 4, style=lambda: to_ptk_style("", bg=pal().background, fg=pal().text))
    pane.avatar, pane.chat_rows, pane.service_rows = avatar, chat_rows, service_rows  # type: ignore[attr-defined]
    return pane
