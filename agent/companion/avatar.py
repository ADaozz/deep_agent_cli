"""The wide Companion banner's portrait, driven by the existing UI render pass."""

from __future__ import annotations

import asyncio
import fcntl
from itertools import chain, cycle
import os
import secrets
import struct
import termios
from time import monotonic
from typing import NamedTuple

from prompt_toolkit.data_structures import Point
from prompt_toolkit.output.color_depth import ColorDepth
from prompt_toolkit.output.vt100 import Vt100_Output

from agent.companion.image_protocol import (
    ESC, QUERY, ST, GraphicsReplies, iterm_portrait, kitty_delete, kitty_upload, sixel_frame,
)
from agent.companion.pixel_icon import ICON_HEIGHT, ICON_WIDTH, render_monochrome_icon, render_pixel_icon

CLIPS = {"lain": (304, 309, 0.180, 7), "aoi": (309, 309, 0.170, 8)}
IDLE_PAUSE = 4.0
BLINK_FRAME_TIME = 0.085
BLINK_FRAMES = (2, 3, 2, 0)
_BLANK = [[("", " " * ICON_WIDTH)] for _ in range(ICON_HEIGHT)]


def work_loop(first, last):
    middle, path, current = (first + last) // 2, [], first
    for target in (last, middle, last, first, middle, first, last, first):
        path.extend(range(current, target, 1 if target > current else -1))
        current = target
    return cycle(path)


class Placement(NamedTuple):
    protocol: str
    x: int
    y: int
    cell: tuple[int, int] | None
    name: str
    frame: int

    def image_id(self, base):
        return base + self.frame + (16 if self.name == "aoi" else 0)


def _frame_escape_sequence(app, screen, key: Placement, payload: str) -> str:
    body = f"{ESC}7{ESC}[{key.y+1};{key.x+1}H{payload}{ESC}8"
    renderer = getattr(app, "renderer", None)
    cursor = getattr(renderer, "_cursor_pos", None)
    if cursor is None:
        return body
    cx = max(0, int(cursor.x))
    cy = max(0, int(cursor.y))
    size = getattr(renderer, "_last_size", None)
    if size is not None:
        cols = getattr(size, "columns", 0)
        rows = getattr(size, "rows", 0)
        if cols > 0:
            cx = min(cx, cols - 1)
        if rows > 0:
            cy = min(cy, rows - 1)
    autowrap_off = f"{ESC}[?7l" if getattr(renderer, "full_screen", False) else ""
    restore_vis = f"{ESC}[?25h" if getattr(screen, "show_cursor", True) else ""
    return f"{ESC}[?25l{body}{autowrap_off}{ESC}[0m{ESC}[{cy+1};{cx+1}H{restore_vis}"


class Avatar:
    def __init__(self) -> None:
        self.window = self.protocol = self.cell = self.probed_size = self.replies = None
        self.request = self.shown = self.clip = self.timer = self.sixel_size = self.pending = None
        self.repaint = self.working = self.static = False
        self.monochrome = False
        self.uploaded: set[int] = set()
        self.first_id = 1 + secrets.randbelow(2**31)
        self.sequence = iter(())
        self.frame = self._slow_frames = 0
        self.deadline = 0.0
        self.sixels: dict[tuple[str, int], str] = {}

    def _ready(self) -> bool:
        return self.protocol == "iterm2" or (self.protocol in ("kitty", "sixel") and self.cell is not None)

    def rows(self, name, behavior, background):
        self.request = name, behavior in ("focused", "observing")
        if self._ready():
            return _BLANK
        return render_monochrome_icon(name) if self.monochrome else render_pixel_icon(name, bg=background)

    def advance(self, name, working, now):
        _, _, delay, loop_start = CLIPS[name]
        if self.clip != name:
            if self.clip is not None:
                self.static, self._slow_frames = False, 0
            self.clip, self.working, self.frame = name, False, 0
            self.sequence, self.deadline = cycle(BLINK_FRAMES), now + IDLE_PAUSE
        if self.static or self.protocol == "iterm2":
            self.frame, self.deadline = 0, 0.0
        elif working != self.working:
            self.sequence = chain(range(loop_start), work_loop(loop_start, 12)) if working else chain((13, 14, 15, 0), cycle(BLINK_FRAMES))
            self.frame, self.deadline = next(self.sequence), now + delay
        elif self.deadline and now >= self.deadline:
            self.frame = next(self.sequence)
            if not working and self.frame == 0:
                self.deadline = now + IDLE_PAUSE
            else:
                if not working and self.frame in (2, 3):
                    delay = BLINK_FRAME_TIME
                self.deadline = max(self.deadline + delay, now + delay / 2)
        self.working = working

    def _set_cell(self, width, height):
        # Reject malformed replies before computing pixel sizes or encoding frames.
        self.cell = (width, height) if 0 < width <= 512 and 0 < height <= 512 else None

    def _probe(self, app) -> None:
        size = app.output.get_size()
        if size == self.probed_size:
            return
        first = self.probed_size is None and self.replies is None
        self.probed_size = size
        if not first:
            self.static, self._slow_frames = False, 0
        else:
            parser = getattr(app.input, "vt100_parser", None)
            if not parser or not isinstance(app.output, Vt100_Output):
                return
            try:
                if not (os.isatty(app.input.fileno()) and os.isatty(app.output.fileno())):
                    return
            except (ValueError, OSError):
                return

            # The outer terminal's environment can survive inside a multiplexer.
            term = os.environ.get("TERM", "")
            if (term.startswith(("screen", "tmux")) or term in ("dumb", "linux")
                    or any(os.environ.get(key) for key in ("TMUX", "STY", "ZELLIJ"))):
                return
            if os.environ.get("TERM_PROGRAM") == "iTerm.app":
                self.protocol = "iterm2"
                return

            def _reply(kitty, attributes, height, width):
                if kitty == "OK":
                    self.protocol = "kitty"
                elif attributes and "4" in attributes.split(";")[1:] and self.protocol != "kitty":
                    self.protocol = "sixel"
                if height and width:
                    self._set_cell(int(width), int(height))
                app.invalidate()

            self.replies = GraphicsReplies(parser, _reply)
            app.input.vt100_parser = self.replies
        if self.replies:
            self.cell = None
            try:
                rows, cols, w, h = struct.unpack("4H", fcntl.ioctl(app.output.fileno(), termios.TIOCGWINSZ, bytes(8)))
                if cols and rows and w >= cols and h >= rows:
                    self._set_cell(w // cols, h // rows)
            except (OSError, ValueError):
                pass
            try:
                app.output.write_raw(QUERY if first else ESC + "[16t")
                app.output.flush()
            except OSError:
                pass

    def _release(self, app) -> None:
        if self.pending:
            self.pending.cancel()
            self.pending = None
        if self.uploaded:
            try:
                app.output.write_raw("".join(kitty_delete(i, free=True) for i in self.uploaded))
                app.output.flush()
            except OSError:
                pass
            self.uploaded.clear()
        if self.timer:
            self.timer.cancel()
            self.timer = None
        self.repaint, self.clip, self.shown, self.deadline = False, None, None, 0.0

    def close(self, app) -> None:
        self._release(app)
        if self.replies:
            app.input.vt100_parser = self.replies.parser
            self.replies = None
        self.protocol = self.cell = self.probed_size = self.sixel_size = None
        self.sixels.clear()
        self.static, self._slow_frames = False, 0

    def before_render(self, app) -> None:
        self.request = None
        self.monochrome = app.color_depth == ColorDepth.DEPTH_1_BIT
        if app.is_done:
            self.close(app)
        elif self.shown:
            self.repaint = (
                app.renderer.last_rendered_screen is None
                or app.renderer._last_size != app.output.get_size()
                or app.renderer._last_style_hash != app.renderer.style.invalidation_hash()
            )

    def _sixel(self, app, name, w, h):
        cell, key = self.cell, (name, self.frame)
        if self.cell != self.sixel_size:
            self.sixel_size = self.cell
            self.sixels.clear()
        if key in self.sixels:
            return self.sixels[key]
        if self.pending is None:
            index = self.frame

            async def _encode():
                try:
                    payload = await asyncio.to_thread(sixel_frame, name, index, w, h)
                    if self.sixel_size == cell:
                        self.sixels[key] = payload
                except (OSError, ValueError, ImportError):
                    if index and (name, 0) in self.sixels:
                        self.static = True
                    else:
                        self.protocol = None
                finally:
                    if self.pending is asyncio.current_task():
                        self.pending = None
                        if self.clip is not None and not app.is_done:
                            app.invalidate()

            self.pending = app.create_background_task(_encode())
        return None

    def _kitty(self, placement, cols) -> str:
        image_id = placement.image_id(self.first_id)
        payload = kitty_delete(self.shown.image_id(self.first_id), free=False) if self.shown else ""
        if image_id not in self.uploaded:
            payload += kitty_upload(placement.name, placement.frame, image_id)
            self.uploaded.add(image_id)
        return payload + f"{ESC}_Ga=p,i={image_id},c={cols},C=1,q=2;{ST}"

    def _placement(self, pos, name) -> tuple[Placement, int, int]:
        """Return origin and dimensions in the native protocol's units."""
        if self.protocol == "iterm2":
            key = Placement(self.protocol, pos.xpos, pos.ypos, None, name, 0)
            return key, ICON_WIDTH, ICON_HEIGHT

        sw, sh, _, _ = CLIPS[name]
        cw, ch = self.cell
        scale = min(ICON_WIDTH * cw / sw, ICON_HEIGHT * ch / sh, 1.0)
        w, h = max(1, int(sw * scale)), max(1, int(sh * scale))
        cols = max(1, w // cw) if self.protocol == "kitty" else (w + cw - 1) // cw
        rows = (h + ch - 1) // ch
        x = pos.xpos + (ICON_WIDTH - cols) // 2
        y = pos.ypos + (ICON_HEIGHT - rows) // 2
        key = Placement(self.protocol, x, y, self.cell, name, self.frame)
        return (key, cols, rows) if self.protocol == "kitty" else (key, w, h)

    def _payload(self, app, key: Placement, width: int, height: int) -> str | None:
        if key.protocol == "kitty":
            return self._kitty(key, width)
        if key.protocol == "iterm2":
            return iterm_portrait(key.name, width, height)
        return self._sixel(app, key.name, width, height)

    def after_render(self, app) -> None:
        if app.is_done:
            return
        screen = app.renderer.last_rendered_screen
        pos = screen.visible_windows_to_write_positions.get(self.window) if screen else None
        visible = (pos is not None and self.request is not None
                   and pos.width >= ICON_WIDTH and pos.height >= ICON_HEIGHT)
        if visible:
            ready = self._ready()
            self._probe(app)
            if ready != self._ready():
                # Reconcile the text layer even if the terminal never answers the resize probe.
                app.invalidate()
                if not ready:
                    return
        if self.timer:
            self.timer.cancel()
            self.timer = None
        previous = self.shown
        if not (visible and self._ready()):
            if not visible and self.replies:
                # A hidden pane can return at the same grid size with a different font.
                self.probed_size = self.cell = None
            self._release(app)
            if previous and previous.protocol in ("sixel", "iterm2"):
                self._repaint(app)
            return
        name, working = self.request
        if self.clip and self.clip != name:
            self._release(app)
            self.static, self._slow_frames = False, 0
        self.advance(name, working, monotonic())
        key, width, height = self._placement(pos, name)
        if previous and previous.protocol in ("sixel", "iterm2") and previous[:5] != key[:5]:
            self.shown = None
            self._repaint(app)
            return
        if key != self.shown or self.repaint:
            try:
                payload = self._payload(app, key, width, height)
            except OSError:
                if self.frame:
                    self.static = True
                else:
                    self.protocol = None
                app.invalidate()
                return
            if payload is None:
                return
            start = monotonic()
            try:
                app.output.write_raw(_frame_escape_sequence(app, screen, key, payload))
                app.output.flush()
            except OSError:
                self.protocol = None
                return
            self.shown = key
            if monotonic() - start >= CLIPS[name][2]:
                self._slow_frames += 1
                if self._slow_frames >= 3:
                    self.static = True
            else:
                self._slow_frames = 0
        if self.deadline:
            self.timer = app.loop.call_later(max(0.0, self.deadline - monotonic()), app.invalidate)

    @staticmethod
    def _repaint(app) -> None:
        renderer = getattr(app, "renderer", None)
        output = getattr(app, "output", None)
        if renderer is not None:
            if getattr(renderer, "full_screen", False) and hasattr(output, "cursor_goto"):
                try:
                    output.cursor_goto(0, 0)
                except OSError:
                    pass
                else:
                    renderer._cursor_pos = Point(x=0, y=0)
                    renderer._last_style = None
            renderer._last_screen = None
        app.invalidate()
