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

from prompt_toolkit.output.vt100 import Vt100_Output

from agent.companion.image_protocol import (
    ESC, QUERY, ST, GraphicsReplies, kitty_delete, kitty_upload, sixel_frame,
)
from agent.companion.pixel_icon import ICON_HEIGHT, ICON_WIDTH, render_pixel_icon

# Source width, height, frame duration, first loop frame. Both loops end at 12.
CLIPS = {"lain": (304, 309, .180, 7), "aoi": (309, 309, .170, 8)}
IDLE_PAUSE = 4.0
BLINK_FRAME_TIME = 0.085
BLINK_FRAMES = (2, 3, 2, 0)
_BLANK = [[("", " " * ICON_WIDTH)] for _ in range(ICON_HEIGHT)]


def work_loop(first, last):
    """Walk between turning points; each step changes the frame by one."""
    middle = (first + last) // 2
    path = []
    current = first
    for target in (last, middle, last, first, middle, first, last, first):
        step = 1 if target > current else -1
        path.extend(range(current, target, step))
        current = target
    return cycle(path)


class Placement(NamedTuple):
    protocol: str
    x: int
    y: int
    cell: tuple[int, int]
    name: str
    frame: int

    def image_id(self, base):
        return base + self.frame + (16 if self.name == "aoi" else 0)


class Avatar:
    def __init__(self):
        self.window = None
        self.protocol = None
        self.cell = None
        self.probed_size = None
        self.replies = None
        self.request = None
        self.repaint = False
        self.shown = None
        self.uploaded = set()
        self.first_id = 1 + secrets.randbelow(2**31)
        self.clip = None
        self.working = False
        self.sequence = iter(())
        self.frame = 0
        self.deadline = 0.0
        self.timer = None
        self.static = False
        self._slow_frames = 0
        self.sixel_size = None
        self.sixels = {}
        self.pending = None

    def rows(self, name, behavior, background):
        self.request = name, behavior in ("focused", "observing")
        if self.protocol and self.cell:
            return _BLANK
        return render_pixel_icon(name, bg=background)

    def advance(self, name, working, now):
        _, _, delay, loop_start = CLIPS[name]
        if self.clip != name:
            self.clip, self.working, self.frame = name, False, 0
            self.sequence = cycle(BLINK_FRAMES)
            self.deadline = now + IDLE_PAUSE
        if self.static:
            self.frame, self.deadline = 0, 0.0
        elif working != self.working:
            if working:
                self.sequence = chain(range(loop_start), work_loop(loop_start, 12))
            else:
                self.sequence = chain((13, 14, 15, 0), cycle(BLINK_FRAMES))
            self.frame = next(self.sequence)
            self.deadline = now + delay
        elif self.deadline and now >= self.deadline:
            self.frame = next(self.sequence)
            if not working and self.frame == 0:
                self.deadline = now + IDLE_PAUSE
            else:
                if not working and self.frame in (2, 3):
                    delay = BLINK_FRAME_TIME
                self.deadline = max(self.deadline + delay, now + delay / 2)
        self.working = working

    def _probe(self, app):
        size = app.output.get_size()
        if size == self.probed_size:
            return
        first = self.probed_size is None
        self.probed_size = size
        if first:
            parser = getattr(app.input, "vt100_parser", None)
            if not parser or not isinstance(app.output, Vt100_Output):
                return
            try:
                if not (os.isatty(app.input.fileno()) and os.isatty(app.output.fileno())):
                    return
            except (ValueError, OSError):
                return

            def reply(kitty, attributes, height, width):
                if kitty == "OK":
                    self.protocol = "kitty"
                elif attributes and "4" in attributes.split(";")[1:] and self.protocol != "kitty":
                    # Older ConPTY can forward a palette query while dropping Sixel data.
                    self.protocol = "sixel"
                if height and int(height) and int(width):
                    self.cell = int(width), int(height)
                app.invalidate()

            self.replies = GraphicsReplies(parser, reply)
            app.input.vt100_parser = self.replies
        if self.replies:
            # Some POSIX terminals supply pixel geometry only through ioctl; others
            # (returning 0x0 here) report it asynchronously via CSI 16t — never wipe
            # a valid CSI 16t cell measurement on resize.
            try:
                rows, cols, w, h = struct.unpack("4H", fcntl.ioctl(
                    app.output.fileno(), termios.TIOCGWINSZ, bytes(8)))
                if cols and rows and w >= cols and h >= rows:
                    self.cell = (w // cols, h // rows)
            except OSError:
                pass
            app.output.write_raw(QUERY if first else ESC + "[16t")
            app.output.flush()

    def _release(self, app):
        if self.uploaded:
            app.output.write_raw("".join(kitty_delete(i, free=True) for i in self.uploaded))
            self.uploaded.clear()
            app.output.flush()
        if self.timer:
            self.timer.cancel()
            self.timer = None
        self.repaint = False
        self.clip = self.shown = None
        self.deadline = 0.0

    def close(self, app):
        self._release(app)
        if self.pending:
            self.pending.cancel()
        if self.replies:
            app.input.vt100_parser = self.replies.parser
            self.replies = None
        self.protocol = self.cell = self.probed_size = None
        self.sixel_size = None
        self.sixels.clear()
        self.static = False
        self._slow_frames = 0

    def before_render(self, app):
        self.request = None
        if app.is_done:
            self.close(app)
        elif self.shown:
            self.repaint = (app.renderer.last_rendered_screen is None
                            or app.renderer._last_size != app.output.get_size()
                            or app.renderer._last_style_hash != app.renderer.style.invalidation_hash())

    def _sixel(self, app, name, w, h):
        cell = self.cell
        key = name, self.frame
        if self.cell != self.sixel_size:
            self.sixel_size = self.cell
            self.sixels.clear()
        if key in self.sixels:
            return self.sixels[key]
        if self.pending is None:
            index = self.frame

            async def encode():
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
                    self.pending = None
                    if self.clip is not None and not app.is_done:
                        app.invalidate()

            self.pending = app.create_background_task(encode())
        return None

    def _kitty(self, placement, cols):
        image_id = placement.image_id(self.first_id)
        payload = ""
        if self.shown:
            payload = kitty_delete(self.shown.image_id(self.first_id), free=False)
        if image_id not in self.uploaded:
            payload += kitty_upload(placement.name, placement.frame, image_id)
            self.uploaded.add(image_id)
        return payload + f"{ESC}_Ga=p,i={image_id},c={cols},C=1,q=2;{ST}"

    def after_render(self, app):
        if app.is_done:
            return
        screen = app.renderer.last_rendered_screen
        pos = screen.visible_windows_to_write_positions.get(self.window) if screen else None
        if pos and self.request:
            self._probe(app)
        if self.timer:
            self.timer.cancel()
            self.timer = None
        previous = self.shown
        if not (pos and self.request and self.protocol and self.cell):
            self._release(app)
            if previous and previous.protocol == "sixel":
                self._repaint(app)
            return

        name, working = self.request
        if self.clip and self.clip != name:
            self._release(app)
        self.advance(name, working, monotonic())
        sw, sh, delay, _ = CLIPS[name]
        cw, ch = self.cell
        scale = min(ICON_WIDTH * cw / sw, ICON_HEIGHT * ch / sh, 1.0)
        w, h = max(1, int(sw * scale)), max(1, int(sh * scale))
        cols = max(1, w // cw)
        occupied_cols = cols if self.protocol == "kitty" else (w + cw - 1) // cw
        x = pos.xpos + (ICON_WIDTH - occupied_cols) // 2
        y = pos.ypos + (ICON_HEIGHT - (h + ch - 1) // ch) // 2
        key = Placement(self.protocol, x, y, self.cell, name, self.frame)
        if previous and previous.protocol == "sixel" and previous[:5] != key[:5]:
            self.shown = None
            self._repaint(app)
            return
        if key != self.shown or self.repaint:
            if self.protocol == "kitty":
                try:
                    payload = self._kitty(key, cols)
                except OSError:
                    if self.frame:
                        self.static = True
                    else:
                        self.protocol = None
                    app.invalidate()
                    return
            else:
                payload = self._sixel(app, name, w, h)
                if payload is None:
                    return
            start = monotonic()
            app.output.write_raw(f"{ESC}7{ESC}[{y+1};{x+1}H{payload}{ESC}8")
            app.output.flush()
            self.shown = key
            if monotonic() - start >= delay:
                self._slow_frames += 1
                if self._slow_frames >= 3:
                    self.static = True
            else:
                self._slow_frames = 0
        if self.deadline:
            self.timer = app.loop.call_later(max(0.0, self.deadline - monotonic()), app.invalidate)

    @staticmethod
    def _repaint(app):
        # Sixel has no placement ID. Let PTK erase the old raster and restore
        # any newly exposed text, using the same full diff as a terminal resize.
        app.renderer._last_screen = None
        app.invalidate()
