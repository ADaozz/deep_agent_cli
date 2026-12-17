"""Terminal capability replies and wire formats for the Companion portrait."""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path
import re

ESC = "\x1b"
ST = ESC + "\\"
FRAMES = Path(__file__).with_name("frames")
QUERY_ID = 475119
QUERY = f"{ESC}_Gi={QUERY_ID},s=1,v=1,a=q,t=d,f=24;AAAA{ST}{ESC}[16t{ESC}[c"

# Only intercept graphics replies. Arrow keys, CPR, mouse events and paste
# still belong to prompt_toolkit, including when reads split an escape.
_REPLY = re.compile(
    rf"\x1b_Gi={QUERY_ID};([^\x1b]{{1,180}})\x1b\\"
    r"|\x1b\[\?([0-9;]{1,100})c|"
    r"\x1b\[6;(\d{1,4});(\d{1,4})t"
)
_PREFIX = re.compile(r"\x1b\[\?[0-9;]{0,100}|\x1b\[6;[0-9;]{0,9}")
_KITTY_PREFIX = f"{ESC}_Gi={QUERY_ID};"
_PASTE = ESC + "[200~"


class GraphicsReplies:
    def __init__(self, parser, reply):
        self.parser = parser
        self.reply = reply
        self.pending = ""

    def feed(self, data):
        data = self.pending + data
        self.pending = ""
        while data:
            if self.parser._in_bracketed_paste:
                # Let the original parser handle even a split end marker.
                end_mark = ESC + "[201~"
                tail = self.parser._paste_buffer[-(len(end_mark) - 1):]
                end = (tail + data).find(end_mark)
                if end < 0:
                    self.parser.feed(data)
                    return
                count = end + len(end_mark) - len(tail)
                self.parser.feed(data[:count])
                data = data[count:]
                continue
            start = data.find(ESC)
            if start < 0:
                self.parser.feed(data)
                return
            self.parser.feed(data[:start])
            data = data[start:]
            match = _REPLY.match(data)
            if match:
                self.reply(*match.groups())
                data = data[match.end():]
            elif data.startswith(_PASTE):
                self.parser.feed(_PASTE)
                data = data[len(_PASTE):]
            elif (any(prefix.startswith(data) for prefix in (_KITTY_PREFIX, _PASTE, ESC + "[?", ESC + "[6;"))
                  or _PREFIX.fullmatch(data)
                  or (data.startswith(_KITTY_PREFIX) and len(data) < 210 and ST not in data)):
                self.pending = data
                return
            else:
                self.parser.feed(ESC)
                data = data[1:]

    def flush(self):
        if self.pending:
            self.parser.feed(self.pending)
            self.pending = ""
        self.parser.flush()


@lru_cache(maxsize=64)
def _png_base64_chunks(name: str, index: int) -> tuple[str, ...]:
    png = (FRAMES / f"{name}-{index}.png").read_bytes()
    payload = base64.b64encode(png).decode("ascii")
    return tuple(payload[pos:pos + 4096] for pos in range(0, len(payload), 4096))


def iterm_portrait(name: str, columns: int, rows: int) -> str:
    data = "".join(_png_base64_chunks(name, 0))
    return f"{ESC}]1337;File=inline=1;width={columns};height={rows};preserveAspectRatio=1:{data}\a"


def kitty_upload(name, index, image_id):
    raw_chunks = _png_base64_chunks(name, index)
    last = len(raw_chunks) - 1
    return "".join(
        f"{ESC}_G{f'a=t,t=d,f=100,i={image_id},' if pos == 0 else ''}m={int(pos < last)},q=2;{chunk}{ST}"
        for pos, chunk in enumerate(raw_chunks)
    )


def kitty_delete(image_id, *, free):
    action = "I" if free else "i"
    return f"{ESC}_Ga=d,d={action},i={image_id},q=2;{ST}"


_RUN = re.compile(rb"(.)\1{3,}")


def _repeat(match):
    return b"!" + str(len(match[0])).encode() + match[1]


@lru_cache(maxsize=64)
def sixel_frame(name, index, width, height):
    from PIL import Image

    with Image.open(FRAMES / f"{name}-{index}.png") as frame:
        indexed = frame.resize((width, height), Image.Resampling.LANCZOS).quantize(
            colors=128, method=Image.Quantize.FASTOCTREE
        )
    palette = indexed.getpalette()
    parts = [f'{ESC}P0;1q"1;1;{width};{height}'.encode()]
    for color in range(len(palette) // 3):
        r, g, b = (round(v * 100 / 255) for v in palette[color * 3:color * 3 + 3])
        parts.append(f"#{color};2;{r};{g};{b}".encode())
    pixels = indexed.tobytes()
    for y in range(0, height, 6):
        planes = {}
        for row in range(min(6, height - y)):
            bit = 1 << row
            start = (y + row) * width
            for x, color in enumerate(pixels[start:start + width]):
                if color not in planes:
                    planes[color] = bytearray(width)
                planes[color][x] |= bit
        for color, columns in planes.items():
            marks = columns.rstrip(b"\0").translate(_SIXEL_BYTES)
            parts.extend((f"#{color}".encode(), _RUN.sub(_repeat, marks), b"$"))
        parts[-1] = b"-" if y + 6 < height else b""
    return b"".join(parts).decode("ascii") + ST


_SIXEL_BYTES = bytes((value + 63) % 256 for value in range(256))
