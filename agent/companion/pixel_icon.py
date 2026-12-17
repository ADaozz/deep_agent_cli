"""Pre-baked 24x24 flat-palette TrueColor half-block pixel icons (zero Pillow/NumPy at runtime).

Each 24x24 sprite uses only the source artwork's 4-5 pure flat colors (no muddy
downsampling intermediates) and renders as 12 terminal rows x 24 columns via native
``prompt_toolkit`` 24-bit half-blocks (``▀`` / ``▄``), blending transparent pixels
seamlessly with the active theme background.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


ICON_WIDTH = 24
ICON_HEIGHT = 12  # 24 pixel rows / 2 vertical pixels per terminal cell


@dataclass(frozen=True)
class PixelIcon:
    name: str
    palette: dict[str, str]
    rows: tuple[str, ...]

    @property
    def width(self) -> int:
        return len(self.rows[0]) if self.rows else 0

    @property
    def height_cells(self) -> int:
        return (len(self.rows) + 1) // 2


# 24x24 flat-palette pixel icons (4-5 pure colors; '.' = transparent).
LAIN_ICON = PixelIcon(
    name="lain",
    palette={
        "K": "#241218",  # crisp dark outline / eyelashes / mouth / shirt
        "H": "#4e3542",  # clean flat plum-brown hair
        "E": "#733f2d",  # warm chestnut eyes
        "S": "#fcf0ec",  # clean skin / white hairpin / collar
    },
    rows=(
        ".........KKKKKKK........",
        ".......KKHHHHHHHKK......",
        "......KHHHHHHHHHHKK.....",
        ".....KHHHHHHHHHHHHHK....",
        "....KHHHHHHHHHHHHHHK....",
        "....KHHHHKKHHHHHHHHHK...",
        "...KHHHHHKSHHHHHHHHHK...",
        "...KHHHHHKSHHHHHHHKHKK..",
        "...HHHHKHKSHHHKHHHSKSK..",
        "...HHKHHHSSKHHKHHKKSKK..",
        "..KHHKHHKSSKHHSHHKSKSK..",
        "..KHHKHKKKSKHKSKKKKHKK..",
        "..KHHKHSSSSSKKSSSSKHHK..",
        "..KKHKHKKKSSSSKKKHKHHK..",
        "...KKKKSKKSSSSKKKSKHKK..",
        "...KKSKSEESSSSSEESKHK...",
        "...KKSKSEESSSSSEESKHK...",
        ".....KKKSSSSSSSSSKKHK...",
        "......HKSSSSKSSSSKKHK...",
        "........KKSSSSSK.KHK....",
        ".........KKSSKKKKKH.....",
        ".......KSSKKKKKKSSK.....",
        "......KSSSKKKKKSSSK.....",
        "......KKKKKKKKKKKKK.....",
    ),
)

AOI_ICON = PixelIcon(
    name="aoi",
    palette={
        "K": "#2c161e",  # crisp dark outline / hair linework / eyelashes / mouth
        "P": "#ffa5bc",  # clean flat sakura-pink hair (Muko Aoi)
        "E": "#784129",  # warm chestnut eyes
        "S": "#fff5f0",  # clean skin / white collar
        "Y": "#faebb4",  # clean pale butter-yellow blouse
    },
    rows=(
        ".........KKKKKK.........",
        ".......KPPPPPPPPK.......",
        ".....KKPPPPPPPPPPKK.....",
        "....KPPPPPPPPPPPPPPK....",
        "....KPPPPPPPPPPPPPPK....",
        "...KPPPPPPPPPPPPPPPPK...",
        "...KPPPKPPPPPPPPKPPPK...",
        "..KPPPPPPPKPPKPPPPPPPK..",
        "..KPPPKPPPKPPKPPPKPPPK..",
        "..KPKPKPPPKPPKPPPKPKPK..",
        "..PPKPKPKKKPPKKKPKPKPP..",
        "..PPKPPKSPKPPKPSKPPKPP..",
        "..PPKPPKSSKPPKSSKPPKPP..",
        "..PKKPPKSSKPPKSSKPPKKP..",
        "..PPKPKKKKSKKSKKKKPKPP..",
        "..PPKPKSEESSSSEESKPKPP..",
        "..PKPPKSEESSSSEESKPPKP..",
        ".KPKPPPSSSSSSSSSSPPPKPK.",
        ".PKKPKPKSSSKKSSSKPKPKKP.",
        "..KPPKPKKSSSSSSKKPKPPK..",
        "..KPKKPPKKKSSKKKPPKKPK..",
        "..KKKKPKKKSSSSKKKPKKKK..",
        "....KKKYYKKKKKKYYKKK....",
        "......KYYYYKKYYYYK......",
    ),
)

PIXEL_ICONS: dict[str, PixelIcon] = {
    "lain": LAIN_ICON,
    "aoi": AOI_ICON,
}


# Narrow-sidebar fallback (2-line pure text Kaomoji HUD when width < 40 cells).
BEHAVIOR_HUD: dict[str, tuple[str, str, str]] = {
    "idle": ("(・_・)", "STANDBY", "节点平稳·待命中"),
    "focused": ("(◉_◉)", "FOCUSED", "推理进行中…"),
    "observing": ("(◉_◉)", "OBSERVING", "追踪工具流…"),
    "curious": ("(・_・?)", "WAITING", "等待确认·F2"),
    "concerned": ("(；・_・)", "ANOMALY", "检测到异常"),
    "relieved": ("(*￣▽￣*)", "SYNC OK", "本轮已完成"),
}


def icon_for_target(*, is_ssh: bool) -> str:
    """Local workspace always renders Lain; remote SSH always renders Muko Aoi."""
    return "aoi" if is_ssh else "lain"


def _normalize_bg(bg: str) -> str:
    text = str(bg or "").strip()
    if text.startswith("bg:"):
        text = text[3:].strip()
    return text


def _cell_style_and_char(top: str | None, bottom: str | None, bg: str) -> tuple[str, str]:
    bg_spec = f"bg:{bg}" if bg else ""
    if top is None and bottom is None:
        return bg_spec, " "
    if top is not None and bottom is None:
        return (f"fg:{top} {bg_spec}".strip()), "▀"
    if top is None and bottom is not None:
        return (f"fg:{bottom} {bg_spec}".strip()), "▄"
    assert top is not None and bottom is not None
    if top == bottom:
        return f"bg:{top}", " "
    return f"fg:{top} bg:{bottom}", "▀"


@lru_cache(maxsize=32)
def _render_pixel_icon_cached(name: str, norm_bg: str) -> tuple[tuple[tuple[str, str], ...], ...]:
    icon = PIXEL_ICONS.get(name)
    if icon is None:
        return ()
    width = icon.width
    rows = icon.rows
    rendered: list[tuple[tuple[str, str], ...]] = []
    for y in range(0, len(rows), 2):
        top_row = rows[y]
        bot_row = rows[y + 1] if y + 1 < len(rows) else "." * width
        spans: list[tuple[str, str]] = []
        for x in range(width):
            top = icon.palette.get(top_row[x]) if x < len(top_row) else None
            bot = icon.palette.get(bot_row[x]) if x < len(bot_row) else None
            style, ch = _cell_style_and_char(top, bot, norm_bg)
            if spans and spans[-1][0] == style:
                spans[-1] = (style, spans[-1][1] + ch)
            else:
                spans.append((style, ch))
        rendered.append(tuple(spans))
    return tuple(rendered)


def render_pixel_icon(name: str, *, bg: str = "") -> list[list[tuple[str, str]]]:
    """Render a pre-baked PixelIcon as prompt_toolkit style/text rows (cached by name & bg)."""
    cached = _render_pixel_icon_cached(name, _normalize_bg(bg))
    return [list(row) for row in cached]


def behavior_hud(behavior: str) -> tuple[str, str, str]:
    return BEHAVIOR_HUD.get(behavior, BEHAVIOR_HUD["idle"])


def render_monochrome_icon(name: str) -> list[list[tuple[str, str]]]:
    """Retain the sprite's outlines and eyes when the terminal strips all colors."""
    sprite = PIXEL_ICONS[name]
    rows = []
    for top, bottom in zip(sprite.rows[::2], sprite.rows[1::2]):
        cells = []
        for upper, lower in zip(top, bottom):
            ink = (upper in "KE") + 2 * (lower in "KE")
            shade = "░" if upper in "HPY" or lower in "HPY" else " "
            cells.append((shade, "▀", "▄", "█")[ink])
        rows.append([("", "".join(cells))])
    return rows
