"""Pre-baked 16x16 TrueColor half-block pixel icons (zero Pillow/NumPy at runtime).

Each 16x16 sprite renders as 8 terminal rows x 16 columns using Unicode half-blocks
(``▀`` / ``▄``) with 24-bit ``fg:#rrggbb bg:#rrggbb`` styles natively inside
``prompt_toolkit``, seamlessly blending transparent pixels with the active theme's
background color.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


CompanionIconMode = Literal["auto", "lain", "pink", "none"]
ICON_MODES: tuple[CompanionIconMode, ...] = ("auto", "lain", "pink", "none")

ICON_WIDTH = 16
ICON_HEIGHT = 8  # 16 pixel rows / 2 vertical pixels per terminal cell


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


# 16x16 curated pixel art icons (baked from user sprites; '.' = transparent).
LAIN_ICON = PixelIcon(
    name="lain",
    palette={
        "K": "#241218",  # dark outline / shirt
        "H": "#433039",  # plum-brown hair
        "E": "#5c382c",  # warm brown eyes
        "S": "#faece8",  # skin / white hairpin / collar
    },
    rows=(
        ".....KKHHKK.....",
        "....KHHHHHHK....",
        "...KHHHHHHHHH...",
        "..KHHHHHHHHHHK..",
        "..KHHHKHHHHHHH..",
        "..HHHHSHHHHHSSK.",
        "..HHHKSKHKHKSSK.",
        ".KHHHKSKHSKKKKK.",
        ".KHKKSSSKSSSHHK.",
        "..KKSKKSSKKSHKK.",
        "..KSSEESSEESKK..",
        "...KKSSSSSSKK...",
        "....KKSSKSSKH...",
        ".....KKKSKKKH...",
        "....KSKKKKSKK...",
        "....KSSKKKSSK...",
    ),
)

PINK_ICON = PixelIcon(
    name="pink",
    palette={
        "K": "#2c171e",  # dark outline
        "P": "#fca9bc",  # sakura pink hair
        "E": "#6b3e29",  # warm brown eyes
        "S": "#fdf5f1",  # skin / collar trim
        "Y": "#f8eab8",  # pale yellow blouse
    },
    rows=(
        ".....KKPPKK.....",
        "....KPPPPPPK....",
        "...PPPPPPPPPP...",
        "..KPPPPPPPPPPK..",
        "..PPPPPPPPPPPP..",
        ".KPPPPPPPPPPPPK.",
        ".KPPPPKPPKPPPPK.",
        ".KPPPPKPPKPPPPK.",
        ".KKPKKSKPSSKPPK.",
        ".KKPKKKSPKKKPKK.",
        ".KPPSEESSEEKPPK.",
        ".PPPPSSSSSSPPPP.",
        ".KPPKSSKSSSKPPK.",
        ".KPPPPKSSSKPPPK.",
        ".KKKPKSSSSKPKKK.",
        "...KKYYKKYYKK...",
    ),
)

PIXEL_ICONS: dict[str, PixelIcon] = {
    "lain": LAIN_ICON,
    "pink": PINK_ICON,
}


# Narrow-sidebar fallback (2-line pure text Kaomoji HUD when width < 34 cells).
BEHAVIOR_HUD: dict[str, tuple[str, str, str]] = {
    "idle": ("(・_・)", "STANDBY", "节点平稳 · 待命中"),
    "focused": ("(◉_◉)", "FOCUSED", "推理进行中…"),
    "observing": ("(◉_◉)", "OBSERVING", "追踪工具流…"),
    "curious": ("(・_・?)", "WAITING", "等待确认 · F2"),
    "concerned": ("(；・_・)", "ANOMALY", "检测到异常"),
    "relieved": ("(*￣▽￣*)", "SYNC OK", "本轮已完成"),
}


def parse_icon_mode(value: object) -> CompanionIconMode:
    text = str(value or "auto").strip().lower()
    if text in ICON_MODES:
        return text  # type: ignore[return-value]
    raise ValueError(f"companion.icon must be one of {', '.join(ICON_MODES)}, got {value!r}")


def resolve_icon_name(mode: CompanionIconMode, *, is_ssh: bool) -> str | None:
    if mode == "none":
        return None
    if mode == "auto":
        return "pink" if is_ssh else "lain"
    return mode if mode in PIXEL_ICONS else "lain"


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


def render_pixel_icon(name: str, *, bg: str = "") -> list[list[tuple[str, str]]]:
    """Render a pre-baked PixelIcon as prompt_toolkit style/text rows (coalesced spans)."""
    icon = PIXEL_ICONS.get(name)
    if icon is None:
        return []
    norm_bg = _normalize_bg(bg)
    width = icon.width
    rows = icon.rows
    rendered: list[list[tuple[str, str]]] = []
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
        rendered.append(spans)
    return rendered


def behavior_hud(behavior: str) -> tuple[str, str, str]:
    return BEHAVIOR_HUD.get(behavior, BEHAVIOR_HUD["idle"])
