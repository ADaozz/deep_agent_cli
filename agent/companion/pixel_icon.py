"""Pre-baked 24x24 TrueColor half-block pixel icons (zero Pillow/NumPy at runtime).

Each 24x24 sprite renders as 12 terminal rows x 24 columns using Unicode half-blocks
(``▀`` / ``▄``) with 24-bit ``fg:#rrggbb bg:#rrggbb`` styles natively inside
``prompt_toolkit``, seamlessly blending transparent pixels with the active theme's
background color.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


CompanionIconMode = Literal["auto", "lain", "pink", "none"]
ICON_MODES: tuple[CompanionIconMode, ...] = ("auto", "lain", "pink", "none")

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


# 24x24 TrueColor pixel icons (baked from user sprites; '.' = transparent).
LAIN_ICON = PixelIcon(
    name="lain",
    palette={
        "A": "#ebdad6",
        "B": "#6b555a",
        "C": "#b49d9b",
        "D": "#5e3431",
        "E": "#32171d",
        "F": "#826e70",
        "G": "#c1afad",
        "H": "#4e3441",
        "I": "#2c141c",
        "J": "#442b36",
        "K": "#4a323c",
        "L": "#fae9e4",
        "M": "#341b25",
        "N": "#3a222c",
        "O": "#796568",
        "P": "#6d585c",
        "Q": "#867376",
        "R": "#998687",
        "S": "#c9b7b6",
        "T": "#a99696",
        "U": "#3e2530",
        "V": "#5b454b",
        "W": "#533b44",
        "X": "#dac8c6",
    },
    rows=(
        ".........IMMMMMI........",
        ".......IMJHHHHKJII......",
        "......EUKHHHHHHHKNI.....",
        ".....IJHHHHWHHHHHHUI....",
        "....IJHHHHHHHHHHHHHN....",
        "....MHHHHMNKWHHHHHHKI...",
        "...IJHHHHWRKHHKHHHHHN...",
        "...IHHHNJBTKHJUHHJVJWM..",
        "...JHJHNJOTJHJNKHKSOSN..",
        "...JHMKJHTTMHJOUJNPAPI..",
        "..IJHMKHVRTVHKTUJKSWSJ..",
        "..MJKMKVQOROJWTPBBNKNI..",
        "..MUJMKTAGSCBOAASRNKJI..",
        "..INJMBOPPQLTAOPPQNUNM..",
        "...MKFPSEEXLLLREDXNJVI..",
        "...IBXOSDDXLLLCDDTBVQ...",
        "...IKAPACCLLLLACSRCRW...",
        ".....IIQLLLLSLLLABJI....",
        "......UITLLLLLLLPIHI....",
        "........MKCXASRN.IHI....",
        "........PRKRROBQKIJ.....",
        ".......QCVIOOVIOSKU.....",
        "......OALXKIIIOLLRN.....",
        "......PQQQOIIKQQQPK.....",
    ),
)

PINK_ICON = PixelIcon(
    name="pink",
    palette={
        "A": "#da98a2",
        "B": "#8a6369",
        "C": "#74595e",
        "D": "#a89190",
        "E": "#4b2b33",
        "F": "#e0d5d3",
        "G": "#5f3944",
        "H": "#a48e7d",
        "I": "#c87e90",
        "J": "#a47d86",
        "K": "#dac99e",
        "L": "#974a33",
        "M": "#3e202b",
        "N": "#fea5bb",
        "O": "#8b5665",
        "P": "#945c6b",
        "Q": "#fdf4f0",
        "R": "#9b6271",
        "S": "#a76979",
        "T": "#b87485",
        "U": "#764754",
        "V": "#c37b8d",
        "W": "#341923",
        "X": "#e794a8",
    },
    rows=(
        ".........EUUUUE.........",
        ".......WSANNNNASW.......",
        ".....WONNNNNNNNNNOW.....",
        "....MBNNNANNNNXNNNPW....",
        "....ONNNTSNNNNSTNNNO....",
        "...EANAANNNNNNNAAANAE...",
        "...BNNAPNAVNNXANPANNB...",
        "..WXNNTVNXPNNAINTTNNXW..",
        "..WASNONXVPNNATXNONPAW..",
        "..ONONONASPNNVPSNONPNB..",
        "..RNONONRCPNNCCSNONPNR..",
        "..RNOVTSBABSNBJBAONPNR..",
        "..RTBTSBDFCSADFFSONOAR..",
        "..ROBTPEEEFOVDEEEUNOOR..",
        "..RDRTCBECFDBFCEBCNRJR..",
        "..RDONBHLBQFDQBLHCAOJR..",
        "..ROSNBABDQQQQDBAOXPOR..",
        ".EXGAPVFQQQQQQQQAIRIGXE.",
        ".PBUNUSCFQQFFQQFCSUNUOP.",
        "..WTVOAUCDFQQFDCBVPXSW..",
        "..CAOOATOBCDDCDBVVPSAG..",
        "..GGPGICCBFDDFDCUVUPEG..",
        "....GGOHKBCCBCBAAPGB....",
        "......EAKDBGCCHKAG......",
    ),
)

PIXEL_ICONS: dict[str, PixelIcon] = {
    "lain": LAIN_ICON,
    "pink": PINK_ICON,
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
