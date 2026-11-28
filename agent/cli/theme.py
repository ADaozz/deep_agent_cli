"""Unified TUI theme templates, semantic tokens, syntax styling, and registry.

Architecture:
    Base Palette (Layer 1) -> Semantic Tokens (Layer 2)
    + Syntax Palette (Layer 3 -> dynamic Pygments Style)
    + Companion Palette (Layer 4 -> Lain sidebar)

All four rendering pipelines (prompt_toolkit Chrome, Rich Transcript &
Interactions, Pygments CodeRenderer, and Lain Companion) consume one immutable
``TuiTheme`` instance so switching themes at runtime updates the entire UI
consistently in O(viewport) time.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Any, Literal, Mapping

from prompt_toolkit.styles import Style as PtkStyle
from pygments.style import Style as PygmentsStyle
from pygments.styles import get_style_by_name
from pygments.token import (
    Comment,
    Error,
    Generic,
    Keyword,
    Name,
    Number,
    Operator,
    Punctuation,
    String,
    Text as PygmentsText,
    Token,
    Whitespace,
)
from pygments.util import ClassNotFound
import yaml

from agent.cli.vscode_dark_plus import VSCodeDarkPlusStyle


ActionCategory = Literal[
    "command",
    "mutation",
    "delete",
    "explore",
    "web_mcp",
    "agent",
    "error",
]
AppearanceMode = Literal["dark", "light", "ansi"]

UI_STATE_FILENAME = "ui_state.json"
THEMES_DIRNAME = "themes"
_MAX_THEME_FILE_BYTES = 256 * 1024

_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

_RICH_TO_PTK_COLORS: dict[str, str] = {
    "default": "",
    "black": "ansiblack",
    "red": "ansired",
    "green": "ansigreen",
    "yellow": "ansiyellow",
    "blue": "ansiblue",
    "magenta": "ansimagenta",
    "cyan": "ansicyan",
    "white": "ansiwhite",
    "gray": "ansigray",
    "grey": "ansigray",
    "bright_black": "ansibrightblack",
    "bright_red": "ansibrightred",
    "bright_green": "ansibrightgreen",
    "bright_yellow": "ansibrightyellow",
    "bright_blue": "ansibrightblue",
    "bright_magenta": "ansibrightmagenta",
    "bright_cyan": "ansibrightcyan",
    "bright_white": "ansiwhite",
}
_PTK_TO_RICH_COLORS: dict[str, str] = {
    ptk: rich for rich, ptk in _RICH_TO_PTK_COLORS.items() if ptk and rich != "grey"
}
_PTK_TO_RICH_COLORS["ansiwhite"] = "white"
_PTK_TO_RICH_COLORS["ansidefault"] = ""

_VALID_STYLE_MODIFIERS = frozenset({
    "bold", "nobold", "italic", "noitalic", "underline", "nounderline",
    "dim", "reverse", "noreverse", "strike",
})


def _is_valid_color(value: str) -> bool:
    token = value.strip().lower()
    if not token or token == "default":
        return True
    if _HEX_RE.match(token):
        return True
    return token in _RICH_TO_PTK_COLORS or token in _PTK_TO_RICH_COLORS


def _is_valid_style(value: str) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text:
        return True
    parts = text.split()
    idx = 0
    while idx < len(parts):
        part = parts[idx].lower()
        if part == "on":
            idx += 1
            if idx >= len(parts) or not _is_valid_color(parts[idx]):
                return False
        elif part.startswith("bg:"):
            if not _is_valid_color(part[3:]):
                return False
        elif part.startswith("fg:"):
            if not _is_valid_color(part[3:]):
                return False
        elif part in _VALID_STYLE_MODIFIERS or _is_valid_color(part):
            pass
        else:
            return False
        idx += 1
    return True


def to_ptk_color(color: str) -> str:
    """Convert a Rich/ANSI/hex color string into prompt_toolkit syntax."""
    token = color.strip()
    if not token or token.lower() in {"default", "ansidefault"}:
        return ""
    if _HEX_RE.match(token):
        return token.lower()
    lower = token.lower()
    if lower in _RICH_TO_PTK_COLORS:
        return _RICH_TO_PTK_COLORS[lower]
    if lower in _PTK_TO_RICH_COLORS:
        return lower
    return token


def to_rich_color(color: str) -> str:
    """Convert a prompt_toolkit/ANSI/hex color string into Rich syntax."""
    token = color.strip()
    if not token or token.lower() in {"default", "ansidefault"}:
        return ""
    if _HEX_RE.match(token):
        return token.lower()
    lower = token.lower()
    if lower in _PTK_TO_RICH_COLORS:
        return _PTK_TO_RICH_COLORS[lower]
    if lower in _RICH_TO_PTK_COLORS:
        return lower
    return token


def to_ptk_style(style: str, *, bg: str = "", fg: str = "", extra: str = "") -> str:
    """Build a prompt_toolkit style string from optional style/bg/fg parts."""
    parts: list[str] = []
    if bg:
        ptk_bg = to_ptk_color(bg)
        if ptk_bg:
            parts.append(f"bg:{ptk_bg}")
    if fg:
        ptk_fg = to_ptk_color(fg)
        if ptk_fg:
            parts.append(ptk_fg)
    if style:
        tokens = style.strip().split()
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            low = tok.lower()
            if low == "on" and i + 1 < len(tokens):
                c = to_ptk_color(tokens[i + 1])
                if c:
                    parts.append(f"bg:{c}")
                i += 2
                continue
            if low.startswith("bg:"):
                c = to_ptk_color(tok[3:])
                if c:
                    parts.append(f"bg:{c}")
            elif low.startswith("fg:"):
                c = to_ptk_color(tok[3:])
                if c:
                    parts.append(c)
            elif low in _VALID_STYLE_MODIFIERS:
                parts.append(low)
            else:
                c = to_ptk_color(tok)
                if c:
                    parts.append(c)
            i += 1
    if extra:
        parts.extend(extra.split())
    return " ".join(part for part in parts if part)


def to_rich_style(style: str, *, fg: str = "", bg: str = "", bold: bool = False, italic: bool = False) -> str:
    """Build a Rich style string from optional style/fg/bg/modifiers."""
    parts: list[str] = []
    if bold:
        parts.append("bold")
    if italic:
        parts.append("italic")
    if fg:
        rfg = to_rich_color(fg)
        if rfg:
            parts.append(rfg)
    if bg:
        rbg = to_rich_color(bg)
        if rbg:
            parts.append(f"on {rbg}")
    if style:
        tokens = style.strip().split()
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            low = tok.lower()
            if low == "on" and i + 1 < len(tokens):
                c = to_rich_color(tokens[i + 1])
                if c:
                    parts.append(f"on {c}")
                i += 2
                continue
            if low.startswith("bg:"):
                c = to_rich_color(tok[3:])
                if c:
                    parts.append(f"on {c}")
            elif low.startswith("fg:"):
                c = to_rich_color(tok[3:])
                if c:
                    parts.append(c)
            elif low in _VALID_STYLE_MODIFIERS:
                if low not in {"noreverse", "nobold", "noitalic", "nounderline"}:
                    parts.append(low)
            else:
                c = to_rich_color(tok)
                if c:
                    parts.append(c)
            i += 1
    return " ".join(part for part in parts if part)


@dataclass(frozen=True)
class ThemePalette:
    """Layer 1 base colors from which semantic tokens derive."""

    canvas_bg: str = "#08090b"
    surface_bg: str = "#303030"
    surface_elevated_bg: str = "#404040"
    selection_bg: str = "#264f78"
    text: str = "#d0d0d0"
    text_strong: str = "#ffffff"
    text_muted: str = "#888888"
    border: str = "#505050"
    accent: str = "#00d7e6"
    accent_secondary: str = "#72d5e8"
    success: str = "green"
    warning: str = "yellow"
    error: str = "red"
    info: str = "#3b82f6"
    command: str = "magenta"


@dataclass(frozen=True)
class ThemeTokens:
    """Layer 2 semantic UI tokens consumed by Chrome, Transcript, and Interactions."""

    # Chrome / Header / Dividers
    title_brand: str = "bold #00d7e6"
    title_version: str = "#777777"
    title_divider: str = "#505050"
    transcript_rule: str = "#303030"

    # Editors & Draft Blocks
    editor_bg: str = "#303030"
    editor_fg: str = "#ffffff"
    secret_editor_bg: str = "#262112"
    secret_editor_fg: str = "#ffffff"
    secret_editor_border: str = "ansiyellow"
    secret_editor_prompt: str = "ansiyellow bold"
    pasted_bg: str = "#245c38"
    pasted_fg: str = "#e8ffe8"
    skill_bg: str = "#254b70"
    skill_fg: str = "#e8f4ff"
    selection_bg: str = "#264f78"
    selection_fg: str = "#ffffff"
    pinned_turn_bg: str = "#303030"
    pinned_turn_fg: str = "#ffffff"
    pinned_turn_label: str = "ansigreen"

    # Footer / Status / Banners
    footer_fg: str = "#858585"
    footer_workspace: str = "ansigreen"
    footer_resume_id: str = "ansicyan"
    footer_model: str = "ansiyellow"
    status_fg: str = "ansicyan bold"
    status_message: str = "#aaaaaa nobold"
    interaction_fg: str = "#d0d0d0"
    interaction_divider: str = "#3b82f6"
    attachments_fg: str = "#72d5e8"
    back_to_bottom_bg: str = "#163a5f"
    back_to_bottom_fg: str = "#d7edff"
    process_banner_bg: str = "#183a2c"
    process_banner_fg: str = "#b8ffda"

    # Borderless Inline Slash Command Completion Menu (strictly zero bg:)
    completion_selected_marker: str = "#00d7e6 bold"
    completion_selected_name: str = "#00d7e6 bold"
    completion_selected_meta: str = "#d0d0d0"
    completion_name: str = "#d0d0d0"
    completion_meta: str = "#777777"
    completion_more: str = "#777777"

    # Transcript Messages & Tool Cards
    user_bubble_fg: str = "white"
    user_bubble_bg: str = "#303030"
    user_bubble_pending_bg: str = "#404040"
    user_attachment_fg: str = "bright_cyan"
    thinking_title: str = "bold #888888"
    thinking_body: str = "italic #888888"
    thinking_hint: str = "#888888"
    system_notice: str = "yellow"
    system_body: str = "white"
    command_panel_title: str = "magenta"
    error_text: str = "red"
    tree_branch: str = "dim"
    muted_text: str = "dim"
    hunk_header: str = "bold cyan"
    url_text: str = "bright_cyan"
    header_brand: str = "bold bright_cyan"

    # Tool Status Markers
    status_running: str = "green"
    status_completed: str = "green"
    status_waiting: str = "yellow"
    status_error: str = "#888888"

    # Diff Palette
    diff_add_bg: str = "#005f00"
    diff_add_marker: str = "#00af00"
    diff_add_stat: str = "#13a10e"
    diff_delete_bg: str = "#5f0000"
    diff_delete_marker: str = "#af0000"
    diff_delete_stat: str = "#c50f1f"
    diff_trail_bg: str = "#0c0c0c"
    diff_line_fg: str = "white"

    # Tool Execution Action Verbs (7 semantic categories) + Operand
    title_operand: str = "bold"
    action_command: str = "bold #e5c07b"
    action_mutation: str = "bold #00d7e6"
    action_delete: str = "bold #f47067"
    action_explore: str = "bold #79b8ff"
    action_web_mcp: str = "bold #c792ea"
    action_agent: str = "bold #4ec9b0"
    action_error: str = "bold #f47067"

    # Interaction Panels
    interaction_human_title: str = "bold bright_cyan"
    interaction_human_selected: str = "bold cyan"
    interaction_approval_title: str = "bold yellow"
    interaction_approval_selected: str = "bold yellow"
    interaction_secret_title: str = "bold yellow"
    interaction_secret_selected: str = "bold yellow"
    interaction_current_badge: str = "bold bright_cyan"
    interaction_recommend: str = "cyan"
    interaction_impact: str = "yellow"
    interaction_custom_hint: str = "cyan"
    interaction_error: str = "red"

    # MCP Status
    mcp_connected: str = "green"
    mcp_error: str = "red"


@dataclass(frozen=True)
class SyntaxPalette:
    """Layer 3 syntax highlighting palette mapped to a Pygments Style."""

    base: str = "vscode-dark-plus"
    fg: str = "#D4D4D4"
    bg: str = "#1E1E1E"
    highlight: str = "#264F78"
    comment: str = "#6A9955"
    keyword: str = "#569CD6"
    string: str = "#CE9178"
    number: str = "#B5CEA8"
    regex: str = "#D16969"
    escape: str = "#D7BA7D"
    invalid: str = "#F44747"
    function: str = "#DCDCAA"
    type: str = "#4EC9B0"
    control: str = "#C586C0"
    variable: str = "#9CDCFE"
    constant: str = "#4FC1FF"
    label: str = "#C8C8C8"


@dataclass(frozen=True)
class CompanionPalette:
    """Layer 4 Lain Companion sidebar palette."""

    background: str = "#0B090D"
    border: str = "#503A49"
    accent: str = "#F18AB6"
    muted: str = "#927F8B"
    text: str = "#E8DBE3"
    lain_bubble: str = "#151017"
    user_bubble: str = "#442738"
    heatmap: tuple[str, str, str, str] = ("#FFFFFF", "#FFD5EC", "#F7BDD7", "#F18AB6")
    failed: str = "#FF5585"


_DEFAULT_SYNTAX = SyntaxPalette()
_DEFAULT_COMPANION = CompanionPalette()


@lru_cache(maxsize=32)
def build_pygments_style(name: str, syntax: SyntaxPalette) -> type[PygmentsStyle]:
    """Synthesize and cache a Pygments Style class from a ``SyntaxPalette``."""
    if syntax == _DEFAULT_SYNTAX and syntax.base == "vscode-dark-plus":
        return VSCodeDarkPlusStyle
    if syntax.base not in {"", "vscode-dark-plus", "custom"} and syntax == replace(_DEFAULT_SYNTAX, base=syntax.base):
        try:
            return get_style_by_name(syntax.base)
        except ClassNotFound:
            pass
    styles = {
        Token: syntax.fg,
        PygmentsText: syntax.fg,
        Whitespace: syntax.fg,
        Punctuation: syntax.fg,
        Operator: syntax.fg,
        Operator.Word: syntax.keyword,
        Comment: syntax.comment,
        Comment.Hashbang: syntax.comment,
        Comment.Multiline: syntax.comment,
        Comment.Preproc: syntax.keyword,
        Comment.Special: syntax.comment,
        Keyword: syntax.keyword,
        Keyword.Constant: syntax.keyword,
        Keyword.Declaration: syntax.keyword,
        Keyword.Namespace: syntax.control,
        Keyword.Pseudo: syntax.keyword,
        Keyword.Reserved: syntax.control,
        Keyword.Type: syntax.keyword,
        Name: syntax.variable,
        Name.Attribute: syntax.variable,
        Name.Builtin: syntax.keyword,
        Name.Builtin.Pseudo: syntax.keyword,
        Name.Class: syntax.type,
        Name.Constant: syntax.constant,
        Name.Decorator: syntax.type,
        Name.Entity: syntax.escape,
        Name.Exception: syntax.type,
        Name.Function: syntax.function,
        Name.Function.Magic: syntax.function,
        Name.Label: syntax.label,
        Name.Namespace: syntax.type,
        Name.Other: syntax.variable,
        Name.Property: syntax.variable,
        Name.Tag: syntax.keyword,
        Name.Variable: syntax.variable,
        Name.Variable.Class: syntax.variable,
        Name.Variable.Global: syntax.variable,
        Name.Variable.Instance: syntax.variable,
        Name.Variable.Magic: syntax.keyword,
        Number: syntax.number,
        Number.Bin: syntax.number,
        Number.Float: syntax.number,
        Number.Hex: syntax.number,
        Number.Integer: syntax.number,
        Number.Integer.Long: syntax.number,
        Number.Oct: syntax.number,
        String: syntax.string,
        String.Affix: syntax.string,
        String.Backtick: syntax.string,
        String.Char: syntax.string,
        String.Delimiter: syntax.string,
        String.Doc: syntax.string,
        String.Double: syntax.string,
        String.Escape: syntax.escape,
        String.Heredoc: syntax.string,
        String.Interpol: syntax.keyword,
        String.Other: syntax.string,
        String.Regex: syntax.regex,
        String.Single: syntax.string,
        String.Symbol: syntax.string,
        Generic.Deleted: syntax.string,
        Generic.Emph: f"italic {syntax.control}".strip(),
        Generic.Error: syntax.invalid,
        Generic.Heading: f"bold {syntax.keyword}".strip(),
        Generic.Inserted: syntax.number,
        Generic.Output: syntax.fg,
        Generic.Prompt: syntax.keyword,
        Generic.Strong: f"bold {syntax.keyword}".strip(),
        Generic.Subheading: f"bold {syntax.keyword}".strip(),
        Generic.Traceback: syntax.invalid,
        Error: syntax.invalid,
    }
    safe = re.sub(r"[^a-zA-Z0-9_]", "_", name) or "custom"
    attrs = {
        "name": f"deep-agent-{name}",
        "background_color": syntax.bg or "#000000",
        "highlight_color": syntax.highlight or "#264F78",
        "line_number_color": syntax.fg or "#D4D4D4",
        "styles": styles,
    }
    return type(f"ThemePygmentsStyle_{safe}", (PygmentsStyle,), attrs)


@dataclass(frozen=True)
class TuiTheme:
    """Complete immutable theme driving all four TUI rendering pipelines."""

    name: str
    label: str
    description: str
    appearance: AppearanceMode = "dark"
    palette: ThemePalette = field(default_factory=ThemePalette)
    tokens: ThemeTokens = field(default_factory=ThemeTokens)
    syntax: SyntaxPalette = field(default_factory=SyntaxPalette)
    companion: CompanionPalette = field(default_factory=CompanionPalette)
    source: str = "builtin"
    revision: int = 0

    @property
    def key(self) -> tuple[Any, ...]:
        """Cache key identifying this exact theme definition across render caches."""
        return (self.name, self.revision, self.palette, self.tokens, self.syntax, self.companion)

    def with_companion(self, companion: CompanionPalette) -> "TuiTheme":
        if companion == self.companion:
            return self
        return replace(self, companion=companion)

    def action_style(self, category: ActionCategory) -> str:
        """Rich style string for a tool execution action verb category."""
        mapping: dict[ActionCategory, str] = {
            "command": self.tokens.action_command,
            "mutation": self.tokens.action_mutation,
            "delete": self.tokens.action_delete,
            "explore": self.tokens.action_explore,
            "web_mcp": self.tokens.action_web_mcp,
            "agent": self.tokens.action_agent,
            "error": self.tokens.action_error,
        }
        return to_rich_style(mapping.get(category, self.tokens.action_agent))

    def pygments_style(self) -> type[PygmentsStyle]:
        return build_pygments_style(self.name, self.syntax)

    def ptk_style(self, *, companion: CompanionPalette | None = None) -> PtkStyle:
        """Build the prompt_toolkit ``Style`` for Chrome, inline completion, and Companion."""
        t = self.tokens
        p = self.palette
        c = companion or self.companion
        rules = {
            "app-canvas": to_ptk_style("", bg=p.canvas_bg, fg=p.text),
            "title-brand": to_ptk_style(t.title_brand),
            "title-version": to_ptk_style(t.title_version),
            "title-divider": to_ptk_style(t.title_divider),
            "editor": to_ptk_style("", bg=t.editor_bg, fg=t.editor_fg),
            "secret-editor": to_ptk_style("", bg=t.secret_editor_bg, fg=t.secret_editor_fg),
            "secret-editor-border": to_ptk_style(t.secret_editor_border),
            "secret-editor-prompt": to_ptk_style(t.secret_editor_prompt),
            "pasted-content": to_ptk_style("", bg=t.pasted_bg, fg=t.pasted_fg),
            "skill-block": to_ptk_style("bold", bg=t.skill_bg, fg=t.skill_fg),
            "transcript-selection": to_ptk_style("noreverse", bg=t.selection_bg, fg=t.selection_fg),
            "pinned-turn": to_ptk_style("", bg=t.pinned_turn_bg, fg=t.pinned_turn_fg),
            "pinned-turn-label": to_ptk_style(t.pinned_turn_label),
            "footer": to_ptk_style(t.footer_fg),
            "footer-workspace": to_ptk_style(t.footer_workspace),
            "footer-resume-id": to_ptk_style(t.footer_resume_id),
            "footer-model": to_ptk_style(t.footer_model),
            "status": to_ptk_style(t.status_fg),
            "status-message": to_ptk_style(t.status_message),
            "interaction": to_ptk_style(t.interaction_fg),
            "attachments": to_ptk_style(t.attachments_fg),
            "back-to-bottom": to_ptk_style("", bg=t.back_to_bottom_bg, fg=t.back_to_bottom_fg),
            "process-input-banner": to_ptk_style("bold", bg=t.process_banner_bg, fg=t.process_banner_fg),
            "interaction-divider": to_ptk_style(t.interaction_divider),
            # Borderless inline slash command completion menu: NEVER emit bg:.
            "completion-inline": "",
            "completion-selected-marker": _strip_ptk_bg(to_ptk_style(t.completion_selected_marker)),
            "completion-selected-name": _strip_ptk_bg(to_ptk_style(t.completion_selected_name)),
            "completion-selected-meta": _strip_ptk_bg(to_ptk_style(t.completion_selected_meta)),
            "completion-name": _strip_ptk_bg(to_ptk_style(t.completion_name)),
            "completion-meta": _strip_ptk_bg(to_ptk_style(t.completion_meta)),
            "completion-more": _strip_ptk_bg(to_ptk_style(t.completion_more)),
            # Lain Companion sidebar classes
            "companion-pane": to_ptk_style("", bg=c.background, fg=c.text),
            "companion-border": to_ptk_style(c.border),
            "companion-accent": to_ptk_style(c.accent),
            "companion-muted": to_ptk_style(c.muted),
            "companion-text": to_ptk_style(c.text),
            "companion-failed": to_ptk_style("bold", fg=c.failed),
        }
        return PtkStyle.from_dict(rules)

    def to_template_dict(self) -> dict[str, Any]:
        """Serialize into a clean YAML/JSON-friendly template mapping."""
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "appearance": self.appearance,
            "palette": {f.name: getattr(self.palette, f.name) for f in fields(ThemePalette)},
            "tokens": {f.name: getattr(self.tokens, f.name) for f in fields(ThemeTokens)},
            "syntax": {f.name: getattr(self.syntax, f.name) for f in fields(SyntaxPalette)},
            "companion": {
                "background": self.companion.background,
                "border": self.companion.border,
                "accent": self.companion.accent,
                "muted": self.companion.muted,
                "text": self.companion.text,
                "lain_bubble": self.companion.lain_bubble,
                "user_bubble": self.companion.user_bubble,
                "heatmap": list(self.companion.heatmap),
                "failed": self.companion.failed,
            },
        }


def _strip_ptk_bg(style: str) -> str:
    return " ".join(part for part in style.split() if not part.lower().startswith("bg:"))


def derive_tokens_from_palette(palette: ThemePalette, *, appearance: AppearanceMode = "dark") -> ThemeTokens:
    """Automatically derive a complete, high-contrast ``ThemeTokens`` set from a ``ThemePalette``."""
    is_ansi = appearance == "ansi"
    accent_bold = f"bold {palette.accent}".strip()
    warn_bold = f"bold {palette.warning}".strip()
    return ThemeTokens(
        title_brand=accent_bold,
        title_version=palette.text_muted,
        title_divider=palette.border,
        transcript_rule=palette.border,
        editor_bg=palette.surface_bg,
        editor_fg=palette.text_strong,
        secret_editor_bg="" if is_ansi else palette.surface_elevated_bg,
        secret_editor_fg=palette.text_strong,
        secret_editor_border=palette.warning,
        secret_editor_prompt=warn_bold,
        pasted_bg="" if is_ansi else palette.surface_elevated_bg,
        pasted_fg=palette.success,
        skill_bg="" if is_ansi else palette.selection_bg,
        skill_fg=palette.text_strong,
        selection_bg=palette.selection_bg,
        selection_fg=palette.text_strong,
        pinned_turn_bg=palette.surface_bg,
        pinned_turn_fg=palette.text_strong,
        pinned_turn_label=palette.success,
        footer_fg=palette.text_muted,
        footer_workspace=palette.success,
        footer_resume_id=palette.accent,
        footer_model=palette.warning,
        status_fg=accent_bold,
        status_message=f"{palette.text_muted} nobold".strip(),
        interaction_fg=palette.text,
        interaction_divider=palette.border,
        attachments_fg=palette.accent_secondary,
        back_to_bottom_bg="" if is_ansi else palette.selection_bg,
        back_to_bottom_fg=palette.text_strong,
        process_banner_bg="" if is_ansi else palette.surface_elevated_bg,
        process_banner_fg=palette.success,
        completion_selected_marker=f"{palette.accent} bold".strip(),
        completion_selected_name=f"{palette.accent} bold".strip(),
        completion_selected_meta=palette.text,
        completion_name=palette.text,
        completion_meta=palette.text_muted,
        completion_more=palette.text_muted,
        user_bubble_fg=palette.text_strong,
        user_bubble_bg=palette.surface_bg,
        user_bubble_pending_bg=palette.surface_elevated_bg,
        user_attachment_fg=palette.accent_secondary,
        thinking_title=f"bold {palette.text_muted}".strip(),
        thinking_body=f"italic {palette.text_muted}".strip(),
        thinking_hint=palette.text_muted,
        system_notice=palette.warning,
        system_body=palette.text,
        command_panel_title=palette.command,
        error_text=palette.error,
        tree_branch="dim",
        muted_text="dim",
        hunk_header=accent_bold,
        url_text=palette.accent_secondary,
        header_brand=accent_bold,
        status_running=palette.success,
        status_completed=palette.success,
        status_waiting=palette.warning,
        status_error=palette.text_muted,
        diff_add_bg="" if is_ansi else "#064724",
        diff_add_marker=palette.success,
        diff_add_stat=palette.success,
        diff_delete_bg="" if is_ansi else "#4e1422",
        diff_delete_marker=palette.error,
        diff_delete_stat=palette.error,
        diff_trail_bg="" if is_ansi else palette.canvas_bg,
        diff_line_fg=palette.text_strong,
        title_operand="bold",
        action_command=f"bold {palette.warning}".strip(),
        action_mutation=f"bold {palette.accent}".strip(),
        action_delete=f"bold {palette.error}".strip(),
        action_explore=f"bold {palette.info}".strip(),
        action_web_mcp=f"bold {palette.command}".strip(),
        action_agent=f"bold {palette.success}".strip(),
        action_error=f"bold {palette.error}".strip(),
        interaction_human_title=accent_bold,
        interaction_human_selected=accent_bold,
        interaction_approval_title=warn_bold,
        interaction_approval_selected=warn_bold,
        interaction_secret_title=warn_bold,
        interaction_secret_selected=warn_bold,
        interaction_current_badge=accent_bold,
        interaction_recommend=palette.accent,
        interaction_impact=palette.warning,
        interaction_custom_hint=palette.accent,
        interaction_error=palette.error,
        mcp_connected=palette.success,
        mcp_error=palette.error,
    )


def derive_companion_from_palette(palette: ThemePalette) -> CompanionPalette:
    """Derive a coordinated Companion palette when a custom theme omits ``companion``."""
    return CompanionPalette(
        background=palette.canvas_bg,
        border=palette.border,
        accent=palette.accent,
        muted=palette.text_muted,
        text=palette.text,
        lain_bubble=palette.surface_bg,
        user_bubble=palette.surface_elevated_bg,
        heatmap=(palette.text_strong, palette.accent_secondary, palette.info, palette.accent),
        failed=palette.error,
    )


# ---------------------------------------------------------------------------
# Built-in Theme Presets (4 curated presets; Lain Violet is the default)
# ---------------------------------------------------------------------------

CLASSIC_THEME = TuiTheme(
    name="classic",
    label="Classic",
    description="Classic dark slate & cyan theme with VS Code Dark+ syntax",
    appearance="dark",
    palette=ThemePalette(),
    tokens=ThemeTokens(),
    syntax=_DEFAULT_SYNTAX,
    companion=_DEFAULT_COMPANION,
)

LAIN_VIOLET_THEME = TuiTheme(
    name="lain-violet",
    label="Lain Violet",
    description="Wired pink-violet dark theme coordinated with Lain Companion",
    appearance="dark",
    palette=ThemePalette(
        canvas_bg="#0d0a12",
        surface_bg="#1c1526",
        surface_elevated_bg="#291e38",
        selection_bg="#4d2649",
        text="#ede2ec",
        text_strong="#fff6fb",
        text_muted="#96829b",
        border="#503a49",
        accent="#f18ab6",
        accent_secondary="#c084fc",
        success="#7ee2b8",
        warning="#f6c177",
        error="#ff5585",
        info="#c084fc",
        command="#e0aaff",
    ),
    tokens=ThemeTokens(
        title_brand="bold #f18ab6",
        title_version="#96829b",
        title_divider="#503a49",
        transcript_rule="#35263d",
        editor_bg="#1c1526",
        editor_fg="#fff6fb",
        secret_editor_bg="#2b1f18",
        secret_editor_fg="#fff6fb",
        secret_editor_border="#f6c177",
        secret_editor_prompt="#f6c177 bold",
        pasted_bg="#1d3b32",
        pasted_fg="#d8fff0",
        skill_bg="#3a2352",
        skill_fg="#f5e8ff",
        selection_bg="#4d2649",
        selection_fg="#fff6fb",
        pinned_turn_bg="#241a31",
        pinned_turn_fg="#fff6fb",
        pinned_turn_label="#f18ab6",
        footer_fg="#96829b",
        footer_workspace="#7ee2b8",
        footer_resume_id="#f18ab6",
        footer_model="#f6c177",
        status_fg="#f18ab6 bold",
        status_message="#b59fb8 nobold",
        interaction_fg="#ede2ec",
        interaction_divider="#7a4c7a",
        attachments_fg="#c084fc",
        back_to_bottom_bg="#3b204d",
        back_to_bottom_fg="#fce7f3",
        process_banner_bg="#1c3830",
        process_banner_fg="#a7f3d0",
        completion_selected_marker="#f18ab6 bold",
        completion_selected_name="#f18ab6 bold",
        completion_selected_meta="#ede2ec",
        completion_name="#ede2ec",
        completion_meta="#96829b",
        completion_more="#96829b",
        user_bubble_fg="#fff6fb",
        user_bubble_bg="#231930",
        user_bubble_pending_bg="#312242",
        user_attachment_fg="#c084fc",
        thinking_title="bold #96829b",
        thinking_body="italic #96829b",
        thinking_hint="#96829b",
        system_notice="#f6c177",
        system_body="#ede2ec",
        command_panel_title="#c084fc",
        error_text="#ff5585",
        tree_branch="#786382",
        muted_text="#96829b",
        hunk_header="bold #c084fc",
        url_text="#f18ab6",
        header_brand="bold #f18ab6",
        status_running="#7ee2b8",
        status_completed="#7ee2b8",
        status_waiting="#f6c177",
        status_error="#96829b",
        diff_add_bg="#064724",
        diff_add_marker="#5ce1a8",
        diff_add_stat="#7ee2b8",
        diff_delete_bg="#4e1422",
        diff_delete_marker="#ff5585",
        diff_delete_stat="#ff6b9d",
        diff_trail_bg="#120e18",
        diff_line_fg="#fff6fb",
        title_operand="bold #fff6fb",
        action_command="bold #f6c177",
        action_mutation="bold #f18ab6",
        action_delete="bold #ff5585",
        action_explore="bold #c084fc",
        action_web_mcp="bold #e0aaff",
        action_agent="bold #7ee2b8",
        action_error="bold #ff5585",
        interaction_human_title="bold #f18ab6",
        interaction_human_selected="bold #f18ab6",
        interaction_approval_title="bold #f6c177",
        interaction_approval_selected="bold #f6c177",
        interaction_secret_title="bold #f6c177",
        interaction_secret_selected="bold #f6c177",
        interaction_current_badge="bold #f18ab6",
        interaction_recommend="#c084fc",
        interaction_impact="#f6c177",
        interaction_custom_hint="#f18ab6",
        interaction_error="#ff5585",
        mcp_connected="#7ee2b8",
        mcp_error="#ff5585",
    ),
    syntax=SyntaxPalette(
        base="custom",
        fg="#ede2ec",
        bg="#15101c",
        highlight="#4d2649",
        comment="#7b688a",
        keyword="#f18ab6",
        string="#f6c177",
        number="#ebbcba",
        regex="#ff85a1",
        escape="#e0aaff",
        invalid="#ff5585",
        function="#9ccfd8",
        type="#c4a7e7",
        control="#c084fc",
        variable="#ede2ec",
        constant="#f7bdd7",
        label="#d9c6db",
    ),
    companion=CompanionPalette(
        background="#0B090D",
        border="#503A49",
        accent="#F18AB6",
        muted="#927F8B",
        text="#E8DBE3",
        lain_bubble="#151017",
        user_bubble="#442738",
        heatmap=("#FFF6FB", "#FFD5EC", "#F7BDD7", "#F18AB6"),
        failed="#FF5585",
    ),
)

TOKYO_NIGHT_THEME = TuiTheme(
    name="tokyo-night",
    label="Tokyo Night",
    description="Cool blue-indigo dark theme with crisp contrast",
    appearance="dark",
    palette=ThemePalette(
        canvas_bg="#1a1b26",
        surface_bg="#24283b",
        surface_elevated_bg="#2f3549",
        selection_bg="#33467c",
        text="#c0caf5",
        text_strong="#ffffff",
        text_muted="#737aa2",
        border="#3b4261",
        accent="#7dcfff",
        accent_secondary="#7aa2f7",
        success="#9ece6a",
        warning="#e0af68",
        error="#f7768e",
        info="#7aa2f7",
        command="#bb9af7",
    ),
    tokens=ThemeTokens(
        title_brand="bold #7dcfff",
        title_version="#737aa2",
        title_divider="#3b4261",
        transcript_rule="#292e42",
        editor_bg="#24283b",
        editor_fg="#c0caf5",
        secret_editor_bg="#2b261d",
        secret_editor_fg="#ffffff",
        secret_editor_border="#e0af68",
        secret_editor_prompt="#e0af68 bold",
        pasted_bg="#20382e",
        pasted_fg="#d5f7e6",
        skill_bg="#283457",
        skill_fg="#dbeafe",
        selection_bg="#33467c",
        selection_fg="#ffffff",
        pinned_turn_bg="#24283b",
        pinned_turn_fg="#c0caf5",
        pinned_turn_label="#9ece6a",
        footer_fg="#737aa2",
        footer_workspace="#9ece6a",
        footer_resume_id="#7dcfff",
        footer_model="#e0af68",
        status_fg="#7dcfff bold",
        status_message="#9aa5ce nobold",
        interaction_fg="#c0caf5",
        interaction_divider="#3b4261",
        attachments_fg="#7aa2f7",
        back_to_bottom_bg="#283457",
        back_to_bottom_fg="#c0caf5",
        process_banner_bg="#1e3a2f",
        process_banner_fg="#9ece6a",
        completion_selected_marker="#7dcfff bold",
        completion_selected_name="#7dcfff bold",
        completion_selected_meta="#c0caf5",
        completion_name="#c0caf5",
        completion_meta="#737aa2",
        completion_more="#737aa2",
        user_bubble_fg="#c0caf5",
        user_bubble_bg="#24283b",
        user_bubble_pending_bg="#2f3549",
        user_attachment_fg="#7dcfff",
        thinking_title="bold #737aa2",
        thinking_body="italic #737aa2",
        thinking_hint="#737aa2",
        system_notice="#e0af68",
        system_body="#c0caf5",
        command_panel_title="#bb9af7",
        error_text="#f7768e",
        tree_branch="#565f89",
        muted_text="#737aa2",
        hunk_header="bold #7dcfff",
        url_text="#7aa2f7",
        header_brand="bold #7dcfff",
        status_running="#9ece6a",
        status_completed="#9ece6a",
        status_waiting="#e0af68",
        status_error="#737aa2",
        diff_add_bg="#20303b",
        diff_add_marker="#449dab",
        diff_add_stat="#9ece6a",
        diff_delete_bg="#37222c",
        diff_delete_marker="#f7768e",
        diff_delete_stat="#f7768e",
        diff_trail_bg="#16161e",
        diff_line_fg="#c0caf5",
        title_operand="bold #c0caf5",
        action_command="bold #e0af68",
        action_mutation="bold #7dcfff",
        action_delete="bold #f7768e",
        action_explore="bold #7aa2f7",
        action_web_mcp="bold #bb9af7",
        action_agent="bold #73daca",
        action_error="bold #f7768e",
        interaction_human_title="bold #7dcfff",
        interaction_human_selected="bold #7aa2f7",
        interaction_approval_title="bold #e0af68",
        interaction_approval_selected="bold #e0af68",
        interaction_secret_title="bold #e0af68",
        interaction_secret_selected="bold #e0af68",
        interaction_current_badge="bold #7dcfff",
        interaction_recommend="#7dcfff",
        interaction_impact="#e0af68",
        interaction_custom_hint="#7dcfff",
        interaction_error="#f7768e",
        mcp_connected="#9ece6a",
        mcp_error="#f7768e",
    ),
    syntax=SyntaxPalette(
        base="custom",
        fg="#c0caf5",
        bg="#1a1b26",
        highlight="#33467c",
        comment="#565f89",
        keyword="#bb9af7",
        string="#9ece6a",
        number="#ff9e64",
        regex="#b4f9f8",
        escape="#89ddff",
        invalid="#f7768e",
        function="#7aa2f7",
        type="#2ac3de",
        control="#bb9af7",
        variable="#c0caf5",
        constant="#ff9e64",
        label="#a9b1d6",
    ),
    companion=CompanionPalette(
        background="#16161e",
        border="#3b4261",
        accent="#7dcfff",
        muted="#565f89",
        text="#c0caf5",
        lain_bubble="#1f2335",
        user_bubble="#283457",
        heatmap=("#c0caf5", "#7aa2f7", "#7dcfff", "#bb9af7"),
        failed="#f7768e",
    ),
)

TERMINAL_THEME = TuiTheme(
    name="terminal",
    label="Terminal",
    description="Inherit native terminal background and ANSI 16 colors",
    appearance="ansi",
    palette=ThemePalette(
        canvas_bg="",
        surface_bg="",
        surface_elevated_bg="",
        selection_bg="ansiblue",
        text="",
        text_strong="ansiwhite",
        text_muted="ansibrightblack",
        border="ansibrightblack",
        accent="ansicyan",
        accent_secondary="ansibrightcyan",
        success="ansigreen",
        warning="ansiyellow",
        error="ansired",
        info="ansiblue",
        command="ansimagenta",
    ),
    tokens=ThemeTokens(
        title_brand="bold ansicyan",
        title_version="ansibrightblack",
        title_divider="ansibrightblack",
        transcript_rule="dim",
        editor_bg="",
        editor_fg="",
        secret_editor_bg="",
        secret_editor_fg="",
        secret_editor_border="ansiyellow",
        secret_editor_prompt="ansiyellow bold",
        pasted_bg="",
        pasted_fg="ansigreen",
        skill_bg="",
        skill_fg="ansicyan",
        selection_bg="ansiblue",
        selection_fg="ansiwhite",
        pinned_turn_bg="",
        pinned_turn_fg="",
        pinned_turn_label="ansigreen",
        footer_fg="ansibrightblack",
        footer_workspace="ansigreen",
        footer_resume_id="ansicyan",
        footer_model="ansiyellow",
        status_fg="ansicyan bold",
        status_message="ansibrightblack nobold",
        interaction_fg="",
        interaction_divider="ansibrightblack",
        attachments_fg="ansicyan",
        back_to_bottom_bg="",
        back_to_bottom_fg="ansicyan",
        process_banner_bg="",
        process_banner_fg="ansigreen",
        completion_selected_marker="ansicyan bold",
        completion_selected_name="ansicyan bold",
        completion_selected_meta="",
        completion_name="",
        completion_meta="ansibrightblack",
        completion_more="ansibrightblack",
        user_bubble_fg="",
        user_bubble_bg="",
        user_bubble_pending_bg="",
        user_attachment_fg="cyan",
        thinking_title="bold dim",
        thinking_body="italic dim",
        thinking_hint="dim",
        system_notice="yellow",
        system_body="",
        command_panel_title="magenta",
        error_text="red",
        tree_branch="dim",
        muted_text="dim",
        hunk_header="bold cyan",
        url_text="cyan",
        header_brand="bold cyan",
        status_running="green",
        status_completed="green",
        status_waiting="yellow",
        status_error="dim",
        diff_add_bg="",
        diff_add_marker="green",
        diff_add_stat="green",
        diff_delete_bg="",
        diff_delete_marker="red",
        diff_delete_stat="red",
        diff_trail_bg="",
        diff_line_fg="",
        title_operand="bold",
        action_command="bold yellow",
        action_mutation="bold cyan",
        action_delete="bold red",
        action_explore="bold blue",
        action_web_mcp="bold magenta",
        action_agent="bold green",
        action_error="bold red",
        interaction_human_title="bold cyan",
        interaction_human_selected="bold cyan",
        interaction_approval_title="bold yellow",
        interaction_approval_selected="bold yellow",
        interaction_secret_title="bold yellow",
        interaction_secret_selected="bold yellow",
        interaction_current_badge="bold cyan",
        interaction_recommend="cyan",
        interaction_impact="yellow",
        interaction_custom_hint="cyan",
        interaction_error="red",
        mcp_connected="green",
        mcp_error="red",
    ),
    syntax=SyntaxPalette(
        base="custom",
        fg="",
        bg="",
        highlight="ansiblue",
        comment="ansibrightblack",
        keyword="ansiblue",
        string="ansigreen",
        number="ansimagenta",
        regex="ansired",
        escape="ansiyellow",
        invalid="ansired",
        function="ansiyellow",
        type="ansicyan",
        control="ansimagenta",
        variable="",
        constant="ansicyan",
        label="",
    ),
    companion=CompanionPalette(
        background="",
        border="ansibrightblack",
        accent="ansicyan",
        muted="ansibrightblack",
        text="",
        lain_bubble="",
        user_bubble="",
        heatmap=("ansibrightblack", "ansiblue", "ansicyan", "ansigreen"),
        failed="ansired",
    ),
)

DEFAULT_THEME_NAME = "lain-violet"
DEFAULT_THEME = LAIN_VIOLET_THEME

BUILTIN_THEMES: dict[str, TuiTheme] = {
    theme.name: theme
    for theme in (LAIN_VIOLET_THEME, CLASSIC_THEME, TOKYO_NIGHT_THEME, TERMINAL_THEME)
}


# ---------------------------------------------------------------------------
# Template Loading, Inheritance (`extends`), Validation, Export & Persistence
# ---------------------------------------------------------------------------

def _validate_color_mapping(data: Mapping[str, Any], valid_fields: set[str], section: str) -> dict[str, str]:
    updates: dict[str, str] = {}
    for key, value in data.items():
        if key not in valid_fields:
            raise ValueError(f"{section}.{key} is not a recognized theme field")
        if not isinstance(value, str):
            raise ValueError(f"{section}.{key} must be a string")
        if section == "tokens":
            if not _is_valid_style(value):
                raise ValueError(f"{section}.{key} has invalid style value: {value!r}")
        elif section == "syntax" and key == "base":
            if not value.strip():
                raise ValueError("syntax.base must be a non-empty string")
        elif not _is_valid_color(value):
            raise ValueError(f"{section}.{key} has invalid color value: {value!r}")
        updates[key] = value
    return updates


def _parse_companion_section(base: CompanionPalette, raw: Mapping[str, Any]) -> CompanionPalette:
    valid_str = {"background", "border", "accent", "muted", "text", "lain_bubble", "user_bubble", "failed"}
    updates: dict[str, Any] = {}
    for key, value in raw.items():
        if key == "heatmap":
            if not isinstance(value, list) or len(value) != 4 or any(
                not isinstance(item, str) or not _is_valid_color(item) for item in value
            ):
                raise ValueError("companion.heatmap must be a list of 4 valid color strings")
            updates["heatmap"] = tuple(value)
        elif key in valid_str:
            if not isinstance(value, str) or not _is_valid_color(value):
                raise ValueError(f"companion.{key} has invalid color value: {value!r}")
            updates[key] = value
        else:
            raise ValueError(f"companion.{key} is not a recognized theme field")
    return replace(base, **updates)


def _merge_theme(
    raw: Mapping[str, Any],
    *,
    fallback_name: str,
    base_theme: TuiTheme,
    source: str,
    revision: int = 0,
) -> TuiTheme:
    name = str(raw.get("name") or fallback_name).strip()
    if not name or any(ch.isspace() for ch in name):
        raise ValueError(f"Invalid theme name: {name!r}")
    label = str(raw.get("label") or name).strip() or name
    description = str(raw.get("description") or f"Custom theme ({name})").strip()
    raw_appearance = raw.get("appearance", base_theme.appearance)
    if raw_appearance not in {"dark", "light", "ansi"}:
        raise ValueError(f"appearance must be dark, light, or ansi (got {raw_appearance!r})")
    appearance: AppearanceMode = raw_appearance

    palette_raw = raw.get("palette")
    if palette_raw is not None and not isinstance(palette_raw, Mapping):
        raise ValueError("palette must be a mapping")
    tokens_raw = raw.get("tokens")
    if tokens_raw is not None and not isinstance(tokens_raw, Mapping):
        raise ValueError("tokens must be a mapping")
    syntax_raw = raw.get("syntax")
    if syntax_raw is not None and not isinstance(syntax_raw, Mapping):
        raise ValueError("syntax must be a mapping")
    companion_raw = raw.get("companion")
    if companion_raw is not None and not isinstance(companion_raw, Mapping):
        raise ValueError("companion must be a mapping")

    palette_fields = {f.name for f in fields(ThemePalette)}
    token_fields = {f.name for f in fields(ThemeTokens)}
    syntax_fields = {f.name for f in fields(SyntaxPalette)}

    palette = base_theme.palette
    if palette_raw:
        palette_updates = _validate_color_mapping(palette_raw, palette_fields, "palette")
        palette = replace(palette, **palette_updates)

    # If the template updated palette without extending a built-in (or changed appearance),
    # derive defaults from palette; otherwise start from base_theme.tokens and apply palette syncs.
    if raw.get("extends"):
        tokens = base_theme.tokens
        if palette_raw:
            derived = derive_tokens_from_palette(palette, appearance=appearance)
            # Propagate explicitly overridden palette accents/surfaces onto base tokens unless tokens overrides them.
            propagated: dict[str, str] = {}
            if "accent" in palette_raw:
                for k in (
                    "title_brand", "status_fg", "completion_selected_marker",
                    "completion_selected_name", "header_brand",
                    "interaction_human_title", "interaction_human_selected",
                    "interaction_current_badge", "interaction_recommend",
                    "interaction_custom_hint", "footer_resume_id",
                ):
                    propagated[k] = getattr(derived, k)
            if "surface_bg" in palette_raw:
                for k in ("editor_bg", "user_bubble_bg", "pinned_turn_bg"):
                    propagated[k] = getattr(derived, k)
            if "surface_elevated_bg" in palette_raw:
                propagated["user_bubble_pending_bg"] = derived.user_bubble_pending_bg
            if "text" in palette_raw:
                for k in ("interaction_fg", "completion_selected_meta", "completion_name", "system_body"):
                    propagated[k] = getattr(derived, k)
            if "text_muted" in palette_raw:
                for k in ("title_version", "footer_fg", "completion_meta", "completion_more", "thinking_title", "thinking_body", "thinking_hint"):
                    propagated[k] = getattr(derived, k)
            if "border" in palette_raw:
                for k in ("title_divider", "transcript_rule", "interaction_divider"):
                    propagated[k] = getattr(derived, k)
            if propagated:
                tokens = replace(tokens, **propagated)
    else:
        tokens = derive_tokens_from_palette(palette, appearance=appearance)

    if tokens_raw:
        token_updates = _validate_color_mapping(tokens_raw, token_fields, "tokens")
        tokens = replace(tokens, **token_updates)

    syntax = base_theme.syntax
    if syntax_raw:
        syntax_updates = _validate_color_mapping(syntax_raw, syntax_fields, "syntax")
        if "base" not in syntax_updates:
            syntax_updates["base"] = "custom"
        syntax = replace(syntax, **syntax_updates)

    if companion_raw is not None:
        base_companion = base_theme.companion if raw.get("extends") else derive_companion_from_palette(palette)
        companion = _parse_companion_section(base_companion, companion_raw)
    elif raw.get("extends"):
        companion = base_theme.companion
        if palette_raw:
            derived_c = derive_companion_from_palette(palette)
            updates_c = {
                k: getattr(derived_c, k)
                for k, pk in (
                    ("background", "canvas_bg"),
                    ("border", "border"),
                    ("accent", "accent"),
                    ("muted", "text_muted"),
                    ("text", "text"),
                )
                if pk in palette_raw
            }
            if updates_c:
                companion = replace(companion, **updates_c)
    else:
        companion = derive_companion_from_palette(palette)

    return TuiTheme(
        name=name,
        label=label,
        description=description,
        appearance=appearance,
        palette=palette,
        tokens=tokens,
        syntax=syntax,
        companion=companion,
        source=source,
        revision=revision,
    )


def _read_regular_text(path: Path, *, max_bytes: int = _MAX_THEME_FILE_BYTES) -> str:
    """Read a bounded UTF-8 regular file without following symlinks."""
    if path.is_symlink():
        raise OSError(f"Refusing symlinked file: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as handle:
        st = os.fstat(handle.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"Refusing non-regular file: {path.name}")
        if st.st_size > max_bytes:
            raise ValueError(f"File exceeds {max_bytes} byte limit: {path.name}")
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"File exceeds {max_bytes} byte limit: {path.name}")
    return raw.decode("utf-8")


def _atomic_write_text(path: Path, text: str, *, mode: int = 0o600) -> None:
    """Atomically write a UTF-8 file using mkstemp + fchmod + fsync + replace; refuses symlinks."""
    if path.parent.is_symlink():
        raise OSError(f"Refusing symlinked directory: {path.parent}")
    if path.is_symlink():
        raise OSError(f"Refusing symlinked target file: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            try:
                os.fchmod(handle.fileno(), mode)
            except OSError:
                pass
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        try:
            os.chmod(path, mode)
        except OSError:
            pass
    except BaseException:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise


def _read_template_file(path: Path) -> Mapping[str, Any]:
    text = _read_regular_text(path)
    if path.suffix.lower() == ".json":
        parsed = json.loads(text)
    else:
        parsed = yaml.safe_load(text)
    if not isinstance(parsed, Mapping):
        raise ValueError("theme file must contain a YAML/JSON object")
    return parsed


class ThemeRegistry:
    """Discover built-in and user themes (``~/.deep-agent/themes/*.yaml|json``) and persist active choice."""

    def __init__(self, config_dir: Path | None = None) -> None:
        self.config_dir = config_dir.expanduser().resolve() if config_dir is not None else None
        self._revision = 0
        self._themes: dict[str, TuiTheme] = dict(BUILTIN_THEMES)
        self.warnings: list[str] = []
        self.reload()

    @property
    def themes_dir(self) -> Path | None:
        return (self.config_dir / THEMES_DIRNAME) if self.config_dir is not None else None

    @property
    def ui_state_path(self) -> Path | None:
        return (self.config_dir / UI_STATE_FILENAME) if self.config_dir is not None else None

    def list_themes(self) -> list[TuiTheme]:
        """Return built-ins in curated order followed by sorted custom user themes."""
        builtins = [self._themes[name] for name in BUILTIN_THEMES if name in self._themes]
        custom = sorted(
            (theme for name, theme in self._themes.items() if name not in BUILTIN_THEMES),
            key=lambda item: item.name.lower(),
        )
        return [*builtins, *custom]

    def names(self) -> list[str]:
        return [theme.name for theme in self.list_themes()]

    def get(self, name: str) -> TuiTheme | None:
        return self._themes.get(name.strip())

    def resolve(self, name: str | None) -> tuple[TuiTheme, str | None]:
        """Resolve a theme name or safely fall back to ``lain-violet`` with a warning."""
        if not name or not name.strip() or name.strip().lower() == "default":
            return self._themes[DEFAULT_THEME_NAME], None
        requested = name.strip()
        found = self._themes.get(requested)
        if found is not None:
            return found, None
        return self._themes[DEFAULT_THEME_NAME], f"Unknown theme {requested!r}; using {DEFAULT_THEME_NAME} theme"

    def reload(self) -> list[str]:
        """Reload built-in presets and scan user templates from ``themes_dir``."""
        self._revision += 1
        self._themes = {
            name: replace(theme, revision=self._revision)
            for name, theme in BUILTIN_THEMES.items()
        }
        self.warnings = []
        directory = self.themes_dir
        if directory is None:
            return self.warnings
        if directory.is_symlink():
            self.warnings.append(f"Skipped themes directory {directory}: refusing symlinked directory")
            return self.warnings
        if not directory.is_dir():
            return self.warnings

        raw_entries: dict[str, tuple[Path, Mapping[str, Any]]] = {}
        files = sorted(
            path for path in directory.iterdir()
            if (path.is_symlink() or path.is_file()) and path.suffix.lower() in {".yaml", ".yml", ".json"}
        )
        for path in files:
            try:
                data = _read_template_file(path)
                theme_name = str(data.get("name") or path.stem).strip()
                if not theme_name or any(ch.isspace() for ch in theme_name):
                    raise ValueError(f"invalid theme name {theme_name!r}")
                raw_entries[theme_name] = (path, data)
            except Exception as exc:  # noqa: BLE001
                self.warnings.append(f"Skipped theme {path.name}: {exc}")

        resolved_custom: dict[str, TuiTheme] = {}

        def resolve_entry(entry_name: str, stack: list[str]) -> TuiTheme:
            if entry_name in resolved_custom:
                return resolved_custom[entry_name]
            if entry_name in stack:
                cycle = " -> ".join([*stack, entry_name])
                raise ValueError(f"cyclic extends chain: {cycle}")
            path, data = raw_entries[entry_name]
            parent_name = data.get("extends")
            if parent_name is not None:
                if not isinstance(parent_name, str) or not parent_name.strip():
                    raise ValueError("extends must be a non-empty theme name")
                parent_key = parent_name.strip()
                if parent_key in raw_entries:
                    base_theme = resolve_entry(parent_key, [*stack, entry_name])
                elif parent_key in self._themes:
                    base_theme = self._themes[parent_key]
                else:
                    raise ValueError(f"unknown base theme in extends: {parent_key!r}")
            else:
                base_theme = DEFAULT_THEME
            theme = _merge_theme(
                data,
                fallback_name=path.stem,
                base_theme=base_theme,
                source=str(path),
                revision=self._revision,
            )
            resolved_custom[entry_name] = theme
            return theme

        for entry_name in list(raw_entries):
            path = raw_entries[entry_name][0]
            try:
                theme = resolve_entry(entry_name, [])
                self._themes[theme.name] = theme
            except Exception as exc:  # noqa: BLE001
                self.warnings.append(f"Skipped theme {path.name}: {exc}")

        return self.warnings

    def export_theme(self, source_theme: TuiTheme, target_name: str, *, overwrite: bool = False) -> Path:
        """Write a customizable YAML template to ``<config_dir>/themes/<target_name>.yaml``."""
        if self.themes_dir is None:
            raise ValueError("No config directory available for exporting themes")
        cleaned = target_name.strip()
        if not cleaned or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", cleaned):
            raise ValueError("Theme name must use letters, digits, '.', '_' or '-' (1-64 chars)")
        if self.themes_dir.is_symlink():
            raise OSError(f"Refusing symlinked themes directory: {self.themes_dir}")
        self.themes_dir.mkdir(parents=True, exist_ok=True)
        raw_dest = self.themes_dir / f"{cleaned}.yaml"
        if raw_dest.is_symlink():
            raise OSError(f"Refusing symlinked theme target: {raw_dest.name}")
        dest = raw_dest.resolve()
        if dest.parent != self.themes_dir.resolve():
            raise ValueError("Invalid theme target path")
        if dest.exists() and not overwrite:
            raise FileExistsError(f"Theme template already exists: {dest.name}")
        payload = source_theme.to_template_dict()
        payload["name"] = cleaned
        payload["label"] = cleaned.replace("-", " ").replace("_", " ").title()
        payload["description"] = f"Custom theme exported from {source_theme.name}"
        header = (
            f"# DeepAgentCLI theme template (exported from '{source_theme.name}')\n"
            "# Edit any palette/tokens/syntax/companion values and run `/theme reload` to apply live.\n"
            "# Tip: you can also use `extends: lain-violet` and override only a few keys.\n\n"
        )
        content = header + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        _atomic_write_text(dest, content, mode=0o600)
        self.reload()
        return dest

    def load_persisted_theme_name(self) -> str | None:
        """Read saved theme preference from ``ui_state.json`` without touching ``config.yaml``."""
        path = self.ui_state_path
        if path is None or path.is_symlink() or not path.is_file():
            return None
        try:
            data = json.loads(_read_regular_text(path))
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(data, Mapping):
            return None
        value = data.get("theme")
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    def save_persisted_theme_name(self, name: str, *, config_default: str | None = None) -> Path | None:
        """Atomically persist theme choice to ``ui_state.json`` while preserving unknown keys.

        When the chosen theme matches the effective default (``config_default`` or
        ``"default"``), the ``theme`` key is omitted so ``ui_state.json`` stays minimal.
        """
        path = self.ui_state_path
        if path is None:
            return None
        if path.is_symlink():
            raise OSError(f"Refusing symlinked UI state file: {path.name}")
        existing: dict[str, Any] = {}
        if path.is_file():
            try:
                loaded = json.loads(_read_regular_text(path))
                if isinstance(loaded, dict):
                    existing = dict(loaded)
            except Exception:  # noqa: BLE001
                existing = {}
        effective_default = (config_default or DEFAULT_THEME_NAME).strip()
        if effective_default.lower() == "default":
            effective_default = DEFAULT_THEME_NAME
        if name.strip() == effective_default:
            existing.pop("theme", None)
        else:
            existing["theme"] = name.strip()
        _atomic_write_text(path, json.dumps(existing, indent=2, ensure_ascii=False) + "\n", mode=0o600)
        return path

    def resolve_startup_theme(self, configured_theme: str | None) -> tuple[TuiTheme, list[str]]:
        """Resolve initial theme: persisted ``ui_state.json`` > ``config.yaml ui.theme`` > ``default``."""
        notices = list(self.warnings)
        persisted = self.load_persisted_theme_name()
        preferred = persisted if persisted is not None else configured_theme
        theme, warning = self.resolve(preferred)
        if warning:
            notices.append(warning)
        return theme, notices
