"""Independent CodeRenderer: one lexer + theme for fences, tool output, and diffs."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import PurePosixPath
import re
from typing import Any, ClassVar, Literal

from pygments.lexer import Lexer
from pygments.lexers import TextLexer, get_lexer_by_name, get_lexer_for_filename, guess_lexer
from pygments.style import Style as PygmentsStyle
from pygments.util import ClassNotFound
from rich.color import Color
from rich.console import Console, ConsoleOptions, RenderResult
from rich.markdown import CodeBlock, Markdown
from rich.padding import Padding
from rich.style import Style
from rich.syntax import PygmentsSyntaxTheme, Syntax
from rich.text import Text

from agent.cli.theme import VSCodeDarkPlusStyle

DEFAULT_CODE_THEME: type[PygmentsStyle] = VSCodeDarkPlusStyle
_GUESS_MIN_CHARS = 120
_GUESS_MIN_LINES = 3
_DIFF_PATH = re.compile(r"^(?:\+\+\+|---) [ab]/(.+)$")
_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_SHEBANG = re.compile(r"^#!\s*(?:/usr/bin/env\s+)?(\S+)")
_NUMBERED_CHANGE = re.compile(r"^(?P<indent> *)(?P<number>\d+)(?P<mark>[-+])(?: (?P<body>.*))?$")
_SHEBANG_ALIASES = {
    "python": "python", "python2": "python", "python3": "python",
    "bash": "bash", "sh": "bash", "zsh": "bash", "dash": "bash",
    "node": "javascript", "nodejs": "javascript", "ruby": "ruby",
    "perl": "perl", "lua": "lua", "php": "php", "r": "r", "ts-node": "typescript",
}
_PYGMENTS_ANSI_INDEX: dict[str, int] = {
    "ansiblack": 0, "ansired": 1, "ansigreen": 2, "ansiyellow": 3,
    "ansiblue": 4, "ansimagenta": 5, "ansicyan": 6, "ansigray": 7, "ansilightgray": 7,
    "ansibrightblack": 8, "ansidarkgray": 8, "ansibrightred": 9, "ansibrightgreen": 10,
    "ansibrightyellow": 11, "ansibrightblue": 12, "ansibrightmagenta": 13,
    "ansibrightcyan": 14, "ansiwhite": 15, "ansibrightwhite": 15,
}
_TEXT_LEXER = TextLexer(stripnl=False)
_RENDER_CODE_CACHE_MAX_CHARS = 32_768

DiffSide = Literal["old", "new"]
DiffKind = Literal["add", "delete", "context"]


def _path_from_diff_header(code: str) -> str | None:
    for line in code.splitlines()[:8]:
        if (m := _DIFF_PATH.match(line)) is not None:
            path = m.group(1).strip()
            if path and path != "/dev/null":
                return path
    return None


def _shebang_language(code: str) -> str | None:
    first = code.lstrip("\ufeff").splitlines()[:1]
    if not first or (m := _SHEBANG.match(first[0])) is None:
        return None
    return _SHEBANG_ALIASES.get(PurePosixPath(m.group(1)).name.lower())


def iter_diff_lines(full_diff: str) -> Iterator[tuple[DiffKind, int, int, str]]:
    """Yield ``(kind, old_line, new_line, body)`` for hunk rows, honoring hunk line counts (fixes --/++ content)."""
    old_num = new_num = old_rem = new_rem = 0
    in_hunk = False
    for line in full_diff.splitlines():
        if line.startswith("@@"):
            if (m := _HUNK_HEADER.match(line)) is not None:
                old_num = int(m.group(1))
                old_rem = int(m.group(2)) if m.group(2) is not None else 1
                new_num = int(m.group(3))
                new_rem = int(m.group(4)) if m.group(4) is not None else 1
                in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith("\\"):
            continue
        if old_rem <= 0 and new_rem <= 0:
            in_hunk = False
            continue
        if line.startswith("-") and old_rem > 0:
            yield "delete", old_num, new_num, line[1:]
            old_num += 1
            old_rem -= 1
        elif line.startswith("+") and new_rem > 0:
            yield "add", old_num, new_num, line[1:]
            new_num += 1
            new_rem -= 1
        elif line.startswith(" "):
            yield "context", old_num, new_num, line[1:]
            old_num += 1
            new_num += 1
            old_rem = max(0, old_rem - 1)
            new_rem = max(0, new_rem - 1)


def rebuild_diff_sides(full_diff: str) -> tuple[dict[int, str], dict[int, str], str | None]:
    """Rebuild old/new line maps and a path hint from a unified diff."""
    old: dict[int, str] = {}
    new: dict[int, str] = {}
    for kind, old_num, new_num, body in iter_diff_lines(full_diff):
        if kind == "delete":
            old[old_num or 1] = body
        elif kind == "add":
            new[new_num] = body
        else:
            old[old_num or 1] = body
            new[new_num] = body
    return old, new, _path_from_diff_header(full_diff)


def parse_numbered_change(content: str) -> tuple[str, int, DiffKind, str] | None:
    if (m := _NUMBERED_CHANGE.match(content)) is None:
        return None
    kind: DiffKind = "delete" if m.group("mark") == "-" else "add"
    return m.group("indent"), int(m.group("number")), kind, m.group("body") or ""


def lexer_alias(lexer: Lexer) -> str | None:
    if isinstance(lexer, TextLexer):
        return None
    aliases = getattr(lexer, "aliases", None) or ()
    return aliases[0] if aliases else lexer.name


@lru_cache(maxsize=16)
def _cached_syntax_theme(theme: type[PygmentsStyle] | str) -> Any:
    return PygmentsSyntaxTheme(theme) if (isinstance(theme, type) and issubclass(theme, PygmentsStyle)) else Syntax.get_theme(theme)


@lru_cache(maxsize=1024)
def _cached_fg_style(theme: type[PygmentsStyle] | str, token_type: Any) -> Style:
    if isinstance(theme, type) and issubclass(theme, PygmentsStyle):
        spec: dict[str, Any] | None = None
        cur = token_type
        while cur is not None:
            try:
                spec = theme.style_for_token(cur)
                break
            except KeyError:
                cur = cur.parent
        if spec is None:
            return Style.null()
        ansi_name, hex_color = spec.get("ansicolor"), spec.get("color")
        color = (
            Color.from_ansi(_PYGMENTS_ANSI_INDEX[ansi_name]) if (ansi_name and ansi_name in _PYGMENTS_ANSI_INDEX)
            else (Color.parse("#" + hex_color) if hex_color else None)
        )
        bold, italic, underline = bool(spec.get("bold")) or None, bool(spec.get("italic")) or None, bool(spec.get("underline")) or None
        if color is None and bold is None and italic is None and underline is None:
            return Style.null()
        return Style(color=color, bold=bold, italic=italic, underline=underline)
    raw = _cached_syntax_theme(theme).get_style_for_token(token_type)
    return Style(color=raw.color, bold=raw.bold, italic=raw.italic, underline=raw.underline, strike=raw.strike, blink=raw.blink, dim=raw.dim)


@lru_cache(maxsize=128)
def _cached_lexer_by_name(language: str) -> Lexer | None:
    try:
        return get_lexer_by_name(language, stripnl=False)
    except ClassNotFound:
        return None


@lru_cache(maxsize=512)
def _cached_lexer_for_filename_only(name: str) -> Lexer | None:
    try:
        return get_lexer_for_filename(name, "", stripnl=False)
    except ClassNotFound:
        return None


@lru_cache(maxsize=512)
def _cached_render_code(
    theme: type[PygmentsStyle] | str, code: str, filename: str | None, language: str | None,
) -> Text:
    return CodeRenderer(theme=theme)._render_code_uncached(code, filename=filename, language=language)


@dataclass(frozen=True)
class CodeRenderer:
    """Single entry for code fences, tool output, and diff body highlighting."""

    theme: type[PygmentsStyle] | str = DEFAULT_CODE_THEME

    def _theme(self) -> Any:
        return _cached_syntax_theme(self.theme)

    def _fg_style(self, token_type: Any) -> Style:
        return _cached_fg_style(self.theme, token_type)

    def detect_lexer(self, code: str = "", *, filename: str | None = None, language: str | None = None) -> Lexer:
        if language and language not in {"", "text", "plain"}:
            if (lex := _cached_lexer_by_name(language)) is not None:
                return lex
        if filename:
            bare = filename.split(":", 1)[0]
            if not code:
                if (lex := _cached_lexer_for_filename_only(PurePosixPath(bare).name or bare)) is not None:
                    return lex
            else:
                try:
                    return get_lexer_for_filename(bare, code, stripnl=False)
                except ClassNotFound:
                    pass
        if code:
            if diff_path := _path_from_diff_header(code):
                try:
                    return get_lexer_for_filename(diff_path, code, stripnl=False)
                except ClassNotFound:
                    pass
            if (shebang := _shebang_language(code)) and (lex := _cached_lexer_by_name(shebang)) is not None:
                return lex
            if len(code) >= _GUESS_MIN_CHARS and code.count("\n") + 1 >= _GUESS_MIN_LINES:
                try:
                    return guess_lexer(code)
                except ClassNotFound:
                    pass
        return _TEXT_LEXER

    def syntax_for_path(self, path: str | None) -> str | None:
        return lexer_alias(self.detect_lexer(filename=path)) if path else None

    def _render_code_uncached(self, code: str, *, filename: str | None = None, language: str | None = None) -> Text:
        lexer = self.detect_lexer(code, filename=filename, language=language)
        text = Text()
        if isinstance(lexer, TextLexer):
            text.append(code)
            return text
        for token_type, value in lexer.get_tokens(code):
            text.append(value, _cached_fg_style(self.theme, token_type))
        return text[:-1] if (text.plain.endswith("\n") and not code.endswith("\n")) else text

    def render_code(self, code: str, *, filename: str | None = None, language: str | None = None) -> Text:
        if len(code) <= _RENDER_CODE_CACHE_MAX_CHARS:
            return _cached_render_code(self.theme, code, filename, language).copy()
        return self._render_code_uncached(code, filename=filename, language=language)

    def _line_map_from_blob(
        self, blob: str, line_numbers: list[int], *, filename: str | None = None, language: str | None = None,
    ) -> dict[int, Text]:
        if not line_numbers:
            return {}
        styled = self.render_code(blob, filename=filename, language=language) if blob else Text()
        return dict(zip(line_numbers, styled.split("\n")))

    def diff_from_unified(self, full_diff: str, *, path: str | None = None, language: str | None = None) -> DiffHighlighter:
        return DiffHighlighter.from_unified(full_diff, path=path, language=language, renderer=self)

    def diff_for_path(self, path: str | None, *, language: str | None = None) -> DiffHighlighter:
        return DiffHighlighter.for_path(path, language=language, renderer=self)

    def markdown(self, markup: str, **kwargs: Any) -> Markdown:
        kwargs.setdefault("code_theme", getattr(self.theme, "name", None) or "vscode-dark-plus")
        return HighlightMarkdown(markup, renderer=self, **kwargs)


code_renderer = CodeRenderer()


@dataclass
class DiffHighlighter:
    """Per-side syntax styles for unified-diff rendering."""

    path: str | None = None
    language: str | None = None
    renderer: CodeRenderer = field(default_factory=lambda: code_renderer)
    _old_styles: dict[int, Text] = field(default_factory=dict)
    _new_styles: dict[int, Text] = field(default_factory=dict)
    _lexer_alias: str | None = None

    @classmethod
    def from_unified(
        cls, full_diff: str, *, path: str | None = None, language: str | None = None, renderer: CodeRenderer | None = None,
    ) -> DiffHighlighter:
        active = renderer or code_renderer
        old_lines, new_lines, header_path = rebuild_diff_sides(full_diff)
        resolved = path or header_path
        highlighter = cls(path=resolved, language=language, renderer=active)
        lexer = active.detect_lexer("\n".join([*old_lines.values(), *new_lines.values()]), filename=resolved, language=language)
        highlighter._lexer_alias = lexer_alias(lexer)
        if isinstance(lexer, TextLexer):
            return highlighter
        lang = language or highlighter._lexer_alias
        for side_lines, attr in ((old_lines, "_old_styles"), (new_lines, "_new_styles")):
            if side_lines:
                nums = sorted(side_lines)
                setattr(highlighter, attr, active._line_map_from_blob("\n".join(side_lines[n] for n in nums), nums, filename=resolved, language=lang))
        return highlighter

    @classmethod
    def for_path(cls, path: str | None, *, language: str | None = None, renderer: CodeRenderer | None = None) -> DiffHighlighter:
        active = renderer or code_renderer
        alias = language or active.syntax_for_path(path)
        return cls(path=path, language=alias, renderer=active, _lexer_alias=alias)

    def style_body(self, kind: DiffKind, number: int, body: str) -> Text:
        cached = (self._old_styles if kind == "delete" else self._new_styles).get(number)
        if cached is not None and cached.plain == body:
            return cached.copy()
        if cached is not None and not body:
            return Text()
        return self.renderer.render_code(body, filename=self.path, language=self._lexer_alias or self.language)


class _RendererCodeBlock(CodeBlock):
    renderer: ClassVar[CodeRenderer] = code_renderer

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        lang = None if self.lexer_name in {"", "text", "plain"} else self.lexer_name
        yield Padding(self.renderer.render_code(str(self.text).rstrip(), language=lang), 1)


class HighlightMarkdown(Markdown):
    def __init__(self, markup: str, *, renderer: CodeRenderer | None = None, **kwargs: Any) -> None:
        active = renderer or code_renderer
        kwargs.setdefault("code_theme", getattr(active.theme, "name", None) or "vscode-dark-plus")
        super().__init__(markup, **kwargs)
        block = type("_BoundCodeBlock", (_RendererCodeBlock,), {"renderer": active})
        self.elements = {**self.elements, "fence": block, "code_block": block}
