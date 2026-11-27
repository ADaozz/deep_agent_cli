"""Tests for unified TUI theme templates, action-verb coloring, live preview, and persistence."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path

from deepagents.backends import StateBackend
from langchain_core.messages import AIMessage
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output import DummyOutput
import pytest
import yaml

from agent.bootstrap.config import Settings
from agent.cli.app import CliApplication
from agent.cli.commands import command_table
from agent.cli.completion import SlashCompleter
from agent.cli.highlighting import CodeRenderer
from agent.cli.rendering import TranscriptRenderer, render_transcript
from agent.cli.state import CliState, MessageBlock, ToolBlock, TurnSummaryBlock
from agent.cli.theme import (
    BUILTIN_THEMES,
    CLASSIC_THEME,
    DEFAULT_THEME,
    LAIN_VIOLET_THEME,
    TERMINAL_THEME,
    TOKYO_NIGHT_THEME,
    ThemeRegistry,
)
from agent.runtime.runner import AgentRunner
from tests.cli_support import paint, plain
from tests.conftest import scripted_model


def test_builtin_themes_compile_styles_syntax_and_preserve_zero_completion_bg() -> None:
    assert list(BUILTIN_THEMES) == ["lain-violet", "classic", "tokyo-night", "terminal"]
    assert DEFAULT_THEME is LAIN_VIOLET_THEME
    assert CLASSIC_THEME.name == "classic" and CLASSIC_THEME.palette.accent == "#00d7e6"
    for name, theme in BUILTIN_THEMES.items():
        ptk = theme.ptk_style()
        for rule_name, rule_style in ptk.style_rules:
            if rule_name.startswith("completion-"):
                assert "bg:" not in rule_style, (name, rule_name, rule_style)
        # Syntax highlighter renders Python cleanly under every theme.
        renderer = CodeRenderer(theme=theme.pygments_style())
        highlighted = renderer.render_code("def greet(x: int) -> str:\n    # hi\n    return 'ok'\n", language="python")
        assert "def greet" in highlighted.plain
        assert len(highlighted.spans) > 0

    # Terminal theme keeps canvas and editor transparent (inherits host shell background).
    term_style = TERMINAL_THEME.ptk_style()
    assert term_style.get_attrs_for_style_str("class:app-canvas").bgcolor == ""
    assert term_style.get_attrs_for_style_str("class:editor").bgcolor == ""

    # Lain Violet carries coordinated pink-violet palette across main pane and Companion.
    assert LAIN_VIOLET_THEME.palette.canvas_bg == "#0d0a12"
    assert LAIN_VIOLET_THEME.palette.accent == "#f18ab6"
    assert LAIN_VIOLET_THEME.palette.accent_secondary == "#c084fc"
    assert LAIN_VIOLET_THEME.companion.accent.lower() == "#f18ab6"


def test_action_verb_coloring_across_all_categories_and_themes() -> None:
    blocks = [
        ToolBlock("ex", "execute", {"command": "pytest -q"}, output="ok", artifact={"exit_code": 0, "running": False}, status="completed"),
        ToolBlock(
            "ed", "edit",
            {"file_path": "/workspace/a.py", "old_string": "x", "new_string": "y"},
            artifact={"edit_start_lines": [1], "edit_occurrences": 1}, status="completed",
        ),
        ToolBlock("dl", "delete", {"file_path": "/workspace/old.py"}, status="completed"),
        ToolBlock("rd", "read", {"file_path": "/workspace/a.py"}, output="hello", status="completed"),
        ToolBlock("ls", "ls", {"path": "/workspace"}, output="a.py", status="completed"),
        ToolBlock("ws", "web_search", {"query": "python"}, output="res", status="completed"),
        ToolBlock("mc", "mcp__srv__ping", {}, artifact={"mcp_server_name": "Srv", "mcp_tool_name": "ping"}, output="ok", status="completed"),
        ToolBlock("sa", "start_task", {"description": "Review module"}, output="done", status="completed"),
        ToolBlock("fe", "edit", {"file_path": "/workspace/b.py"}, output="denied", status="error", is_error=True),
    ]
    state = CliState(blocks=blocks)

    plain_default = "\n".join(line.rstrip() for line in plain(render_transcript(state, 100, theme=DEFAULT_THEME)).splitlines())
    plain_violet = "\n".join(line.rstrip() for line in plain(render_transcript(state, 100, theme=LAIN_VIOLET_THEME)).splitlines())
    plain_terminal = "\n".join(line.rstrip() for line in plain(render_transcript(state, 100, theme=TERMINAL_THEME)).splitlines())
    # Visible plain text layout is 100% invariant across all themes.
    assert plain_default == plain_violet == plain_terminal
    assert "• Ran pytest -q" in plain_default
    assert "• Edited /workspace/a.py (+1 -1)" in plain_default
    assert "• Deleted /workspace/old.py" in plain_default
    assert "• Explored 2 items" in plain_default
    assert '• Searched Web "python"' in plain_default
    assert "• MCP · Srv · ping" in plain_default
    assert "• SubAgent · Review module" in plain_default
    assert "• Failed Editing /workspace/b.py" in plain_default

    # Lain Violet renders pink/purple/peach/mint/rose ANSI codes per action verb category.
    ansi_violet = render_transcript(state, 100, theme=LAIN_VIOLET_THEME)
    assert "\x1b[1;38;2;246;193;119mRan\x1b[0m" in ansi_violet          # action_command (#f6c177)
    assert "\x1b[1;38;2;241;138;182mEdited\x1b[0m" in ansi_violet       # action_mutation (#f18ab6)
    assert "\x1b[1;38;2;255;85;133mDeleted\x1b[0m" in ansi_violet       # action_delete (#ff5585)
    assert "\x1b[1;38;2;192;132;252mExplored\x1b[0m" in ansi_violet     # action_explore (#c084fc)
    assert "\x1b[1;38;2;192;132;252mRead\x1b[0m" in ansi_violet         # explore child Read verb
    assert "\x1b[1;38;2;224;170;255mSearched Web\x1b[0m" in ansi_violet # action_web_mcp (#e0aaff)
    assert "\x1b[1;38;2;224;170;255mMCP\x1b[0m" in ansi_violet          # action_web_mcp (#e0aaff)
    assert "\x1b[1;38;2;126;226;184mSubAgent\x1b[0m" in ansi_violet     # action_agent (#7ee2b8)
    assert "\x1b[1;38;2;255;85;133mFailed Editing\x1b[0m" in ansi_violet  # action_error (#ff5585)

    # Terminal theme uses standard ANSI 16 bold codes (no forced 24-bit RGB on verbs).
    ansi_term = render_transcript(state, 100, theme=TERMINAL_THEME)
    assert "\x1b[1;33mRan\x1b[0m" in ansi_term
    assert "\x1b[1;36mEdited\x1b[0m" in ansi_term
    assert "\x1b[1;31mDeleted\x1b[0m" in ansi_term
    assert "\x1b[1;34mExplored\x1b[0m" in ansi_term
    assert "\x1b[1;35mMCP\x1b[0m" in ansi_term
    assert "\x1b[1;32mSubAgent\x1b[0m" in ansi_term


def test_registry_extends_json_validation_cycles_export_and_persistence(tmp_path: Path) -> None:
    themes_dir = tmp_path / "themes"
    themes_dir.mkdir()

    # Valid YAML extending lain-violet with partial palette & token override.
    (themes_dir / "sakura-pop.yaml").write_text(
        yaml.safe_dump({
            "name": "sakura-pop",
            "label": "Sakura Pop",
            "extends": "lain-violet",
            "palette": {"accent": "#ff79c6"},
            "tokens": {"action_command": "bold #ffd166"},
        }),
        encoding="utf-8",
    )
    # Valid JSON template.
    (themes_dir / "cyber-json.json").write_text(
        json.dumps({
            "name": "cyber-json",
            "extends": "tokyo-night",
            "palette": {"accent": "#00ffaa"},
        }),
        encoding="utf-8",
    )
    # Cyclic extends pair -> safely skipped with warnings.
    (themes_dir / "cyc-a.yaml").write_text("name: cyc-a\nextends: cyc-b\n", encoding="utf-8")
    (themes_dir / "cyc-b.yaml").write_text("name: cyc-b\nextends: cyc-a\n", encoding="utf-8")
    # Corrupted YAML & invalid color -> safely skipped with warnings.
    (themes_dir / "broken.yaml").write_text("name: broken\npalette:\n  accent: not-a-color\n", encoding="utf-8")

    registry = ThemeRegistry(tmp_path)
    assert "sakura-pop" in registry.names()
    assert "cyber-json" in registry.names()
    assert "cyc-a" not in registry.names()
    assert "broken" not in registry.names()
    assert len(registry.warnings) == 3

    sakura = registry.get("sakura-pop")
    assert sakura is not None
    assert sakura.palette.accent == "#ff79c6"
    assert sakura.palette.canvas_bg == LAIN_VIOLET_THEME.palette.canvas_bg
    assert sakura.tokens.completion_selected_marker == "#ff79c6 bold"
    assert sakura.tokens.action_command == "bold #ffd166"

    # Unknown name resolves safely to default (lain-violet) with warning; "default" alias resolves silently.
    fallback, warn = registry.resolve("nonexistent-theme")
    assert fallback.name == "lain-violet"
    assert warn is not None and "nonexistent-theme" in warn
    aliased, alias_warn = registry.resolve("default")
    assert aliased.name == "lain-violet" and alias_warn is None

    # Export writes loadable YAML template.
    exported_path = registry.export_theme(LAIN_VIOLET_THEME, "my-violet")
    assert exported_path == themes_dir / "my-violet.yaml"
    assert registry.get("my-violet") is not None

    # Atomic ui_state.json persistence preserves unknown keys and omits default.
    ui_state = tmp_path / "ui_state.json"
    ui_state.write_text(json.dumps({"other_flag": True}), encoding="utf-8")
    registry.save_persisted_theme_name("sakura-pop")
    data = json.loads(ui_state.read_text(encoding="utf-8"))
    assert data == {"other_flag": True, "theme": "sakura-pop"}
    resolved, notices = registry.resolve_startup_theme("tokyo-night")
    assert resolved.name == "sakura-pop"

    # Saving back to effective default clears the "theme" key cleanly.
    registry.save_persisted_theme_name("tokyo-night", config_default="tokyo-night")
    data2 = json.loads(ui_state.read_text(encoding="utf-8"))
    assert data2 == {"other_flag": True}
    resolved2, _ = registry.resolve_startup_theme("tokyo-night")
    assert resolved2.name == "tokyo-night"


def test_theme_selection_live_preview_revert_reload_export_and_companion_lock(tmp_path: Path) -> None:
    async def driver() -> None:
        config_dir = tmp_path / "cfg"
        config_dir.mkdir()
        config_yaml = config_dir / "config.yaml"
        original_yaml = "# user comment preserved\nui:\n  theme: lain-violet\n"
        config_yaml.write_text(original_yaml, encoding="utf-8")

        settings = Settings.from_mapping({
            "ui": {"theme": "lain-violet"},
            "companion": {"follow_theme": False},
        })
        runner = AgentRunner(model=scripted_model([AIMessage(content="unused")]), backend=StateBackend(), settings=settings)
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput(), config_dir=config_dir)
            assert app.theme.name == "lain-violet"
            # Open /theme picker and move Down -> Live Preview switches to classic.
            app.theme_selection.handle_command("")
            assert app.dialogs.current is not None
            assert app.dialogs.current.kind == "theme"
            app.dialogs.current.move(1)
            assert app.theme.name == "classic"
            assert not (config_dir / "ui_state.json").exists()

            # Esc cancels and reverts cleanly to lain-violet.
            app.interaction_flow._finish_interaction(cancelled=True)
            assert app.dialogs.current is None
            assert app.theme.name == "lain-violet"

            # Reopen, pick tokyo-night, confirm -> persists to ui_state.json without touching config.yaml.
            app.theme_selection.handle_command("")
            assert app.dialogs.current is not None
            app.dialogs.current.move(2)
            assert app.theme.name == "tokyo-night"
            assert app.dialogs.current.accept() is True
            app.interaction_flow._finish_interaction(cancelled=False)
            assert app.theme.name == "tokyo-night"
            assert json.loads((config_dir / "ui_state.json").read_text())["theme"] == "tokyo-night"
            assert config_yaml.read_text(encoding="utf-8") == original_yaml
            # companion.follow_theme=False locks Companion to classic Lain pink-violet.
            assert app._companion_palette() == DEFAULT_THEME.companion

            # /theme export + modify + /theme reload updates active theme live.
            app.theme_selection.handle_command("export custom-night")
            exported = config_dir / "themes" / "custom-night.yaml"
            assert exported.is_file()
            app.theme_selection.handle_command("custom-night")
            assert app.theme.name == "custom-night"
            content = exported.read_text(encoding="utf-8").replace("#7dcfff", "#ff00aa")
            exported.write_text(content, encoding="utf-8")
            app.theme_selection.handle_command("reload")
            assert app.theme.palette.accent == "#ff00aa"

            # SlashCompleter exposes all themes + reload + export via explicit Tab only.
            typing_ev = CompleteEvent(text_inserted=True, completion_requested=False)
            explicit_ev = CompleteEvent(text_inserted=False, completion_requested=True)
            assert list(app.slash_completer.get_completions(Document("/theme "), typing_ev)) == []
            explicit_names = [c.text for c in app.slash_completer.get_completions(Document("/theme "), explicit_ev)]
            for required in ("lain-violet", "classic", "tokyo-night", "terminal", "custom-night", "reload", "export"):
                assert required in explicit_names

            runner.close()

    asyncio.run(driver())


def test_live_theme_switch_on_long_session_stays_o_viewport() -> None:
    """Switching themes in a 150-turn session lazily rasterizes only visible viewport units."""
    state = CliState()
    now = datetime.now(timezone.utc)
    for i in range(150):
        state.blocks.append(MessageBlock(kind="user", content=f"Turn {i}: update module_{i}.py"))
        state.blocks.append(ToolBlock(
            f"cmd-{i}", "execute", {"command": f"pytest tests/test_{i}.py"},
            output="passed", artifact={"exit_code": 0, "running": False}, status="completed",
        ))
        state.blocks.append(TurnSummaryBlock(elapsed_seconds=1.0, finished_at=now))

    renderer = TranscriptRenderer(show_header=False, theme=CLASSIC_THEME)
    doc1 = renderer.render_document(state, 100, lazy=True)
    doc1.ensure_viewport(None, 30, overscan=10)
    assert doc1._virtual is not None
    assert len(renderer._virtual._rendered) < 80

    renderer.set_theme(LAIN_VIOLET_THEME)
    doc2 = renderer.render_document(state, 100, lazy=True)
    doc2.ensure_viewport(None, 30, overscan=10)
    assert doc2._virtual is not None
    # Still O(viewport): only a tiny window around the bottom is rasterized, not all 450 units!
    assert len(renderer._virtual._rendered) < 80
    # Visible Ran card already uses Lain Violet's peach-gold action_command color (#f6c177).
    bottom_styles = [
        style
        for row in range(max(0, doc2.line_count - 30), doc2.line_count)
        for style, _ in doc2.get_line(row)
    ]
    assert any("#f6c177" in style.lower() for style in bottom_styles)
