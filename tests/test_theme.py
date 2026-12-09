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
    assert "• ▾ Ran pytest -q" in plain_default
    assert "• ▾ Edited /workspace/a.py (+1 -1)" in plain_default
    assert "• ▾ Deleted /workspace/old.py" in plain_default
    assert "• ▾ Explored 2 items" in plain_default
    assert '• ▾ Searched Web "python"' in plain_default
    assert "• ▾ MCP · Srv · ping" in plain_default
    assert "• ▾ SubAgent · Review module" in plain_default
    assert "• ▾ Failed Editing /workspace/b.py" in plain_default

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


def test_theme_registry_refuses_symlinks_oversized_files_and_silent_export_overwrite(tmp_path: Path) -> None:
    import stat

    themes_dir = tmp_path / "themes"
    themes_dir.mkdir()
    outside = tmp_path / "outside.yaml"
    outside.write_text("name: evil\npalette:\n  accent: '#ff0000'\n", encoding="utf-8")
    (themes_dir / "link.yaml").symlink_to(outside)
    (themes_dir / "huge.yaml").write_text("name: huge\n# " + ("x" * (300 * 1024)), encoding="utf-8")

    registry = ThemeRegistry(tmp_path)
    assert "evil" not in registry.names()
    assert "huge" not in registry.names()
    assert any("symlink" in w.lower() for w in registry.warnings)
    assert any("limit" in w.lower() for w in registry.warnings)

    # Export writes with 0600 and refuses silent overwrite.
    exported = registry.export_theme(LAIN_VIOLET_THEME, "safe-copy")
    assert stat.S_IMODE(exported.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        registry.export_theme(LAIN_VIOLET_THEME, "safe-copy")

    # Symlinked ui_state.json is ignored on read and rejected on save.
    state_target = tmp_path / "real_state.json"
    state_target.write_text(json.dumps({"theme": "tokyo-night"}), encoding="utf-8")
    (tmp_path / "ui_state.json").symlink_to(state_target)
    assert registry.load_persisted_theme_name() is None
    with pytest.raises(OSError):
        registry.save_persisted_theme_name("classic")


def test_theme_preview_reverts_on_reopen_or_reset_and_select_dialog_isolates_buffer(tmp_path: Path) -> None:
    from prompt_toolkit.keys import Keys
    from agent.cli.interactions import InteractionController
    from agent.runtime.contracts import RunResult

    async def driver() -> None:
        config_dir = tmp_path / "cfg"
        config_dir.mkdir()
        runner = AgentRunner(
            model=scripted_model([
                AIMessage(content="", tool_calls=[{"id": "t1", "name": "edit", "args": {"file_path": "/a.py", "old_string": "x", "new_string": "y"}}]),
                AIMessage(content="done"),
            ]),
            backend=StateBackend(),
            settings=Settings(config_dir=config_dir),
        )
        with create_pipe_input() as pipe:
            # Even without explicit config_dir arg, CliApplication inherits Settings.config_dir.
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            assert app.theme_registry.config_dir == config_dir.resolve()

            # Existing editor draft must stay intact while a select-only dialog (/theme) is open.
            app.buffer.text = "keep my draft"
            app.theme_selection.handle_command("")
            assert app.dialogs.current is not None and app.dialogs.current.kind == "theme"

            # before_render shifts focus from editor_control to interaction_control (non-buffer).
            app.application.before_render.fire()
            assert app.application.layout.current_control is app.interaction_control

            # Live preview moves to classic.
            app.dialogs.current.move(1)
            assert app.theme.name == "classic"

            # Space, Ctrl+J, and bracketed paste during select-only dialog do NOT mutate app.buffer.
            class _Ev:
                def __init__(self, data: str = "") -> None:
                    self.data = data
                    self.current_buffer = app.buffer

            space_b = next(b for b in app.bindings.bindings if b.keys == (" ",))
            paste_b = next(b for b in app.bindings.bindings if b.keys == (Keys.BracketedPaste,))
            nl_b = next(b for b in app.bindings.bindings if b.keys == ("c-j",))
            space_b.handler(_Ev())
            nl_b.handler(_Ev())
            paste_b.handler(_Ev("stray pasted text"))
            assert app.buffer.text == "keep my draft"
            assert not app.drafts.pasted.has_blocks

            # Async waiting_human / paused result must NOT hijack open /theme dialog.
            app.run_events._handle_result(RunResult(status="waiting_human"))
            assert app.dialogs.current is not None and app.dialogs.current.kind == "theme"
            assert app.state.status == "Input still pending · F2 to decide"

            # reset_session_view reverts live preview cleanly back to lain-violet and restores editor focus.
            app.reset_session_view()
            assert app.dialogs.current is None
            assert app.theme.name == "lain-violet"
            app.application.before_render.fire()
            assert app.application.layout.current_control is app.editor_control

            # Reopen /theme, preview tokyo-night, then press F2 with a real pending approval -> preview reverts!
            waiting = runner.invoke("edit a.py")
            assert waiting.status == "waiting_confirmation"
            app.theme_selection.handle_command("")
            app.dialogs.current.move(2)
            assert app.theme.name == "tokyo-night"
            assert app.interaction_flow._reopen_pending_interaction() is True
            assert app.theme.name == "lain-violet"
            assert app.dialogs.current is not None and app.dialogs.current.kind == "approval"

            # Confirming a select-only dialog (/theme) does not wipe or pollute buffer history.
            app.interaction_flow._finish_interaction(cancelled=True)
            app.buffer.text = "keep my draft"
            history_before = list(app.buffer.history.get_strings())
            app.theme_selection.handle_command("")
            app.dialogs.current.move(1)
            app.run_dispatch._submit_buffer("steer")
            assert app.dialogs.current is None
            assert app.theme.name == "classic"
            assert app.buffer.text == "keep my draft"
            assert list(app.buffer.history.get_strings()) == history_before

            # /theme export duplicate name surfaces clean error instead of raising.
            app.theme_selection.handle_command("export dup-theme")
            app.theme_selection.handle_command("export dup-theme")
            assert app.state.blocks[-1].is_error
            assert "already exists" in app.state.blocks[-1].content

            runner.close()

    asyncio.run(driver())


def test_companion_fallback_and_direct_viewport_renderers_follow_theme() -> None:
    from agent.cli.interactions import InteractionController
    from agent.cli.rendering import (
        render_interaction_viewport,
        render_interaction_viewport_lines,
        render_queued_messages,
        render_queued_messages_unit,
    )
    from agent.companion.panel import Rows, build_panel
    from agent.companion.config import MUTED

    # Rows exception fallback uses dynamic muted palette instead of hardcoded constant.
    def boom(_w, _h):
        raise RuntimeError("broken")

    rows = Rows(boom, muted=lambda: TOKYO_NIGHT_THEME.companion.muted)
    content = rows.create_content(40, 2)
    assert content.get_line(0) == [(TOKYO_NIGHT_THEME.companion.muted, "Unavailable")]

    # Companion portrait_frame maps MUTED ("Animation unavailable") to active theme muted color.
    class _FakeCompanion:
        behavior = "idle"
        frame = [(MUTED, "Animation unavailable")]
        metrics = (None, None, None, None)
        services = ()
        logs = ()
        log_sequence = 0
        session_generation = 0
        anchor = None
        timezone = timezone.utc

        def geometry(self):
            return (44, 12)

        def chat_preview(self):
            return None

    class _FakeChart:
        def draw(self, w, h):
            return [[("", "")]]

    class _FakeGit:
        available = False
        error = False

        def label(self):
            return ""

    from prompt_toolkit.layout.controls import BufferControl
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.layout import Window

    panel = build_panel(
        _FakeCompanion(),
        lambda: _FakeGit(),
        _FakeChart(),
        Window(BufferControl(Buffer()), height=1),
        footer_rows=2,
        theme_provider=lambda: TOKYO_NIGHT_THEME.companion,
    )
    # Banner window is child index 2 inside content (index 1 of outer VSplit).
    banner_ctrl = panel.children[1].children[2].content
    banner_content = banner_ctrl.create_content(44, 12)
    assert banner_content.line_count == 12
    assert any(TOKYO_NIGHT_THEME.companion.background in style for style, _ in banner_content.get_line(0))
    all_banner_spans = [span for i in range(banner_content.line_count) for span in banner_content.get_line(i)]
    assert any(
        style == TOKYO_NIGHT_THEME.companion.accent and "NAVI // STANDBY" in text
        for style, text in all_banner_spans
    )

    # Direct PTK renderers match ANSI renderers line-for-line.
    ctrl = InteractionController.approval([
        {"toolCallId": "1", "name": "execute", "args": {"command": "echo hi\n" * 12}},
    ])
    ansi_str, off1 = render_interaction_viewport(ctrl, 60, 10, 0, theme=LAIN_VIOLET_THEME)
    ptk_lines, off2 = render_interaction_viewport_lines(ctrl, 60, 10, 0, theme=LAIN_VIOLET_THEME)
    assert off1 == off2
    assert [plain(line) for line in ansi_str.splitlines()] == [
        "".join(text for _, text in row) for row in ptk_lines
    ]

    q_ansi = render_queued_messages(["first task", "second\nmultiline"], 60, theme=TOKYO_NIGHT_THEME)
    q_unit = render_queued_messages_unit(["first task", "second\nmultiline"], 60, theme=TOKYO_NIGHT_THEME)
    assert [plain(line) for line in q_ansi.splitlines()] == [
        "".join(text for _, text in q_unit.get_line(i)) for i in range(q_unit.line_count)
    ]


def test_theme_same_name_builtin_override_and_rich_negated_styles(tmp_path: Path) -> None:
    from agent.cli.theme import to_rich_style

    themes_dir = tmp_path / "themes"
    themes_dir.mkdir()
    (themes_dir / "tokyo-night.yaml").write_text(
        "name: tokyo-night\nextends: tokyo-night\npalette:\n  accent: '#ff66aa'\n",
        encoding="utf-8",
    )
    registry = ThemeRegistry(tmp_path)
    assert not registry.warnings
    overridden = registry.get("tokyo-night")
    assert overridden is not None
    assert overridden.palette.accent == "#ff66aa"
    assert overridden.tokens.status_fg == "bold #ff66aa"

    assert to_rich_style("bold nobold #ff0000") == "#ff0000"
    assert to_rich_style("italic noitalic underline nounderline") == ""


def test_status_panel_prompt_marker_follows_theme_brand_color() -> None:
    state = CliState()
    state.add_command_panel("/status", ">_ DeepAgent CLI (v0.4.1)\n\nServer: local", styled_spans=((0, 2, "brand"), (2, 25, "bold")))

    def _marker_style(theme: TuiTheme) -> str:
        doc = TranscriptRenderer(show_header=False, theme=theme).render_document(state, 80, lazy=False)
        for row in range(doc.line_count):
            for style, text in doc.get_line(row):
                if ">_" in text:
                    return style.lower()
        raise AssertionError(">_ marker not found in rendered /status panel")

    lain_style = _marker_style(LAIN_VIOLET_THEME)
    tokyo_style = _marker_style(TOKYO_NIGHT_THEME)
    assert "bold" in lain_style and LAIN_VIOLET_THEME.palette.accent.lower() in lain_style
    assert "bold" in tokyo_style and TOKYO_NIGHT_THEME.palette.accent.lower() in tokyo_style
    assert lain_style != tokyo_style


