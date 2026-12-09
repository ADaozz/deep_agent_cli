"""验证命令补全的连续子串匹配，以及退格后的候选刷新。"""
import asyncio

from deepagents.backends import StateBackend
from langchain_core.messages import AIMessage
from prompt_toolkit.completion import CompleteEvent, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.utils import get_cwidth

from agent.cli.app import CliApplication
from agent.cli.completion import SlashCompleter, format_completion_menu
from agent.cli.commands import command_table
from agent.models.profile import ModelProfile
from agent.runtime.runner import AgentRunner
from tests.conftest import scripted_model


def candidates(completer, value):
    return [item.text for item in completer.get_completions(Document(value), None)]


def test_commands_require_contiguous_substrings_and_ignore_case():
    completer = SlashCompleter(command_table())
    assert candidates(completer, "/elp") == ["/help"]
    assert candidates(completer, "/ELP") == ["/help"]
    assert "/resume" in candidates(completer, "/sum")
    assert candidates(completer, "/hlp") == []
    assert candidates(completer, "/rsm") == []
    assert candidates(completer, "/model extra text") == []
    assert candidates(completer, "普通文本") == []
    assert candidates(completer, "/hel\n") == []
    assert len(candidates(completer, "/")) == len(command_table())
    assert candidates(completer, "/exit")[0] == "/exit"
    assert SlashCompleter._rank("clear", "cl") < SlashCompleter._rank("nuclear", "cl")


def test_arguments_use_the_same_substring_matching():
    completer = SlashCompleter(
        command_table(),
        model_profiles=lambda: [ModelProfile("source/qwen-max", "qwen-max")],
        permission_modes=lambda: ["ask", "allow"],
    )
    assert candidates(completer, "/permission low") == ["allow"]
    assert candidates(completer, "/permission lw") == []
    assert candidates(completer, "/model wen") == ["source/qwen-max"]
    assert candidates(completer, "/model qwn") == []


def test_permission_completion_includes_auto_without_keyerror():
    """App 在 Auto 可用时会提供 auto；补全描述必须覆盖三值模式。"""
    completer = SlashCompleter(
        command_table(),
        permission_modes=lambda: ["ask", "auto", "allow"],
    )
    items = list(completer.get_completions(Document("/permission "), None))
    assert [item.text for item in items] == ["ask", "auto", "allow"]
    by_name = {item.text: item.display_meta for item in items}
    assert "risk-based" in str(by_name["auto"]).lower()
    assert "high risk" in str(by_name["allow"]).lower()


def test_backspace_recovers_candidates_and_clears_accepted_suppression():
    """实际按键验证无匹配、确认补全、连续退格和重新输入的完整流程。"""
    async def wait_until(predicate):
        for _ in range(200):
            if predicate():
                return
            await asyncio.sleep(0.01)
        raise TimeoutError("命令补全未刷新")

    async def scenario():
        runner = AgentRunner(model=scripted_model([AIMessage(content="unused")]), backend=StateBackend())
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            task = asyncio.create_task(app.run_async())

            def menu_has(value):
                state = app.buffer.complete_state
                return bool(state and any(item.text == value for item in state.completions))

            try:
                await asyncio.sleep(0.03)
                pipe.send_text("/helzzz")
                await wait_until(lambda: app.buffer.text == "/helzzz")
                assert not menu_has("/help")
                pipe.send_text("\x7f" * 3)
                await wait_until(lambda: app.buffer.text == "/hel" and menu_has("/help"))
                pipe.send_text("\r")
                await wait_until(lambda: app.buffer.text == "/help" and app.buffer.complete_state is None)
                assert app.slash_completer.accepted_text == "/help"
                pipe.send_text("\x7f")
                await wait_until(lambda: app.buffer.text == "/hel" and menu_has("/help"))
                assert app.slash_completer.accepted_text is None
                pipe.send_text("p")
                await wait_until(lambda: app.buffer.text == "/help")
                assert candidates(app.slash_completer, "/help") == ["/help"]
                pipe.send_text("\x7f" * 4)
                await wait_until(lambda: app.buffer.text == "/" and menu_has("/help"))
                pipe.send_text("\x7f")
                await wait_until(lambda: app.buffer.text == "" and app.buffer.complete_state is None)
            finally:
                app.exit()
                await asyncio.wait_for(task, timeout=3)

    asyncio.run(scenario())


def test_format_completion_menu_alignment_overflow_and_no_background_fill():
    items = [
        Completion("/help", start_position=-1, display_meta="Show commands and shortcuts"),
        Completion("/attachments", start_position=-1, display_meta="Manage image attachments"),
        Completion("/mcp", start_position=-1, display_meta="Inspect and configure MCP servers"),
        Completion("/permission", start_position=-1, display_meta="Switch permission mode"),
        Completion("/clear", start_position=-1, display_meta="Clear transcript display"),
        Completion("/exit", start_position=-1, display_meta="Exit CLI"),
    ]
    lines, top = format_completion_menu(items, selected_index=0, scroll_top=0, max_visible=3, width=80)
    assert top == 0
    assert len(lines) == 4  # 3 visible items + 1 overflow notice
    assert lines[0][0] == ("class:completion-selected-marker", "> ")
    assert lines[0][1] == ("class:completion-selected-name", "/help")
    assert lines[1][0] == ("", "  ")
    assert lines[1][1] == ("class:completion-name", "/attachments")
    for row in lines:
        for style, _ in row:
            assert "bg:" not in style
    plain_top = ["".join(text for _, text in row) for row in lines]
    assert plain_top[3] == "  ↓ 3 more"
    desc_cols_top = [
        plain_top[0].index("Show commands"),
        plain_top[1].index("Manage image"),
        plain_top[2].index("Inspect and configure"),
    ]
    assert len(set(desc_cols_top)) == 1

    # Scrolling to bottom preserves exact description alignment and switches indicator to ↑ A more.
    bottom_lines, bottom_top = format_completion_menu(items, selected_index=5, scroll_top=0, max_visible=3, width=80)
    assert bottom_top == 3
    assert len(bottom_lines) == 4
    plain_bottom = ["".join(text for _, text in row) for row in bottom_lines]
    assert plain_bottom[2].startswith("> /exit")
    assert plain_bottom[3] == "  ↑ 3 more"
    desc_cols_bottom = [
        plain_bottom[0].index("Switch permission"),
        plain_bottom[1].index("Clear transcript"),
        plain_bottom[2].index("Exit CLI"),
    ]
    assert desc_cols_bottom == desc_cols_top

    # Exact fit omits overflow indicator row.
    exact_lines, _ = format_completion_menu(items[:3], selected_index=1, scroll_top=0, max_visible=3, width=80)
    assert len(exact_lines) == 3
    assert not any("more" in "".join(text for _, text in row) for row in exact_lines)

    # Narrow terminal clamps width cleanly without wrapping or overflowing.
    narrow_lines, _ = format_completion_menu(items, selected_index=0, scroll_top=0, max_visible=3, width=26)
    for row in narrow_lines:
        rendered = "".join(text for _, text in row)
        assert get_cwidth(rendered) <= 26
    assert "".join(text for _, text in narrow_lines[0]).endswith("…")


def test_two_stage_completer_suppresses_auto_subcommands_and_covers_all_subcommands():
    completer = SlashCompleter(
        command_table(),
        model_profiles=lambda: [ModelProfile("source/qwen-max", "qwen-max")],
        permission_modes=lambda: ["ask", "auto", "allow"],
        sandbox_modes=lambda: ["restricted", "full-access", "mounts"],
        active_executions=lambda: [{"execution_id": "exec-1", "stdin_mode": "pty", "command": "python"}],
    )
    typing_event = CompleteEvent(text_inserted=True, completion_requested=False)
    explicit_event = CompleteEvent(text_inserted=False, completion_requested=True)

    # Stage 1 still opens automatically while typing '/'.
    assert [c.text for c in completer.get_completions(Document("/mc"), typing_event)] == ["/mcp"]

    # Stage 2 is suppressed while typing space/args unless explicitly requested via Tab.
    for draft in ("/mcp ", "/mcp en", "/sandbox ", "/lain ", "/lain hello", "/status "):
        assert list(completer.get_completions(Document(draft), typing_event)) == []

    # Explicit Tab request opens all subcommands across every subcommand-bearing command.
    expected = {
        "/mcp ": ["add", "test", "tools", "enable", "remove", "disable"],
        "/secrets ": ["set", "list", "update", "delete"],
        "/sandbox ": ["mounts", "restricted", "full-access"],
        "/permission ": ["ask", "auto", "allow"],
        "/status ": ["details"],
        "/lain ": ["stats"],
        "/watch ": ["off", "list"],
        "/image ": ["clear", "clipboard"],
        "/attachments ": ["cleanup"],
        "/stdin ": ["off", "exec-1"],
        "/model ": ["source", "source/qwen-max"],
    }
    for draft, names in expected.items():
        got = [c.text for c in completer.get_completions(Document(draft), explicit_event)]
        assert got == names, draft

    # Once Stage 2 is explicitly active for a command, typing filters it in real time.
    completer.subcommand_command = "mcp"
    assert [c.text for c in completer.get_completions(Document("/mcp en"), typing_event)] == ["enable"]
    # Typing on a different command does not leak Stage 2 state.
    assert list(completer.get_completions(Document("/sandbox "), typing_event)) == []


def test_live_two_stage_slash_completion_arrows_clamp_and_second_tab():
    """Verify '/', Up/Down clamping without mutating buffer, real-time filter, and two-stage Tab."""
    async def wait_until(predicate):
        for _ in range(200):
            if predicate():
                return
            await asyncio.sleep(0.01)
        raise TimeoutError("completion state did not settle")

    async def scenario():
        runner = AgentRunner(model=scripted_model([AIMessage(content="unused")]), backend=StateBackend())
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            task = asyncio.create_task(app.run_async())
            try:
                await asyncio.sleep(0.03)
                # 1. Typing '/' opens Stage 1 immediately with all root commands.
                pipe.send_text("/")
                await wait_until(lambda: app.buffer.text == "/" and app.buffer.complete_state is not None)
                total = len(app.buffer.complete_state.completions)
                assert total == len(command_table())

                # 2. Up at top clamps at index 0 without wrap-around or mutating buffer text.
                pipe.send_text("\x1b[A")
                await wait_until(lambda: app.buffer.complete_state.complete_index == 0)
                assert app.buffer.text == "/"

                # 3. Down moves highlight without mutating buffer text, then typing filters live.
                pipe.send_text("\x1b[B\x1b[B")
                await wait_until(lambda: app.buffer.complete_state.complete_index == 2)
                assert app.buffer.text == "/"

                pipe.send_text("mc")
                await wait_until(
                    lambda: app.buffer.text == "/mc"
                    and app.buffer.complete_state is not None
                    and [c.text for c in app.buffer.complete_state.completions] == ["/mcp"]
                )

                # 4. First Tab accepts Stage 1 and closes menu (no trailing space, no auto-Stage 2).
                pipe.send_text("\t")
                await wait_until(lambda: app.buffer.text == "/mcp" and app.buffer.complete_state is None)
                assert app.slash_completer.subcommand_command is None

                # 5. Second Tab appends space and explicitly opens Stage 2 subcommands.
                pipe.send_text("\t")
                await wait_until(
                    lambda: app.buffer.text == "/mcp "
                    and app.buffer.complete_state is not None
                    and [c.text for c in app.buffer.complete_state.completions]
                    == ["add", "test", "tools", "enable", "remove", "disable"]
                )
                assert app.slash_completer.subcommand_command == "mcp"

                # 6. Down clamps at last Stage 2 item (no wrap-around) without mutating buffer.
                pipe.send_text("\x1b[B" * 10)
                await wait_until(lambda: app.buffer.complete_state.complete_index == 5)
                assert app.buffer.text == "/mcp "

                # 7. Typing filters Stage 2 in real time; Tab accepts subcommand and closes Stage 2.
                pipe.send_text("en")
                await wait_until(
                    lambda: app.buffer.text == "/mcp en"
                    and app.buffer.complete_state is not None
                    and [c.text for c in app.buffer.complete_state.completions] == ["enable"]
                )
                pipe.send_text("\t")
                await wait_until(lambda: app.buffer.text == "/mcp enable" and app.buffer.complete_state is None)
                assert app.slash_completer.subcommand_command is None

                # 8. Manually typing '/mcp ' or '/lain hello' must NOT auto-open Stage 2.
                pipe.send_text("\x15/mcp ")
                await wait_until(lambda: app.buffer.text == "/mcp ")
                await asyncio.sleep(0.05)
                assert app.buffer.complete_state is None

                pipe.send_text("\x15/lain hello")
                await wait_until(lambda: app.buffer.text == "/lain hello")
                await asyncio.sleep(0.05)
                assert app.buffer.complete_state is None

                # 9. Second Tab on a command with no subcommands (/help) is a no-op.
                pipe.send_text("\x15/hel")
                await wait_until(
                    lambda: app.buffer.text == "/hel"
                    and app.buffer.complete_state is not None
                    and [c.text for c in app.buffer.complete_state.completions] == ["/help"]
                )
                pipe.send_text("\t")
                await wait_until(lambda: app.buffer.text == "/help" and app.buffer.complete_state is None)
                pipe.send_text("\t")
                await asyncio.sleep(0.05)
                assert app.buffer.text == "/help"
                assert app.buffer.complete_state is None
            finally:
                app.exit()
                await asyncio.wait_for(task, timeout=3)

    asyncio.run(scenario())


def test_live_exact_slash_command_keeps_completion_menu_and_supports_enter_tab_esc():
    """Typing a full command like '/model' or '/help' keeps its completion menu visible; Enter runs immediately, Tab opens subcommands, Esc dismisses."""
    async def wait_until(predicate):
        for _ in range(200):
            if predicate():
                return
            await asyncio.sleep(0.01)
        raise TimeoutError("completion state did not settle")

    async def scenario():
        runner = AgentRunner(model=scripted_model([AIMessage(content="unused")]), backend=StateBackend())
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            task = asyncio.create_task(app.run_async())
            try:
                await asyncio.sleep(0.03)
                # 1. Typing full '/mcp' keeps the menu open with '/mcp' visible.
                pipe.send_text("/mcp")
                await wait_until(
                    lambda: app.buffer.text == "/mcp"
                    and app.buffer.complete_state is not None
                    and [c.text for c in app.buffer.complete_state.completions] == ["/mcp"]
                )

                # 2. Pressing Tab on exact '/mcp' jumps straight into Stage 2 subcommands.
                pipe.send_text("\t")
                await wait_until(
                    lambda: app.buffer.text == "/mcp "
                    and app.buffer.complete_state is not None
                    and "enable" in [c.text for c in app.buffer.complete_state.completions]
                )

                # 3. Pressing Esc dismisses completion cleanly.
                pipe.send_text("\x1b")
                await wait_until(lambda: app.buffer.complete_state is None)

                # 4. Typing full '/help' keeps '/help' visible; single Enter executes it immediately.
                pipe.send_text("\x15/help")
                await wait_until(
                    lambda: app.buffer.text == "/help"
                    and app.buffer.complete_state is not None
                    and [c.text for c in app.buffer.complete_state.completions] == ["/help"]
                )
                pipe.send_text("\r")
                await wait_until(lambda: any(b.command_title == "/help" for b in app.state.blocks))
            finally:
                app.exit()
                await asyncio.wait_for(task, timeout=3)

    asyncio.run(scenario())
