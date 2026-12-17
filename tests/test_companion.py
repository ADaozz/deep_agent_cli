"""Companion geometry, offline animation, observation evidence and isolation."""
import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import shutil
import signal
import sys
from threading import Event
from zoneinfo import ZoneInfo

from deepagents.backends import StateBackend
from langchain_core.messages import AIMessage
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output import DummyOutput
import pytest

from agent.cli.app import CliApplication
from agent.companion import STATES
from agent.companion.config import ACCENT
from agent.companion.controller import Companion
from agent.companion.monitor import Service, ServiceMonitor, _GpuSnapshot, format_bytes, format_rate, services, sparkline
from agent.companion.pixel_icon import (
    ICON_HEIGHT,
    ICON_WIDTH,
    PIXEL_ICONS,
    icon_for_target,
    render_pixel_icon,
)
from tests.host_command import _run_process
from agent.runtime.contracts import RunEvent
from agent.runtime.runner import AgentRunner
from tests.cli_support import paint
from tests.conftest import scripted_model


@pytest.mark.parametrize("draft", ["single line", "输入 very long " * 28])
def test_resizing_preserves_draft_and_clips_both_columns(draft, monkeypatch):
    from io import StringIO
    import re

    from prompt_toolkit.output.color_depth import ColorDepth
    from prompt_toolkit.output.vt100 import Vt100_Output

    from agent.cli.gitinfo import GitSummary
    from agent.companion.config import MUTED

    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            assert tz == ZoneInfo("Asia/Shanghai")
            return cls(2026, 11, 20, 13, 16, seconds, tzinfo=tz)

    seconds = 0
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("PROMPT_TOOLKIT_COLOR_DEPTH", raising=False)
    monkeypatch.setattr("agent.companion.panel.datetime", Clock)
    monkeypatch.setattr("agent.companion.panel.detect_runtime_environment", lambda: "WSL2")
    monkeypatch.setattr("agent.companion.panel.host_distribution", lambda: "Ubuntu 24.04")

    async def run():
        nonlocal seconds
        runner = AgentRunner(model=scripted_model([]), backend=StateBackend())
        terminal = StringIO()
        output = Vt100_Output(
            terminal, lambda: Size(rows=48, columns=180), term="xterm-256color",
            default_color_depth=ColorDepth.DEPTH_24_BIT,
        )
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=output)
            app.buffer.text = draft
            app.lain_buffer.text = "Lain draft"
            app.state.add_system("tool output " * 500)
            editor_positions = {}
            for seconds, (columns, rows, count) in enumerate([
                (300, 48, 0), (240, 48, 0), (180, 48, 0), (160, 40, 2), (142, 32, 1), (120, 32, 2),
                (106, 26, 1), (80, 24, 0), (180, 48, 2),
            ]):
                app.companion.services = tuple(
                    Service(300 + i, "", 300 + i, "job", False, (8000 + i,)) for i in range(count)
                )
                app._git_summary = GitSummary(branch="master", available=True) if count else GitSummary()
                app.application.output.get_size = lambda: Size(rows=rows, columns=columns)
                paint(app)
                screen = app.application.renderer._last_screen
                width = app._width()
                assert app.transcript_window.render_info.window_width == width
                assert app.application.layout.current_window.render_info.window_width == width - 2
                assert app.buffer.text == draft
                if width == columns:
                    continue
                positions = screen.visible_windows_to_write_positions
                main_editor = positions[app.application.layout.current_window]
                lain_editor = next(pos for window, pos in positions.items() if window.content is app.lain_editor)
                assert lain_editor.ypos == main_editor.ypos + main_editor.height - 1
                prompt = screen.data_buffer[lain_editor.ypos][lain_editor.xpos - 2]
                assert prompt.char == "›" and ACCENT in prompt.style
                assert screen.data_buffer[lain_editor.ypos][lain_editor.xpos].char == "L"
                for main_y, lain_y in (
                    (main_editor.ypos - 1, lain_editor.ypos - 1),
                    (main_editor.ypos, lain_editor.ypos),
                    (main_editor.ypos + main_editor.height, lain_editor.ypos + 1),
                ):
                    main_cell = screen.data_buffer[main_y][main_editor.xpos]
                    lain_cell = screen.data_buffer[lain_y][lain_editor.xpos]
                    for cell in (main_cell, lain_cell):
                        assert app.application.style.get_attrs_for_style_str(cell.style).bgcolor == "1c1526"
                assert screen.data_buffer[lain_editor.ypos - 1][lain_editor.xpos].char == " "
                assert screen.data_buffer[lain_editor.ypos + 1][lain_editor.xpos].char == " "
                assert all(screen.data_buffer[y][width].char == "│" for y in range(2, rows))
                right = "\n".join("".join(screen.data_buffer[y][x].char for x in range(width+1, columns))
                                  for y in range(rows))
                for label in (
                    "CPU", "GPU", "RAM", "DISK", "Git", "Services",
                    "Talk To Companion", "Tool Health",
                ):
                    assert label in right
                assert "Ctrl←/→" not in right
                panel = right.splitlines()[2:]
                timestamp = f"2026-11-20 13:16:{seconds:02d}"
                separator = "·" if columns == 120 else " · "
                suffix = " · Ubuntu 24.04" if columns == 300 else ""
                assert panel[0].endswith(f"{timestamp}{separator}WSL2{suffix}  ")
                if not suffix:
                    assert panel[1].endswith("Ubuntu 24.04  ")
                title = panel[0].split(timestamp, 1)[0].strip()
                assert title == (
                    "Companion [ Lain Iwakura ]" if columns >= 240 else
                    "Lain Iwakura" if columns >= 160 else "Lain"
                )
                git_idx = next(i for i, row in enumerate(panel) if row.strip().startswith("Git"))
                assert ("master · clean" if count else "No repository") in panel[git_idx]
                heading = next(i for i, row in enumerate(panel) if "Services" in row)
                assert heading == git_idx + 1
                assert (f"{count} running" if count else "/watch") in panel[heading]
                chart_heading = next(i for i, row in enumerate(panel) if "Tool Health" in row)
                assert chart_heading == heading + 1 + count
                assert panel[chart_heading].strip().endswith("0 calls")
                assert panel[chart_heading + 1].strip().startswith("✦ Talk To Companion")
                assert panel[chart_heading + 1].strip().endswith("Lain")
                assert not panel[chart_heading + 2].strip()
                assert "Watching current session" not in right and "0 active" not in right
                assert MUTED in screen.data_buffer[chart_heading + 2][columns - 3].style
                editor_positions[columns] = lain_editor.ypos
                assert all(row.startswith("  ") and row.endswith("  ") for row in panel)
                assert columns - width - 1 == round(columns * .28)
                assert any("NAVI // STANDBY" in row for row in panel)
                inner_w = columns - width - 5
                if inner_w < 40 or rows - 4 < 36:
                    assert any("(・_・)" in row for row in panel)
                resources = next(i for i, row in enumerate(panel) if "CPU" in row)
                assert panel[resources].count(" │ ") == 3
                title_divider = 1 if suffix else 2
                for divider in (
                    title_divider, resources - 1, resources + 2,
                ):
                    assert panel[divider].strip() == "─" * (columns - width - 5)
                    assert ACCENT in screen.data_buffer[divider + 2][width + 3].style
                for service in app.companion.services:
                    assert service.name in right
                    assert f":{service.ports[0]}" in right
                assert "tool output" not in right
            chart_y = chart_heading + 2

            def assert_live_cell(expected_rate, expected_glyph):
                paint(app)
                screen = app.application.renderer._last_screen
                def side_row(y):
                    return "".join(screen.data_buffer[y][x].char for x in range(app._width(), 180))

                assert expected_rate in side_row(chart_y)
                assert expected_glyph in side_row(chart_y + 1)

            app.companion.event(RunEvent("tool_started", tool_call_id="live", name="read"), "fixed model")
            app.companion.event(RunEvent("tool_completed", tool_call_id="live"), "fixed model")
            assert_live_cell("1 call · 100% success", "■")
            app.companion.event(RunEvent("tool_started", tool_call_id="live-failed", name="read"), "fixed model")
            app.companion.event(RunEvent("tool_completed", tool_call_id="live-failed", is_error=True), "fixed model")
            assert_live_cell("2 calls · 50% success", "×")
            for i, name in enumerate(("read", "write", "execute", "search", "grep")):
                app.companion.event(RunEvent("tool_started", tool_call_id=str(i), name=name), "fixed model")
                app.companion.event(RunEvent("tool_completed", tool_call_id=str(i), is_error=i == 0), "fixed model")
            for columns, rows in ((180, 48), (120, 32)):
                terminal.seek(0)
                terminal.truncate()
                app.application.output.get_size = lambda: Size(rows=rows, columns=columns)
                paint(app)
                if columns == 180:
                    update = terminal.getvalue()
                    assert "\x1b[J" not in update and "\x1b[2J" not in update
                    sgr = re.findall(r"\x1b\[([0-9;]+)m", update)
                    assert any("38;2;255;85;133" in sequence for sequence in sgr)
                    assert any("38;2;255;213;236" in sequence for sequence in sgr)
                screen = app.application.renderer._last_screen
                width = app._width()
                side_rows = ["".join(screen.data_buffer[y][x].char for x in range(width + 1, columns))
                             for y in range(rows)]
                chat_y = next(y for y, row in enumerate(side_rows) if "Talk To Companion" in row)
                assert side_rows[chat_y - 1].strip().endswith("× 2 failed")
                assert not side_rows[chat_y + 1].strip()
                editor = next(pos for window, pos in screen.visible_windows_to_write_positions.items()
                              if window.content is app.lain_editor)
                assert editor.ypos == editor_positions[columns]
                side_cells = [screen.data_buffer[y][x] for y in range(2, chat_y) for x in range(width, columns)]
                assert any(cell.char == "×" and "#FF5585" in cell.style for cell in side_cells)
                assert "× 2 failed" in "".join(cell.char for cell in side_cells)
        runner.close()
    asyncio.run(run())


def test_mouse_drag_copies_lain_chat_and_preserves_scroll_and_input_focus(monkeypatch):
    from prompt_toolkit.application.current import set_app
    from prompt_toolkit.data_structures import Point
    from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType

    copied = []
    monkeypatch.setattr(
        "agent.cli.app.copy_to_clipboard", lambda content, **kwargs: copied.append(content)
    )

    async def run():
        runner = AgentRunner(model=scripted_model([]), backend=StateBackend())
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            application = app.application
            application.output.get_size = lambda: Size(rows=60, columns=180)
            for i in range(20):
                app.companion.log(f"history {i}")
            app.companion.log("你好", speaker="You")
            # Use a Markdown hard line break so the drag spans two rendered rows.
            app.companion.log("玲音 alpha line  \n下一行 beta")
            paint(app)
            application.layout.update_parents_relations()
            renderer = application.renderer
            screen = renderer._last_screen
            side_x = app._width() + 1

            def find_line(text):
                for y in range(60):
                    cells = screen.data_buffer[y]
                    visible = "".join(cells[x].char for x in range(side_x, 180))
                    if text in visible:
                        return y, cells
                raise AssertionError(f"Missing sidebar line: {text}")

            first_y, first_cells = find_line("玲音 alpha line")
            last_y, last_cells = find_line("下一行 beta")
            assert first_y < last_y
            _, talk_cells = find_line("Talk To Companion")
            talk_start = next(x for x in range(side_x, 180) if talk_cells[x].char == "T")
            _, user_cells = find_line("你 · ")
            user_start = next(x for x in range(side_x, 180) if user_cells[x].char == "你")
            _, lain_cells = find_line("玲音 · ")
            lain_start = next(x for x in range(side_x, 180) if lain_cells[x].char == "玲")
            assert ACCENT in talk_cells[talk_start].style
            assert ACCENT in user_cells[user_start].style
            assert ACCENT in lain_cells[lain_start].style
            first_x = next(x for x in range(side_x, 180) if first_cells[x].char == "玲")
            last_x = max(x for x in range(side_x, 180) if last_cells[x].char == "a")

            def mouse(kind, x, y, button=MouseButton.LEFT):
                handler = renderer.mouse_handlers.mouse_handlers[y][x]
                with set_app(application):
                    handler(MouseEvent(Point(x=x, y=y), kind, button, frozenset()))

            mouse(MouseEventType.MOUSE_DOWN, first_x + 1, first_y)
            mouse(MouseEventType.MOUSE_MOVE, last_x, last_y)
            paint(app)
            selected = renderer._last_screen.data_buffer[first_y][first_x]
            assert "class:transcript-selection" in selected.style
            mouse(MouseEventType.MOUSE_UP, last_x, last_y)
            async with asyncio.timeout(2):
                while not copied:
                    await asyncio.sleep(0.01)
            assert [line.lstrip() for line in copied[0].splitlines()] == [
                "玲音 alpha line", "下一行 beta",
            ]
            assert application.layout.current_control is app.editor_control

            mouse(MouseEventType.SCROLL_UP, last_x, last_y, MouseButton.NONE)
            assert app.companion.anchor is not None
            editor = next(
                pos for window, pos in renderer._last_screen.visible_windows_to_write_positions.items()
                if window.content is app.lain_editor
            )
            mouse(MouseEventType.MOUSE_DOWN, editor.xpos, editor.ypos)
            mouse(MouseEventType.MOUSE_UP, editor.xpos, editor.ypos)
            assert application.layout.current_control is app.lain_editor
            assert len(copied) == 1
            chart_y, chart_cells = find_line("Tool Health")
            chart_x = next(x for x in range(side_x, 180) if chart_cells[x].char == "T")
            mouse(MouseEventType.MOUSE_DOWN, chart_x, chart_y)
            mouse(MouseEventType.MOUSE_UP, chart_x + len("Tool Health") - 1, chart_y)
            async with asyncio.timeout(2):
                while len(copied) < 2:
                    await asyncio.sleep(0.01)
            assert copied[1] == "Tool Health"
        runner.close()

    asyncio.run(run())


@pytest.mark.parametrize("name", ("lain", "aoi"))
def test_pixel_icons_render_truecolor_half_blocks_without_braille(name):
    rows = render_pixel_icon(name, bg="#16111e")
    assert len(rows) == ICON_HEIGHT
    for row in rows:
        text = "".join(ch for _, ch in row)
        assert len(text) == ICON_WIDTH
        assert all(ch in (" ", "▀", "▄") for ch in text)
        assert all(not (0x2800 <= ord(ch) <= 0x28FF) for ch in text)
    # Corners are transparent and inherit the active theme background.
    assert "bg:#16111e" in rows[0][0][0]
    assert set(PIXEL_ICONS) == {"lain", "aoi"}


def test_local_shows_lain_and_ssh_switches_panel_to_muko_aoi(tmp_path):
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.layout import Window
    from prompt_toolkit.layout.controls import BufferControl

    from agent.cli.gitinfo import GitSummary
    from agent.companion.panel import build_panel

    assert icon_for_target(is_ssh=False) == "lain"
    assert icon_for_target(is_ssh=True) == "aoi"

    c = companion(tmp_path, lambda: "session")
    assert c.active_icon_name() == "lain"
    assert c.persona_name() == "玲音"

    c.telemetry_target = "ssh:gpu-a100"
    assert c.active_icon_name() == "aoi"
    assert c.persona_name() == "Muko Aoi"
    c.log("显存负载正常。", speaker="Lain")

    class _Chart:
        def draw(self, w, h):
            return [[("", "Tool Health")]]

    panel = build_panel(
        c,
        lambda: GitSummary(branch="main", available=True),
        _Chart(),
        Window(BufferControl(Buffer()), height=1),
        footer_rows=2,
    )
    content = panel.children[1]
    header_ui = content.children[0].content.create_content(46, 2)
    header_text = "\n".join("".join(t for _, t in header_ui.get_line(i)) for i in range(header_ui.line_count))
    assert "Muko Aoi" in header_text
    assert "Lain" not in header_text

    banner_ui = content.children[2].content.create_content(46, 12)
    banner_text = "\n".join("".join(t for _, t in banner_ui.get_line(i)) for i in range(banner_ui.line_count))
    assert "AOI // STANDBY" in banner_text
    assert "Lain" not in banner_text and "NAVI" not in banner_text

    chat_hdr_ui = content.children[9].content.create_content(46, 1)
    heading = "".join(t for _, t in chat_hdr_ui.get_line(0))
    assert heading.startswith("✦ Talk To Companion") and heading.endswith("Aoi")

    chat_lines = panel.chat_rows.visible_lines(46, 6)
    chat_text = "\n".join("".join(t for _, t in line) for line in chat_lines)
    assert "Muko Aoi" in chat_text
    assert "玲音" not in chat_text and "Lain" not in chat_text


def test_cli_detects_truecolor_on_wsl_and_modern_terminals(monkeypatch):
    from prompt_toolkit.output.color_depth import ColorDepth

    for key in ("NO_COLOR", "PROMPT_TOOLKIT_COLOR_DEPTH", "COLORTERM", "WT_SESSION", "WSL_DISTRO_NAME", "TERM_PROGRAM", "TERM"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert CliApplication._detect_color_depth(None) is None

    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    assert CliApplication._detect_color_depth(None) is ColorDepth.DEPTH_24_BIT

    monkeypatch.delenv("WSL_DISTRO_NAME")
    monkeypatch.setenv("COLORTERM", "truecolor")
    assert CliApplication._detect_color_depth(None) is ColorDepth.DEPTH_24_BIT

    monkeypatch.setenv("NO_COLOR", "1")
    assert CliApplication._detect_color_depth(None) is ColorDepth.DEPTH_1_BIT

    monkeypatch.delenv("NO_COLOR")
    assert CliApplication._detect_color_depth(DummyOutput()) is None


def companion(tmp_path, session):
    return Companion(workspace=tmp_path, config_dir=tmp_path, session=session, geometry=lambda: (64,16),
                     invalidate=lambda: None, timezone=ZoneInfo("UTC"))


def test_statistics_idempotent_attributed_at_start_and_persisted(tmp_path):
    async def run():
        c = companion(tmp_path, lambda: "session")
        c.event(RunEvent("run_started"), "first")
        for i in range(3):
            event = RunEvent("tool_started", tool_call_id=str(i), name="read", message_id="parallel")
            c.event(event, "first")
            c.event(event, "second")
        c.event(RunEvent("tool_started", tool_call_id="four", name="edit"), "second")
        c.event(RunEvent("tool_completed", tool_call_id="0"), "second")
        c.event(RunEvent("tool_completed", tool_call_id="1", is_error=True), "second")
        c.event(RunEvent("run_completed"), "second")
        assert c.batches == {"parallel": ["read"] * 3}
        await c.save_statistics()
        other = companion(tmp_path, lambda: "session")
        await other.save_statistics(read=True)
        series = other.timeline.series
        assert series["first","default","read"].counts == {"success":1, "failed":1, "unknown":1}
        assert series["second","default","edit"].counts == {"unknown":1}
    asyncio.run(run())


def test_persona_is_shared_and_chat_uses_its_own_instructions(monkeypatch):
    from langchain_core.messages import AIMessageChunk

    from agent.companion.worker import create_chat

    prompts = []
    requests = []
    chunks = []
    environment = "环境信息\nos=Ubuntu 24.04 runtime=WSL2"

    class Graph:
        async def ainvoke(self, data, config):
            system, user = data["messages"]
            prompts.append(system.content)
            requests.append(user[1])
            callback = config["callbacks"][0]
            callback.on_llm_start()
            for text in ("<thi", "nk>内部内容</think>我看到", "了一次超时。"):
                callback.on_llm_new_token(text, chunk=AIMessageChunk(content=text))
            return {"messages": [AIMessage(content="我看到了一次超时。")]}

    monkeypatch.setattr("agent.companion.worker.create_react_agent", lambda model, tools: Graph())
    chat = create_chat(None, None, persona="Shared persona", instructions="Chat only")
    snapshot = {"question": "为什么execute工具出错多", "tool_evidence": [], "execute_environment": environment}
    assert asyncio.run(chat(snapshot, on_chunk=chunks.append)) == {
        "message": "我看到了一次超时。",
    }
    prompt = prompts[0]
    assert prompt.startswith("Shared persona") and "Chat only" in prompt and prompt.endswith(environment)
    assert chunks == ["我看到", "我看到了一次超时。"]
    assert requests[0].endswith("\n为什么execute工具出错多")
    assert '"tool_evidence": []' in requests[0]
    assert '"execute_environment"' not in requests[0]


def test_late_reply_from_old_session_and_worker_crash(tmp_path, monkeypatch):
    async def run():
        session = ["first"]
        c = companion(tmp_path, lambda: session[0])
        # Separate fake process waits on a test signal before sending a stale reply.
        signal_path = tmp_path / "release"
        code = """
import json, sys, time
from pathlib import Path
print('{"status":"ready"}', flush=True)
r = json.loads(input())
p = Path(sys.argv[1])
p.with_suffix('.waiting').touch()
while not p.exists(): time.sleep(.01)
print(json.dumps(dict(session=r['session'],seq=r['seq'],token=r['token'],behavior='curious',message='stale',status='ok')),flush=True)
"""
        async def launch(*args):
            return await asyncio.create_subprocess_exec(sys.executable,"-c",code,str(signal_path),
                                                        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        monkeypatch.setattr("agent.companion.controller.start_worker",launch)
        for i in range(3):
            c.event(RunEvent("tool_started",tool_call_id=str(i),name="write"),"a")
            c.event(RunEvent("tool_completed",tool_call_id=str(i),is_error=True),"a")
        c.event(RunEvent("run_completed"),"a")
        assert not c.timeline.queue
        assert c.ask("刚才的失败是什么") == "已发给玲音。"
        task = asyncio.create_task(c.worker_session())
        async with asyncio.timeout(5):
            while not signal_path.with_suffix(".waiting").exists():
                await asyncio.sleep(.01)
            session[0] = "second"
            c.sync_session()
            signal_path.touch()
            await task
        assert c.connection == "STARTING"
        assert all(text != "stale" for _, _, text in c.logs)
    asyncio.run(run())


def test_host_background_service_outlives_launch_shell(tmp_path):
    result = _run_process("sleep 60 </dev/null >/dev/null 2>&1 & echo $!", shell=True, cwd=tmp_path,
                          timeout=3, max_output_bytes=4096)
    pid = int(result.output.strip())
    try:
        assert any(row.pid == pid and row.name == "sleep" for row in services())
    finally:
        os.kill(pid, signal.SIGTERM)


@pytest.mark.sandbox
def test_sandbox_services_use_namespace_pids_and_expire(tmp_path):
    from time import monotonic, sleep

    from agent.execution.backend import BubblewrapBackend
    from agent.execution.policy import SandboxConfig
    if not shutil.which("bwrap"):
        pytest.skip("Bubblewrap unavailable")
    probe = subprocess.run([shutil.which("bwrap"), "--unshare-user", "--unshare-net", "--ro-bind", "/", "/", "true"],
                           capture_output=True, text=True)
    if probe.returncode and any(s in probe.stderr.lower() for s in ("not permitted", "permission denied", "namespace")):
        if os.getenv("REQUIRE_BWRAP_TEST") == "1":
            pytest.fail(probe.stderr)
        pytest.skip(probe.stderr)
    assert probe.returncode == 0, probe.stderr
    backend = BubblewrapBackend(SandboxConfig(workspace=tmp_path), executable=shutil.which("bwrap"))
    try:
        result = backend.execute("python3 -m http.server 8001 >/dev/null 2>&1 & echo $!; "
                                 "python3 -m http.server 8002 >/dev/null 2>&1 & echo $!; "
                                 "sleep 60 >/dev/null 2>&1 & echo $!",timeout=5)
        assert result.exit_code == 0, result.output
        ids = set(map(int, result.output.split()))
        deadline = monotonic() + 3
        while True:
            rows = [row for row in services() if row.sandbox]
            ports = {port for row in rows for port in row.ports}
            if {8001, 8002} <= ports or monotonic() >= deadline:
                break
            sleep(.05)
        assert {row.pid for row in rows} == ids
        assert sorted(row.name for row in rows) == ["http.server","http.server","sleep"]
        assert sorted(row.ports for row in rows) == [(), (8001,), (8002,)]
    finally:
        backend.pool.shutdown()
    assert not any(row.sandbox for row in services())


def test_log_anchor_survives_appends_and_resumes_at_bottom(tmp_path):
    from agent.companion.panel import ChatRows

    c = companion(tmp_path, lambda: "session")
    view = ChatRows(c)
    for i in range(15):
        c.log(f"line {i} " + "长文本" * 8)
    newest = view.visible_lines(30, 4)
    view.scroll_lines(-1)
    pinned = view.visible_lines(30, 4)
    assert pinned != newest
    c.log("the next event")
    assert view.visible_lines(30, 4) == pinned
    view.scroll_lines(100)
    assert c.anchor is None
    assert "the next event" in "".join(text for row in view.visible_lines(30, 4) for _,text in row)


def test_chat_rows_render_markdown_like_main_transcript(tmp_path):
    from agent.companion.panel import ChatRows

    c = companion(tmp_path, lambda: "session")
    c.log("查到了：**失败率 40%**\n\n- execute\n- read_file")
    plain = "\n".join(
        "".join(text for _, text in line)
        for line in ChatRows(c).visible_lines(48, 12)
    )
    assert "失败率 40%" in plain
    assert "**失败率" not in plain
    assert "execute" in plain
    assert "read_file" in plain


def test_status_rows_render_as_muted_logs(tmp_path):
    from agent.companion.panel import ChatRows
    from agent.companion.config import MUTED

    c = companion(tmp_path, lambda: "session")
    c.log("服务已启动：demo（PID 1）", "Status")
    c.log("未配置 **Companion** 密钥", "Status")
    lines = ChatRows(c).visible_lines(80, 12)
    compact = "".join(text for line in lines for _, text in line)
    assert " | INFO     | " in compact
    assert "服务已启动：demo（PID 1）" in compact
    assert "**Companion**" in compact
    assert "日志 · " not in compact
    assert "提示" not in compact
    # Full wall-clock stamp, not HH:MM only.
    assert any(
        stamp.count("-") == 2 and ":" in stamp
        for stamp, speaker, _ in c.logs
        if speaker == "Status"
    )
    assert all(
        style == MUTED
        for line in lines
        for style, text in line
        if text.strip()
    )


def test_behavior_updates_immediately_and_temporary_states_expire(tmp_path):
    c = companion(tmp_path, lambda: "session")
    assert c.behavior == "idle"
    c.event(RunEvent("run_started"), "model")
    assert c.behavior == "focused"
    c.event(RunEvent("tool_started", name="read", tool_call_id="a"), "model")
    assert c.behavior == "observing"
    c.event(RunEvent("run_completed"), "model")
    assert c.behavior == "relieved"
    assert c.until > 0
    c.until = 1.0  # force expired monotonic deadline
    assert c._advance_behavior() is True
    assert c.behavior == "idle"
    assert c.until == 0


def _write_fake_proc(
    proc_root: Path,
    pid: int,
    *,
    ppid: int,
    comm: str,
    cmdline: str,
    started: str = "100",
    utime: int = 0,
    stime: int = 0,
    rss_pages: int = 1000,
    env: bytes = b"",
    io_read: int | None = None,
    io_write: int | None = None,
) -> Path:
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    # Build valid /proc/<pid>/stat with 22 fields after ")":
    # [0]=state, [1]=ppid, ..., [11]=utime, [12]=stime, ..., [19]=starttime, ..., [21]=rss
    fields = ["S", str(ppid)] + ["0"] * 9 + [str(utime), str(stime)] + ["0"] * 6 + [started, "0", str(rss_pages)]
    (pdir / "stat").write_text(f"{pid} ({comm}) " + " ".join(fields) + "\n")
    (pdir / "comm").write_text(comm + "\n")
    (pdir / "cmdline").write_bytes(cmdline.replace(" ", "\0").encode() + b"\0")
    (pdir / "environ").write_bytes(env)
    (pdir / "status").write_text(f"Name:\t{comm}\nNSpid:\t{pid}\n")
    (pdir / "fd").mkdir(exist_ok=True)
    if io_read is not None or io_write is not None:
        (pdir / "io").write_text(f"read_bytes: {io_read or 0}\nwrite_bytes: {io_write or 0}\n")
    return pdir


def test_service_monitor_aggregates_process_tree_and_four_dim_metrics(tmp_path):
    from agent.execution.service_observation import OWNER, OWNER_VARIABLE

    proc = tmp_path / "proc"
    proc.mkdir()
    # 64 GiB MemTotal
    (proc / "meminfo").write_text(f"MemTotal:       {64 * 1024 * 1024} kB\n")
    owner_env = f"{OWNER_VARIABLE}={OWNER}:cmd-llm\0".encode()
    clock_now = [100.0]
    gpu = _GpuSnapshot(
        vram_by_pid={
            2001: (10 * 1024**3, {"GPU-0"}),
            2002: (8 * 1024**3, {"GPU-0"}),
        },
        sm_by_pid={2001: 88, 2002: 94},
        gpu_totals={"GPU-0": 24 * 1024**3},
    )

    # Master + 2 workers forming 1 process tree.
    _write_fake_proc(proc, 2000, ppid=1, comm="python3", cmdline="python3 -m vllm.api", started="50",
                     utime=100, stime=20, rss_pages=262144, env=owner_env, io_read=1024**3, io_write=1024**2)
    _write_fake_proc(proc, 2001, ppid=2000, comm="python3", cmdline="python3 -m vllm.worker", started="51",
                     utime=200, stime=50, rss_pages=524288, env=owner_env, io_read=2 * 1024**3, io_write=2 * 1024**2)
    _write_fake_proc(proc, 2002, ppid=2000, comm="python3", cmdline="python3 -m vllm.worker", started="52",
                     utime=200, stime=50, rss_pages=524288, env=owner_env, io_read=2 * 1024**3, io_write=2 * 1024**2)

    # External non-CLI service (master + child) watched via /watch ollama.
    _write_fake_proc(proc, 3000, ppid=1, comm="ollama", cmdline="/usr/bin/ollama serve", started="60",
                     utime=50, stime=10, rss_pages=131072, env=b"", io_read=500 * 1024**2, io_write=1024**2)
    _write_fake_proc(proc, 3001, ppid=3000, comm="ollama", cmdline="/usr/bin/ollama runner", started="61",
                     utime=100, stime=10, rss_pages=262144, env=b"", io_read=100 * 1024**2, io_write=0)

    mon = ServiceMonitor(proc, gpu_sampler=lambda: gpu, clock=lambda: clock_now[0])
    first = mon.sample(watches=("ollama",))
    assert len(first) == 2
    vllm0 = next(r for r in first if not r.external)
    ext0 = next(r for r in first if r.external)
    assert vllm0.proc_count == 3
    assert vllm0.name == "vllm.api"
    assert vllm0.cpu_pct is None  # first sample has no delta yet
    assert vllm0.vram_bytes == 18 * 1024**3
    assert vllm0.vram_total_bytes == 24 * 1024**3
    assert vllm0.gpu_pct == 94
    assert ext0.proc_count == 2
    assert ext0.name == "ollama"

    # Advance clock by 2.0s and bump CPU ticks + Disk I/O.
    clock_now[0] = 102.0
    clk = int(os.sysconf("SC_CLK_TCK")) or 100
    _write_fake_proc(proc, 2000, ppid=1, comm="python3", cmdline="python3 -m vllm.api", started="50",
                     utime=100 + clk, stime=20, rss_pages=262144, env=owner_env,
                     io_read=1024**3 + 200 * 1024**2, io_write=1024**2 + 2 * 1024**2)
    _write_fake_proc(proc, 2001, ppid=2000, comm="python3", cmdline="python3 -m vllm.worker", started="51",
                     utime=200 + 2 * clk, stime=50, rss_pages=524288, env=owner_env,
                     io_read=2 * 1024**3 + 400 * 1024**2, io_write=2 * 1024**2)
    _write_fake_proc(proc, 2002, ppid=2000, comm="python3", cmdline="python3 -m vllm.worker", started="52",
                     utime=200 + clk, stime=50, rss_pages=524288, env=owner_env,
                     io_read=2 * 1024**3, io_write=2 * 1024**2)

    second = mon.sample(watches=("ollama",))
    vllm1 = next(r for r in second if not r.external)
    # 4 * clk ticks across 2.0s = 200% CPU (2 cores active across tree).
    assert vllm1.cpu_pct == pytest.approx(200.0, abs=1.0)
    assert vllm1.io_read_bps == pytest.approx(300 * 1024**2, rel=0.02)
    assert vllm1.io_write_bps == pytest.approx(1024**2, rel=0.02)
    assert vllm1.io_read_total == 5 * 1024**3 + 600 * 1024**2
    assert vllm1.ram_bytes == (262144 + 524288 + 524288) * (int(os.sysconf("SC_PAGE_SIZE")) or 4096)
    assert vllm1.ram_pct is not None and vllm1.ram_pct > 0


def test_service_rows_click_expand_cap_two_and_sparkline(tmp_path):
    from prompt_toolkit.data_structures import Point
    from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType

    from agent.companion.panel import ServiceRows

    c = companion(tmp_path, lambda: "session")
    s1 = Service(101, "1", 101, "vllm", False, (8000,), proc_count=5, cpu_pct=42.0,
                 ram_bytes=4 * 1024**3, ram_pct=6.2, gpu_pct=92, vram_bytes=18 * 1024**3,
                 vram_total_bytes=24 * 1024**3, io_read_bps=50 * 1024**2, io_write_bps=0.0,
                 io_read_total=14 * 1024**3, io_write_total=12 * 1024**2)
    s2 = Service(102, "2", 102, "redis", False, (6379,), cpu_pct=3.0, ram_bytes=128 * 1024**2,
                 ram_pct=0.2, io_read_bps=0.0, io_write_bps=1024.0, io_read_total=0, io_write_total=4096)
    s3 = Service(103, "3", 103, "ollama", False, (11434,), external=True, cpu_pct=15.0,
                 ram_bytes=2 * 1024**3, ram_pct=3.1)
    c.services = (s1, s2, s3)
    c._record_service_history(c.services)
    c._record_service_history(c.services)

    rows_ctrl = ServiceRows(c)
    # Compact by default: 1 header + 3 compact rows = 4 lines.
    assert rows_ctrl.desired_height() == 4
    compact_lines = rows_ctrl.draw(44, 12)
    assert len(compact_lines) == 4
    assert "▸ " in "".join(t for _, t in compact_lines[1])

    # Click row 1 (s1) -> expands to 4-line card with CPU / GPU / RAM / I/O + sparkline.
    rows_ctrl.mouse_handler(MouseEvent(Point(2, 1), MouseEventType.MOUSE_UP, MouseButton.LEFT, frozenset()))
    assert c.expanded_service_keys() == (s1.key,)
    assert rows_ctrl.desired_height() == 1 + 4 + 1 + 1
    expanded = rows_ctrl.draw(44, 12)
    card_text = "\n".join("".join(t for _, t in line) for line in expanded[1:5])
    assert "[PIN]" in card_text
    assert "CPU" in card_text and "RAM" in card_text
    assert "GPU" in card_text and "VRM" in card_text and "18.0G/24.0G" in card_text
    assert "I/O" in card_text and "14.0G/12M" in card_text

    # Expand s2 and s3 -> cap at 2 (FIFO evicts s1).
    c.toggle_expand(s2.key)
    assert c.expanded_service_keys() == (s1.key, s2.key)
    c.toggle_expand(s3.key)
    assert c.expanded_service_keys() == (s2.key, s3.key)

    # Click expanded card row to collapse s2.
    rows_ctrl.draw(44, 12)
    rows_ctrl.mouse_handler(MouseEvent(Point(2, 2), MouseEventType.MOUSE_UP, MouseButton.LEFT, frozenset()))
    assert c.expanded_service_keys() == (s3.key,)

    # Helpers smoke check.
    assert format_bytes(18 * 1024**3) == "18.0G"
    assert format_rate(1.5 * 1024**3) == "1.5G/s"
    assert len(sparkline([10, 50, 100], 6)) == 6


def test_watch_slash_command_and_lain_has_no_icon_switch(tmp_path):
    from prompt_toolkit.document import Document

    async def run():
        runner = AgentRunner(model=scripted_model([]), backend=StateBackend())
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            s1 = Service(777, "1", 777, "vllm-server", False, (8000,), cpu_pct=25.0, ram_bytes=512 * 1024**2)
            app.companion.services = (s1,)

            # /watch <name> pins active service; /watch <external> adds external watch rule.
            await app.command_by_name["watch"].handler(app, "vllm")
            assert app.companion.expanded_service_keys() == (s1.key,)
            await app.command_by_name["watch"].handler(app, "ollama")
            assert "ollama" in app.companion.watches
            await app.command_by_name["watch"].handler(app, "list")
            assert any("vllm-server" in b.content and "ollama" in b.content for b in app.state.blocks)
            await app.command_by_name["watch"].handler(app, "off ollama")
            assert "ollama" not in app.companion.watches
            await app.command_by_name["watch"].handler(app, "off")
            assert not app.companion.pinned_keys and not app.companion.watches

            # Tab completion exposes /watch subcommands; /lain only exposes stats (no icon switch).
            app.slash_completer.subcommand_command = "watch"
            watch_comps = [item.text for item in app.slash_completer.get_completions(Document("/watch "), None)]
            assert "list" in watch_comps and "off" in watch_comps and "vllm-server" in watch_comps
            app.slash_completer.subcommand_command = "lain"
            lain_comps = [item.text for item in app.slash_completer.get_completions(Document("/lain "), None)]
            assert lain_comps == ["stats"]
        runner.close()

    asyncio.run(run())


def test_repository_reads_only_workspace_source(tmp_path):
    from agent.companion.repository import Repository

    root = tmp_path / "repo"
    root.mkdir()
    (root / "code.py").write_text("import widget\nwidget.load()\n")
    private = root / "private"
    private.mkdir()
    (private / "state.json").write_text("excluded")
    (root / ".env").write_text("excluded")
    outside = tmp_path / "outside.py"
    outside.write_text("excluded")
    (root / "alias.py").symlink_to(outside)
    (root / "linked").symlink_to(tmp_path, target_is_directory=True)
    os.link(outside, root / "hard.py")
    os.mkfifo(root / "pipe.py")

    repo = Repository(root, [private])
    assert repo.read("code.py", 2) == "code.py:2 widget.load()"
    assert "code.py:1 import widget" in repo.search("widget")
    for path in ("../outside.py", str(outside), "alias.py", "linked/outside.py", "hard.py",
                 "private/state.json", ".env", "pipe.py"):
        assert repo.read(path) == "File unavailable."
    assert repo.search("excluded").startswith("No match")


def test_chat_receives_session_evidence_without_waiting_for_observer_threshold(tmp_path, monkeypatch):
    from agent.companion.panel import ChatRows

    async def run():
        session = ["one"]
        c = companion(tmp_path, lambda: session[0])
        c.execute_environment = lambda: "环境信息\nos=Ubuntu 24.04 runtime=WSL2"
        release = tmp_path / "finish-reply"
        clock = [100.0]
        monkeypatch.setattr("agent.companion.controller.monotonic", lambda: clock[0])
        code = """
import json, sys, time
from pathlib import Path
print('{"status":"ready"}', flush=True)
r = json.loads(input())
q = r['snapshot']
assert q['question'] == '为什么execute工具出错多'
assert q['execute_environment'].splitlines() == ['环境信息', 'os=Ubuntu 24.04 runtime=WSL2']
assert q['recent_errors'] == [['execute', 'command not found']]
assert len(q['tool_evidence']) == 1
assert q['tool_evidence'][0]['name'] == 'execute'
assert q['tool_evidence'][0]['error_category'] == 'dependency'
assert q['tool_evidence'][0]['tool_call_id'] == 'a'
identity = {k: r[k] for k in ('session', 'seq', 'token')}
print(json.dumps(dict(**identity, partial='这次是')), flush=True)
while not Path(sys.argv[1]).exists(): time.sleep(.01)
print(json.dumps(dict(**identity, message='这次是命令找不到。', status='ok')), flush=True)
"""
        async def launch(*args):
            return await asyncio.create_subprocess_exec(sys.executable, "-c", code, str(release),
                                                        stdin=asyncio.subprocess.PIPE,
                                                        stdout=asyncio.subprocess.PIPE)
        monkeypatch.setattr("agent.companion.controller.start_worker", launch)
        c.event(RunEvent("tool_started", tool_call_id="a", name="execute"), "fixed model")
        c.event(RunEvent("tool_completed", tool_call_id="a", is_error=True, content="command not found",
                         artifact={"exit_code": 127}), "fixed model")
        c.ask("为什么execute工具出错多")
        rows = ChatRows(c)

        def rendered():
            return "\n".join("".join(text for _, text in line) for line in rows.visible_lines(45, 10))

        for dots in ("·", "··", "···", "·"):
            assert rendered().splitlines()[-1] == f"玲音 {dots}"
            clock[0] += 0.26
        task = asyncio.create_task(c.worker_session())
        try:
            async with asyncio.timeout(5):
                while c.reply_stamp is None:
                    await asyncio.sleep(.01)
                stamp = c.reply_stamp
                assert f"玲音 · {stamp[:5]}" in rendered()
                assert "这次是" in rendered()
                assert c.reply_refresh is None
                assert all(role != "Lain" for _, role, _ in c.logs)
                release.touch()
                await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        assert any((role, msg) == ("You", "为什么execute工具出错多") for _, role, msg in c.logs)
        assert [(time, msg) for time, role, msg in c.logs if role == "Lain"] == [(stamp, "这次是命令找不到。")]
        assert c.chat_preview() is None
        session[0] = "two"
        c.sync_session()
        assert not (c.logs or c.errors or c.question)
    asyncio.run(run())


def test_source_filters_credential_files_and_redacts_literals(tmp_path):
    from agent.companion.repository import Repository
    from agent.redaction import SecretRef

    repo = Repository(tmp_path, secrets=(SecretRef("FIXTURE", "fixture-sensitive-value"),))
    for name in ("auth.py", "tokenizer.py", "config.py", "authorization.py", "password_policy.py"):
        (tmp_path / name).write_text("token = generate_token()\npassword = request.headers.get('Password')\n")
        result = repo.read(name)
        assert "token = generate_token()" in result
        assert "request.headers.get('Password')" in result
    for name, content in (
        ("credentials.json", '{"value":"private"}'),
        ("key_fixture.py", "-----BEGIN PRIVATE KEY-----\nfixture\n-----END PRIVATE KEY-----"),
    ):
        (tmp_path / name).write_text(content)
        assert repo.read(name) == "File unavailable."

    source = tmp_path / "example.py"
    source.write_text("import client\napi_key = 'private-value'\nprint('fixture-sensitive-value')\nclient.connect()")
    result = repo.read(source.name)
    assert "example.py:4 client.connect()" in result
    assert "$FIXTURE" in result
    assert "fixture-sensitive-value" not in result
    # Unknown assignment literals are not regex-covered.
    assert "private-value" in result
    assert "example.py:4" in repo.search("client.connect()")
    (tmp_path / "pem_parser.py").write_text('HEADER = "-----BEGIN PRIVATE KEY-----"\nparse_header(HEADER)')
    assert "pem_parser.py:2 parse_header(HEADER)" in repo.read("pem_parser.py")


def test_quiet_activity_does_not_request_model(tmp_path, monkeypatch):
    async def run():
        c = companion(tmp_path, lambda:"s")
        def launch(*_):
            return asyncio.create_subprocess_exec(sys.executable,"-c",
                "import sys;print('{\u0022status\u0022:\u0022ready\u0022}',flush=True);"
                "sys.stdin.readline();sys.exit(2)", stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE)
        monkeypatch.setattr("agent.companion.controller.start_worker",launch)
        task = asyncio.create_task(c.worker_session())
        while not c.worker_ready:
            await asyncio.sleep(.01)
        for i in range(5):
            c.event(RunEvent("tool_started",name="read",tool_call_id=str(i)),"m")
            c.event(RunEvent("tool_completed",tool_call_id=str(i)),"m")
        c.timeline.sample("services", ["service"], c.turn)
        c.timeline.sample("resources", [1,None,2,3], c.turn)
        await c.save_statistics()
        assert not c.timeline.queue and c.request_version == 0 and not task.done()
        task.cancel()
        await asyncio.gather(task,return_exceptions=True)
    asyncio.run(run())


def test_missing_key_keeps_local_evidence_and_chart(tmp_path, monkeypatch):
    from agent.companion.chart import ActivityHeatmap

    async def run():
        monkeypatch.delenv("COMPANION_DEEPSEEK_API_KEY", raising=False)
        c = companion(tmp_path, lambda:"one")
        assert await c.worker_session() == "no key"
        c.event(RunEvent("tool_started", name="read", tool_call_id="id"),"fixed model")
        c.event(RunEvent("tool_completed", tool_call_id="id", is_error=True),"fixed model")
        rendered = str(ActivityHeatmap(c).draw(46, 9))
        assert "1 call · 0% success" in rendered
        assert "0 success · 1 failed" not in rendered
        assert c.request_version == 0
        await c.finish()
    asyncio.run(run())


def test_old_worker_cannot_read_new_session(tmp_path, monkeypatch):
    async def run():
        session = ["old"]
        c = companion(tmp_path, lambda:session[0])
        release = tmp_path/"release"
        code = """
import json,sys,time
from pathlib import Path
p=Path(sys.argv[1])
print(json.dumps({'status':'ready'}),flush=True)
r=json.loads(input())
identity={k:r[k] for k in ('session','seq','token')}
p.with_suffix('.waiting').touch()
while not p.exists(): time.sleep(.01)
print(json.dumps(dict(**identity,query='turns',args={})),flush=True)
p.with_suffix('.result').write_text(json.loads(input())['data'])
print(json.dumps(dict(**identity,status='ok',message='old answer')),flush=True)
"""
        async def launch(*args):
            return await asyncio.create_subprocess_exec(sys.executable,"-c",code,str(release),
                                                       stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE)
        monkeypatch.setattr("agent.companion.controller.start_worker",launch)
        c.ask("review")
        task=asyncio.create_task(c.worker_session())
        async with asyncio.timeout(6):
            while not release.with_suffix(".waiting").exists():
                await asyncio.sleep(.01)
            session[0]="new"
            c.sync_session()
            release.touch()
            await task
        assert not release.with_suffix(".result").exists()
        assert not any(msg=="old answer" for _,_,msg in c.logs)
    asyncio.run(run())


def test_inspector_live_completion_cache_and_session_boundary(tmp_path):
    import json

    from agent.companion.session_inspector import build_session_inspector
    from agent.sessions.contracts import TranscriptBlock

    async def run():
        session = ["one"]
        c = companion(tmp_path, lambda: session[0])
        checkpoint = []
        c.inspect_session = build_session_inspector(
            load_blocks=lambda sid, budget: list(checkpoint) if sid == "one" else [],
            companion_provider=lambda: c,
        )

        async def query(**args):
            return json.loads(await c.host_query("inspect_current_session", args))

        c.event(RunEvent("run_started", run_id="run", turn_id="turn"), "model")
        c.event(RunEvent("tool_started", tool_call_id="a", name="execute", message_id="message",
                         arguments={"command": "pytest -q", "api_key": "opaque-private-value"}), "model")
        assert (await query())["tools"][0]["status"] == "running"
        c.event(RunEvent("tool_completed", tool_call_id="a", content="AssertionError: failed",
                         artifact={"exit_code": 1}, is_error=True), "model")
        detail = dict(view="tool_detail", tool_call_id="a")
        result = await query(**detail)
        assert result["arguments"]["command"] == "pytest -q"
        # Unknown argument values are not regex-covered; only configured secrets become $name.
        assert result["arguments"]["api_key"] == "opaque-private-value"
        assert result["result"]["error_category"] == "assertion"
        assert result["result"]["output_excerpt"] == "AssertionError: failed"
        checkpoint.append(TranscriptBlock(kind="tool", tool_call_id="a", name="execute",
                                          message_id="message", status="error"))
        assert len((await query())["tools"]) == 1

        for i in range(130):
            c.event(RunEvent("tool_started", tool_call_id=str(i), name="read_file"), "model")
            c.event(RunEvent("tool_completed", tool_call_id=str(i), content=f"output {i}"), "model")
        assert len(c.call_cache) == 128
        assert not (await query(**detail))["result"]["output_excerpt"]
        old_request = c.inspect_session(**detail)
        session[0] = "two"
        c.sync_session()
        assert old_request()["error"]["code"] == "request_expired"
        assert (await query(**detail))["error"]["code"] == "tool_call_not_found"
        assert not c.call_cache

    asyncio.run(run())


def test_host_query_timeout_stops_the_reader_and_next_query_works(tmp_path):
    from threading import Event
    from time import sleep

    from agent.companion.config import CompanionConfig

    async def run():
        c = companion(tmp_path, lambda: "session")
        c.config = CompanionConfig(rpc_timeout_seconds=.06)
        finished = Event()

        def slow(budget):
            try:
                while True:
                    budget.check()
                    sleep(.005)
            finally:
                finished.set()

        c.inspect_session = lambda **args: slow
        response = json.loads(await c.host_query("inspect_current_session", {}))
        assert response["error"]["code"] == "tool_timeout"
        assert await asyncio.to_thread(finished.wait, .5)
        c.inspect_session = lambda **args: lambda budget: {"tools": [], "truncated": False}
        assert json.loads(await c.host_query("inspect_current_session", {}))["tools"] == []

    asyncio.run(run())


def test_worker_ipc_recovers_after_tool_and_model_timeouts():
    from agent.companion.config import CompanionConfig
    from agent.companion.worker import serve
    from httpx import ReadTimeout

    async def run():
        reader = asyncio.StreamReader()
        outputs = asyncio.Queue()
        queries = []

        def build_chat(query):
            async def chat(snapshot, *, on_chunk):
                if snapshot["question"] == "model timeout":
                    raise ReadTimeout("private API detail")
                result = await query("turns")
                queries.append(json.loads(result))
                if snapshot["question"] == "tool timeout":
                    return {"message": "Tool timed out"}
                return {"message": "Recovered"}

            return chat

        task = asyncio.create_task(serve(
            reader, outputs.put_nowait, build_chat=build_chat,
            config=CompanionConfig(rpc_timeout_seconds=.06, question_timeout_seconds=1),
        ))

        def feed(packet):
            reader.feed_data(json.dumps(packet).encode() + b"\n")

        def request(seq, question):
            identity = dict(session="session", seq=seq, token=str(seq))
            feed(dict(**identity, snapshot={"question": question}))
            return identity

        async with asyncio.timeout(3):
            assert (await outputs.get())["status"] == "ready"
            first = request(1, "tool timeout")
            first_query = await outputs.get()
            assert (await outputs.get())["message"] == "Tool timed out"
            assert queries[0]["error"]["code"] == "tool_timeout"
            request(2, "model timeout")
            error = await outputs.get()
            assert error["status"] == "model_timeout"
            assert "private API detail" not in json.dumps(error)
            identity = request(3, "recover")
            query = await outputs.get()
            feed(dict(**first, query_id=first_query["query_id"], data="late"))
            feed(dict(**identity, query_id=query["query_id"], data='{"records": []}'))
            assert (await outputs.get())["message"] == "Recovered"
            assert queries[-1]["records"] == []
            reader.feed_eof()
            await task

    asyncio.run(run())


def test_inspector_reads_real_restored_checkpoint(tmp_path):
    from agent.sessions.store import SessionStore

    async def run():
        store = SessionStore(tmp_path / "sessions.sqlite3")
        model = scripted_model([AIMessage(content="checkpoint answer")])
        runner = AgentRunner(model=model, backend=StateBackend(), session_store=store)
        try:
            runner.invoke("checkpoint question")
            with create_pipe_input() as pipe:
                app = CliApplication(runner, config_dir=tmp_path, input=pipe, output=DummyOutput())
                result = json.loads(await app.companion.host_query(
                    "inspect_current_session", {"view": "recent_messages"},
                ))
            assert not result.get("checkpoint_unavailable")
            assert [(row["role"], row["content"]) for row in result["messages"]] == [
                ("user", "checkpoint question"), ("assistant", "checkpoint answer"),
            ]
        finally:
            runner.close()
            store.close()

    asyncio.run(run())


def test_source_reader_paginates_and_search_reports_partial_scan(tmp_path, monkeypatch):
    from agent.companion import repository

    path = tmp_path / "example.py"
    path.write_text("".join(f"line_{number}\n" for number in range(1, 63)))
    (tmp_path / "other.py").write_text("other content")
    repo = repository.Repository(tmp_path)
    result = repo.read(path.name, start=2, limit=50)
    assert f"{path.name}:51 line_51" in result
    assert "Continue with start=52" in result
    directory = tmp_path / "src"
    directory.mkdir()
    (directory / "auth.py").write_text("def authenticate(): pass")
    (tmp_path / "other.py").write_text("def authenticate(): pass")
    found = repo.search("authenticate", directory="src")
    assert "src/auth.py:1" in found and "other.py" not in found
    assert repo.search("auth", directory="src", paths_only=True) == "src/auth.py"
    assert repo.search("authenticate", directory="../src") == "Search directory unavailable."
    monkeypatch.setattr(repository, "SEARCH_SECONDS", 0)
    assert "Scan incomplete: time budget" in repo.search("absent")


def test_evidence_filters_failure_changes_and_checks_retry_arguments(tmp_path):
    async def run():
        c = companion(tmp_path, lambda: "session")
        c.event(RunEvent("run_started", run_id="r", turn_id="t"), "model")
        attempts = (
            ("a", "python -m pytest", "No module named pytest", 1),
            ("b", "python -m pytest", "No module named pytest", 1),
            ("c", "pytest -q", "AssertionError: assertion failed", 1),
            ("d", "pytest -q", "2 passed", 0),
        )
        for call_id, command, output, code in attempts:
            c.event(RunEvent("tool_started", tool_call_id=call_id, name="execute",
                             arguments={"command": command}), "model")
            c.event(RunEvent("tool_completed", tool_call_id=call_id, content=output,
                             artifact={"exit_code": code}), "model")
        c.event(RunEvent("tool_started", tool_call_id="read", name="read_file"), "model")
        c.event(RunEvent("tool_completed", tool_call_id="read", content="other tool"), "model")
        options = dict(tool_name="execute", turn_id="t")
        failures = json.loads(await c.host_query("failures", {**options, "limit": 2}))
        assert failures["truncated"]
        assert [row["tool_call_id"] for row in failures["records"]] == ["b", "c"]
        assert failures["records"][-1]["previous_error_category"] == "dependency"
        assert failures["records"][-1]["error_category"] == "assertion"
        sequence = json.loads(await c.host_query("sequence", options))
        assert [row["status"] for row in sequence["records"]] == ["failed"] * 3 + ["success"]
        retries = json.loads(await c.host_query("retries", options))["records"]
        assert [(row["previous"], row["call"], row["outcome"]) for row in retries] == [
            ("a", "b", "failed"), ("c", "d", "success"),
        ]
        await c.save_statistics()
        timeline = json.loads(await c.host_query("timeline", {**options, "limit": 2}))
        assert timeline["truncated"]
        assert [data["tool_call_id"] for _, _, data in timeline["records"]] == ["d", "c"]

    asyncio.run(run())



def test_chat_history_uses_dialogue_budget_and_allows_long_questions(tmp_path):
    c = companion(tmp_path, lambda: "session")
    c.log("Earlier question", "You")
    c.log("earlier reply " * 50, "Lain")
    for _ in range(10):
        c.log("Connection status", "Status")
    question = "Compare these traces:\n" + "x" * 1800
    assert c.ask(question) == "已发给玲音。"
    assert c.question == question
    assert c.logs[-1][2] == question
    assert c.chat_history(question) == [("You", "Earlier question"), ("Lain", "earlier reply " * 50)]


def test_worker_environment_uses_only_injected_key(tmp_path, monkeypatch):
    from agent.companion.config import CompanionConfig
    from agent.companion.controller import start_worker

    monkeypatch.setenv("DEEPSEEK_API_KEY", "host-key")
    monkeypatch.setenv("COMPANION_DEEPSEEK_API_KEY", "legacy")
    monkeypatch.setenv("UNRELATED_CREDENTIAL", "private")
    captured = []

    async def spawn(*args, **kwargs):
        captured.append(kwargs["env"])

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    asyncio.run(start_worker(tmp_path, CompanionConfig(), "from-config"))
    asyncio.run(start_worker(tmp_path, CompanionConfig()))
    assert captured[0]["DEEPSEEK_API_KEY"] == "from-config"
    assert "DEEPSEEK_API_KEY" not in captured[1]
    assert all(set(env) <= {"HOME", "PATH", "LANG", "DEEPSEEK_API_KEY"} for env in captured)


def test_service_status_preserves_ports_and_hides_stale_ssh_data(tmp_path):
    from prompt_toolkit.utils import get_cwidth
    from agent.companion.panel import ServiceRows

    c = companion(tmp_path, lambda: "test")
    rows = ServiceRows(c)
    c.telemetry_connected = True
    c.watches = ("后端服务" * 10,)
    assert rows.desired_height() == 1
    waiting = "".join(text for _, text in rows.draw(30, 1)[0])
    assert "Waiting" in waiting and get_cwidth(waiting) <= 30
    c.services = (Service(101, "1", 101, "开发服务" * 10, False, (8000,), target="ssh:dev",
                          forwarded_ports=((18000, 8000),)),)
    assert rows.desired_height() == 2
    service = "".join(text for _, text in rows.draw(30, 2)[1])
    assert ":8000→18000" in service and get_cwidth(service) <= 30
    c.telemetry_connected = False
    assert rows.desired_height() == 1
    offline = rows.draw(30, 2)
    assert len(offline) == 1 and offline[0][-1][1] == "SSH disconnected"
    assert rows._row_keys == [None]


@pytest.mark.parametrize("columns,rows", [(120, 32), (160, 40), (180, 48)])
def test_busy_companion_keeps_git_state_and_input_visible(columns, rows):
    from agent.cli.gitinfo import GitSummary

    async def run():
        runner = AgentRunner(model=scripted_model([]), backend=StateBackend())
        output = DummyOutput()
        output.get_size = lambda: Size(rows=rows, columns=columns)
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=output)
            app._git_summary = GitSummary(branch="feature/窗口调整" * 12, changed=27, available=True)
            app.companion.services = tuple(Service(i, "1", i, "服务", False, (8000+i,)) for i in range(16))
            for item in app.companion.services[:2]:
                app.companion.toggle_expand(item.key)
            for i in range(45):
                name = ("read", "write", "edit", "execute")[i % 4]
                app.companion.event(RunEvent("tool_started", tool_call_id=str(i), name=name), "model")
                app.companion.event(RunEvent("tool_completed", tool_call_id=str(i), is_error=i == 0), "model")
            paint(app)
            screen = app.application.renderer._last_screen
            side = ["".join(screen.data_buffer[y][x].char for x in range(app._width()+1, columns))
                    for y in range(rows)]
            assert any(row.strip().endswith("27 changed") for row in side)
            assert any("× 1 failed" in row for row in side)
            assert any("16 running" in row for row in side)
            assert any("Talk To Companion" in row for row in side)
            assert all(row.startswith("  ") and row.endswith("  ") for row in side[2:])
            positions = screen.visible_windows_to_write_positions
            assert any(window.content is app.lain_editor for window in positions)
            assert app._companion_panel.service_rows._max_scroll > 0
        runner.close()

    asyncio.run(run())


def test_service_scroll_only_formats_visible_rows(tmp_path, monkeypatch):
    from agent.companion.panel import ServiceRows

    c = companion(tmp_path, lambda: "test")
    c.services = tuple(Service(i, "1", i, f"job{i}", False, ()) for i in range(100))
    c.toggle_expand(c.services[0].key)
    control = ServiceRows(c)
    formatted = []
    original = control._compact_row

    def measure(item, width, palette):
        formatted.append(item.name)
        return original(item, width, palette)

    monkeypatch.setattr(control, "_compact_row", measure)
    control._scroll = 3
    visible = control.draw(44, 4)
    assert len(visible) == 4 and control._max_scroll == 100
    assert formatted == ["job1", "job2"]
    assert control._row_keys == [None, *(row.key for row in c.services[:3])]
    control._scroll = 999
    control.draw(44, 4)
    assert formatted[-3:] == ["job97", "job98", "job99"]
    assert control._row_keys == [None, *(row.key for row in c.services[-3:])]
