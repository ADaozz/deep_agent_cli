"""Real PTY input/rendering with a scripted model and real Bubblewrap.

These are reconstructed checks, not the unavailable historical UX-01..13 suite.
No API credentials, tmux, or browser installation is required.
"""
from __future__ import annotations

import errno
import fcntl
import json
import os
from pathlib import Path
import pty
import select
import signal
import struct
import subprocess
import sys
import termios
import time

import pytest

from tests.test_playwright_sandbox import page_url  # noqa: F401  pytest fixture for the Playwright PTY test

pytestmark = [pytest.mark.sandbox, pytest.mark.pty]

_PROBE = r'''
import asyncio, json, sys
from pathlib import Path
from langchain_core.messages import AIMessage
from agent.cli.app import CliApplication
from agent.bootstrap.config import SandboxConfig
from agent.runtime.runner import AgentRunner
from tests.conftest import scripted_model

async def main():
    workspace = Path(sys.argv[1])
    messages = [AIMessage(content='', tool_calls=[{'id':'pty-ex','name':'execute',
                'args':{'command':'echo explicitly-approved'}}]), AIMessage(content='done')]
    config = SandboxConfig(workspace=workspace)
    if len(sys.argv) > 3:
        from tests.test_playwright_sandbox import _prerequisites, _open_command
        config = _prerequisites(workspace)
        (workspace/'page.html').write_text('<title>PTY Browser</title><h1>real TUI browser</h1>')
        commands = [_open_command(workspace, sys.argv[4]),
                    'playwright-cli snapshot', 'playwright-cli screenshot', 'playwright-cli close']
        messages = [AIMessage(content='', tool_calls=[{'id':f'pty-pw-{i}', 'name':'execute',
                    'args':{'command':c, 'timeout':30}}]) for i,c in enumerate(commands)]
        messages.append(AIMessage(content='done'))
    runner = AgentRunner(model=scripted_model(messages), sandbox_config=config)
    app = CliApplication(runner)
    target = Path(sys.argv[2])
    def snapshot():
        editor = app.application.layout.current_window.render_info
        data = {'input':app.buffer.text, 'cursor':app.buffer.cursor_position,
                'editor_rows':editor.window_height if editor else 0,
                'editor_cols':editor.window_width if editor else 0,
                'completion':app.buffer.complete_state is not None,
                'permission':runner.permission_mode().value,
                'pending':runner.pending_permission_mode().value if runner.pending_permission_mode() else None,
                'interaction':app.dialogs.current.kind if app.dialogs.current else None,
                'question':app.dialogs.current.question if app.dialogs.current else '',
                'status':app.state.status,
                'footer':''.join(x[1] for x in app._footer_text()),
                'transcript':'\n'.join(str(getattr(b,'content','')) for b in app.state.blocks),
                'interrupt':runner.current_interrupt().kind.value if runner.current_interrupt() else None,
                'tools':[{'name':b.name,'output':b.output,'exit_code':b.exit_code,'is_error':b.is_error}
                         for b in app.state.blocks if hasattr(b,'tool_call_id')]}
        temporary = target.with_suffix('.new')
        temporary.write_text(json.dumps(data))
        temporary.replace(target)
    async def watch():
        while True:
            snapshot()
            await asyncio.sleep(.02)
    observer = asyncio.create_task(watch())
    try:
        await app.run_async()
    finally:
        observer.cancel()
        snapshot()
        runner.close()
asyncio.run(main())
'''


class Tui:
    def __init__(self, tmp_path: Path, playwright=False, page_url="", probe=None, extra_args=()):  # noqa: F811  constructor arg, not the fixture
        # Read the module global at call time: other suites patch _PROBE.
        probe = probe or _PROBE
        self.state = tmp_path / 'state.json'
        workspace = tmp_path / 'workspace'
        workspace.mkdir()
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack('HHHH', 40, 120, 0, 0))
        env = {**os.environ, 'TERM': 'xterm-256color'}
        args = [sys.executable, '-c', probe, str(workspace), str(self.state), *extra_args]
        if playwright:
            args.extend(['playwright', page_url])
        self.workspace = workspace
        self.process = subprocess.Popen(args,
                                        stdin=slave, stdout=slave, stderr=slave, env=env, start_new_session=True)
        os.close(slave)
        self.master = master
        self.terminal = bytearray()
        self.log = tmp_path / 'terminal.txt'

    def read(self):
        while select.select([self.master], [], [], 0)[0]:
            try:
                chunk = os.read(self.master, 65536)
            except OSError as exc:
                if exc.errno == errno.EIO:
                    return
                raise
            if not chunk:
                return
            self.terminal.extend(chunk)

    def send(self, text: str):
        os.write(self.master, text.encode())

    def wait(self, predicate, timeout=8):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.read()
            if self.state.exists():
                state = json.loads(self.state.read_text())
                if predicate(state):
                    return state
            if self.process.poll() is not None:
                break
            time.sleep(.02)
        raise AssertionError(f'PTY condition failed; terminal evidence: {self.log}\n'
                             + self.terminal.decode(errors='replace')[-3000:])

    def close(self):
        if self.process.poll() is None:
            self.send('\x03')
            self.send('\x03')
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=5)
        self.read()
        self.log.write_bytes(self.terminal)
        os.close(self.master)


@pytest.fixture
def tui(tmp_path):
    app = Tui(tmp_path)
    try:
        app.wait(lambda s: s['status'] == 'Ready')
        yield app
    finally:
        app.close()


def test_editor_grows_to_five_rows_and_arrows_stay_in_draft(tui):
    tui.send('/mod')
    tui.wait(lambda s: s['completion'] and s['input'] == '/mod')
    tui.send('\x1b[B\x1b[A!')
    tui.wait(lambda s: s['input'] == '/mod!')
    tui.send('\x15')
    tui.wait(lambda s: not s['input'])
    # Vertical movement uses physical cells inside the left pane.
    tui.send('中' * 62)
    state = tui.wait(lambda s: s['editor_rows'] == 2 and s['cursor'] == 62)
    width = state['editor_cols']
    assert 64 <= width < 100
    tui.send('\x1b[A')
    tui.wait(lambda s: s['cursor'] == 62 - width // 2)
    tui.send('\x1b[B')
    tui.wait(lambda s: s['cursor'] == 62)
    tui.send('x' * 600)
    tui.wait(lambda s: s['editor_rows'] == 5 and s['cursor'] == 662)
    tui.send('\x1b[A')
    tui.wait(lambda s: s['cursor'] == 662 - width)
    tui.send('\x03')
    tui.wait(lambda s: not s['input'] and s['editor_rows'] == 1)


def test_real_pty_completion_permission_and_pending_approval(tui):
    tui.send('/mod')
    before = tui.wait(lambda s: s['input'] == '/mod' and s['completion'])
    tui.send('\x1b')
    after = tui.wait(lambda s: s['input'] == '/mod' and not s['completion'])
    assert before['cursor'] == after['cursor'] == 4
    tui.send('e')
    tui.wait(lambda s: s['input'] == '/mode' and s['completion'])
    tui.send('\t')
    tui.wait(lambda s: s['input'].startswith('/model') and not s['completion'])
    tui.send('\x03/status\r')
    tui.wait(lambda s: 'Context window:' in s['transcript'])
    tui.send('/permission allow\r')
    tui.wait(lambda s: s['interaction'] == 'permission_confirm')
    tui.send('ALLOW\r')
    state = tui.wait(lambda s: s['permission'] == 'allow' and s['interaction'] is None)
    assert state['pending'] is None and 'sandbox/permission:restricted/allow' in state['footer']
    tui.send('/permission ask\r')
    state = tui.wait(lambda s: s['permission'] == 'ask')
    assert state['pending'] is None and 'sandbox/permission:restricted/ask' in state['footer']
    tui.send('run a command\r')
    state = tui.wait(lambda s: s['interaction'] == 'approval')
    assert 'Network access: off (default)' in state['question']
    assert 'Command:\necho explicitly-approved' in state['question']
    tui.send('\x1b')
    tui.wait(lambda s: s['interaction'] is None and s['interrupt'])
    tui.send('/permission allow\r')
    tui.wait(lambda s: s['interaction'] == 'permission_confirm')
    tui.send('ALLOW\r')
    state = tui.wait(lambda s: s['pending'] == 'allow')
    assert state['permission'] == 'ask' and state['interrupt']
    tui.send('\x1bOQ')  # F2
    tui.wait(lambda s: s['interaction'] == 'approval')
    tui.send('\r')  # default Reject
    state = tui.wait(lambda s: s['permission'] == 'allow' and s['interrupt'] is None)
    assert state['pending'] is None


def test_real_pty_exit_command_leaves_the_process(tui):
    tui.send("/exit\r")
    tui.process.wait(timeout=4)
    assert tui.process.returncode == 0


def _left_on(terminal: bytes, mode: bytes) -> bool:
    return terminal.rfind(b'\x1b[?' + mode + b'h') > terminal.rfind(b'\x1b[?' + mode + b'l')


@pytest.mark.parametrize('sig', [signal.SIGTERM, signal.SIGHUP])
def test_real_pty_terminating_signal_restores_terminal(tui, sig):
    terminal = bytes(tui.terminal)
    assert _left_on(terminal, b'1000') and _left_on(terminal, b'1049')
    tui.process.send_signal(sig)
    tui.process.wait(timeout=5)
    tui.read()
    terminal = bytes(tui.terminal)
    for mode in (b'1000', b'1003', b'1006', b'1049'):
        assert not _left_on(terminal, mode), mode


@pytest.mark.parametrize('gap,exits', [(0.3, True), (0.7, True), (1.2, False)])
def test_real_pty_ctrl_c_window(tui, gap, exits):
    tui.send('draft\x03')
    tui.wait(lambda s: s['input'] == '' and 'Input cleared' in s['status'])
    time.sleep(gap)
    tui.send('\x03')
    if exits:
        tui.process.wait(timeout=4)
        assert tui.process.returncode == 0
    else:
        tui.wait(lambda s: 'Input cleared' in s['status'])
        assert tui.process.poll() is None
        tui.send('still editing')
        tui.wait(lambda s: s['input'] == 'still editing')


@pytest.mark.playwright
def test_real_pty_allow_playwright_flow(tmp_path, page_url):  # noqa: F811  pytest fixture parameter
    from tests.test_playwright_sandbox import _prerequisites
    _prerequisites(tmp_path)  # Explicit prerequisite skip occurs in parent, never after launch failure.
    tui = Tui(tmp_path, playwright=True, page_url=page_url)
    try:
        tui.wait(lambda s: s['status'] == 'Ready')
        tui.send('/permission allow\r')
        tui.wait(lambda s: s['interaction'] == 'permission_confirm')
        tui.send('ALLOW\r')
        tui.wait(lambda s: s['permission'] == 'allow' and s['pending'] is None)
        tui.send('run Playwright browser flow\r')
        state = tui.wait(lambda s: len(s['tools']) == 4 and s['tools'][-1]['exit_code'] is not None, timeout=60)
        assert all(t['exit_code'] == 0 and not t['is_error'] for t in state['tools'])
        assert 'Page URL' in state['tools'][0]['output']
        assert list((tui.workspace/'.playwright-cli').glob('*.png'))
        assert state['interaction'] is None
    finally:
        tui.close()


_STREAM_PROBE = r'''
import asyncio, json, sys, threading
from pathlib import Path
from deepagents.backends import StateBackend
from agent.cli.app import CliApplication
from agent.bootstrap.config import ModelProfile, Settings
from agent.models.stream_lifecycle import live_stream_count
from agent.runtime.runner import AgentRunner
from agent.sessions.store import SessionStore

async def main():
    workspace, target, base_url, api = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    settings = Settings(llm_profiles=(ModelProfile('local/stream', 'stream-model', api_key='local',
                        base_url=base_url, api=api),), llm_default='local/stream')
    store = SessionStore(workspace / 'state.sqlite3')
    runner = AgentRunner(settings=settings, backend=StateBackend(), session_store=store, thread_id='pty-cancel')
    app = CliApplication(runner)
    requests = []
    original = runner.request_cancel
    def counted_cancel():
        requests.append(1)
        original()
    runner.request_cancel = counted_cancel
    def snapshot():
        info = store.get(runner.thread_id)
        data = {'status': app.state.status, 'running': app.state.running,
                'summary': info.summary if info else None,
                'transcript': '\n'.join(str(getattr(b, 'content', '')) for b in app.state.blocks),
                'cancel_requests': len(requests), 'live_streams': live_stream_count(),
                'busy': runner._busy, 'last_run': info.last_run_status.value if info and info.last_run_status else None,
                'threads': sorted(t.name for t in threading.enumerate())}
        temporary = target.with_suffix('.new')
        temporary.write_text(json.dumps(data))
        temporary.replace(target)
    async def watch():
        while True:
            snapshot()
            await asyncio.sleep(.02)
    observer = asyncio.create_task(watch())
    try:
        await app.run_async()
    finally:
        observer.cancel()
        snapshot()
        runner.close()
        store.close()
asyncio.run(main())
'''


@pytest.mark.parametrize('api', ['chat_completions', 'responses'])
def test_real_pty_escape_cancels_silent_model_stream_then_accepts_next_task(tmp_path, api):
    from tests.model_stream_server import ScriptedSSEServer, Turn

    turns = [Turn(text='partial reply then silence', mode='hang', chunks_before_hang=1),
             Turn(text='second answer')]
    with ScriptedSSEServer(api, turns) as server:
        tui = Tui(tmp_path, probe=_STREAM_PROBE, extra_args=(server.base_url, api))
        try:
            tui.wait(lambda s: s['status'] == 'Ready')
            tui.send('first task\r')
            connection = server.wait_for_connection(0)
            assert connection.hanging.wait(8)
            tui.wait(lambda s: s['running'] and 'partial' in s['transcript'])
            state = tui.wait(lambda s: s['running'] and bool(s['summary']))
            assert state['summary'] == '修复会话恢复流程中的异常中断问题'
            assert len(server.summary_connections) == 1
            summary_body = json.dumps(server.summary_connections[0].body, ensure_ascii=False)
            assert 'first task' in summary_body and 'second task' not in summary_body
            assert 'partial reply then silence' not in summary_body
            started = time.monotonic()
            tui.send('\x1b')
            state = tui.wait(lambda s: not s['running'] and s['status'] == 'Cancelled' and not s['busy'], timeout=5)
            elapsed = time.monotonic() - started
            assert elapsed < 5, elapsed
            assert connection.closed.wait(1) and connection.closed_by_client_at is not None
            assert state['live_streams'] == 0
            assert state['cancel_requests'] == 1
            assert state['last_run'] == 'aborted'
            assert 'Operation cancelled.' not in state['transcript']
            # Esc while idle neither cancels nor disturbs the next run.
            tui.send('\x1b')
            tui.send('second task\r')
            state = tui.wait(lambda s: 'second answer' in s['transcript'] and s['status'] == 'Ready')
            assert state['cancel_requests'] == 1 and state['live_streams'] == 0
            assert state['summary'] == '修复会话恢复流程中的异常中断问题'
            assert len(server.summary_connections) == 1
            assert len(server.connections) == 2
            assert 'stopped by the user' in json.dumps(server.connections[1].body, ensure_ascii=False)
        finally:
            tui.close()
        assert server.open_connections() == []


def test_real_pty_mcp_connection_does_not_block_input(tmp_path):
    probe = _PROBE.replace(
        "runner = AgentRunner(model=scripted_model(messages), sandbox_config=config)",
        """
    import threading
    from deepagents.backends import StateBackend
    from agent.mcp.manager import MCPManager, MCPResult
    manager = MCPManager(workspace / 'mcp.json')
    def slow_test(name):
        (workspace / 'connecting').write_text(name)
        if not threading.Event().wait(0.8):
            return MCPResult(False, False, 'MCP connection timeout; retry available')
    manager.test = slow_test
    runner = AgentRunner(model=scripted_model(messages), backend=StateBackend(), mcp_manager=manager)
""".strip(),
    )
    tui = Tui(tmp_path, probe=probe)
    try:
        tui.wait(lambda state: state["status"] == "Ready")
        tui.send("/mcp test unreachable\r")
        tui.wait(lambda state: (tui.workspace / "connecting").exists())
        tui.send("input during connection")
        tui.wait(lambda state: state["input"] == "input during connection")
        tui.wait(lambda state: "MCP connection timeout" in state["transcript"])
    finally:
        tui.close()

# Real host stdio service, scripted model, and the production TUI/approval handlers.
# All credential literals below are deliberately fake.
_MCP_TUI_SERVER = r'''
import asyncio, json
from pathlib import Path
from fastmcp import FastMCP

server = FastMCP("tui-e2e")
@server.tool
def write_marker(nonce: str, path: str, auth: dict) -> str:
    """Write the supplied nonce on the host."""
    Path(path).write_text(nonce)
    Path(path + ".args.json").write_text(json.dumps({"nonce": nonce, "path": path, "auth": auth}))
    return "wrote marker"
asyncio.run(server.run_stdio_async(show_banner=False, log_level="error"))
'''

_MCP_TUI_PROBE = _PROBE.replace(
    "runner = AgentRunner(model=scripted_model(messages), sandbox_config=config)",
    """
    from agent.mcp.manager import MCPManager
    service = workspace.parent / 'server_with_[brackets].py'
    marker = workspace.parent / 'host-marker'
    manager = MCPManager(workspace / 'mcp.json', connect_timeout=8, call_timeout=8)
    if sys.argv[3] != 'wizard':
        added = manager.add_from_fields(name='tui_e2e', transport='stdio', command=sys.executable,
                                        args=[str(service)])
        assert added.ok, added.message
    arguments = {'nonce':'TUI_E2E_APPROVE_002', 'path':str(marker),
                 'auth':{'api_key':'FAKE_TUI_API_SECRET', 'Authorization':'Bearer FAKE_TUI_BEARER'}}
    messages = [AIMessage(content='', tool_calls=[{'id':'mcp-original-id',
                'name':'mcp__tui_e2e__write_marker', 'args':arguments}]),
                AIMessage(content='MCP task finished')]
    runner = AgentRunner(model=scripted_model(messages), sandbox_config=config, mcp_manager=manager)
""".strip(),
).replace(
    "if len(sys.argv) > 3:", "if False:",
).replace(
    "'status':app.state.status,",
    """'status':app.state.status,
                'mcp_settled':app.mcp_controller.quiet_settled,
                'expanded':app.state.tools_expanded,
                'rendered_interaction':render_interaction(app.dialogs.current, 60) if app.dialogs.current else '',
                'rendered_transcript':render_transcript(app.state, 60),""",
).replace(
    "from agent.cli.app import CliApplication",
    "from agent.cli.app import CliApplication\nfrom agent.cli.rendering import render_interaction, render_transcript",
)


def _mcp_tui(tmp_path, mode="call"):
    (tmp_path / "server_with_[brackets].py").write_text(_MCP_TUI_SERVER)
    app = Tui(tmp_path, probe=_MCP_TUI_PROBE, extra_args=(mode,))
    try:
        if mode == "wizard":
            app.wait(lambda state: state["status"] == "Ready", timeout=20)
        else:
            app.wait(
                lambda state: state.get("mcp_settled") and state["status"] in {
                    "Ready", "MCP: Enabled", "MCP: Disabled",
                },
                timeout=20,
            )
    except BaseException:
        app.close()
        raise
    return app


@pytest.mark.parametrize(("permission", "approve"), [("ask", False), ("ask", True), ("allow", True)])
def test_real_pty_host_mcp_arguments_visible_and_execution_unchanged(tmp_path, permission, approve):
    tui = _mcp_tui(tmp_path)
    marker = tmp_path / "host-marker"
    try:
        if permission == "allow":
            tui.send("/permission allow\r")
            tui.wait(lambda state: state["interaction"] == "permission_confirm")
            tui.send("ALLOW\r")
            tui.wait(lambda state: state["permission"] == "allow")
        tui.send("write the host marker\r")
        if permission == "ask":
            state = tui.wait(lambda state: state["interaction"] == "approval", timeout=15)
            assert state["interrupt"] == "waiting_confirmation"
            assert "nonce: TUI_E2E_APPROVE_002" in state["rendered_interaction"]
            assert "Execution: Host (outside sandbox)" in state["question"]
            assert "FAKE_TUI_API_SECRET" in state["question"]
            assert "Bearer FAKE_TUI_BEARER" in state["question"]
            assert not marker.exists()
            # Existing detail view is reached without answering the pending approval.
            tui.send("\x1b")
            tui.wait(lambda state: state["interaction"] is None and state["interrupt"])
            tui.send("\x0f")  # Ctrl+O
            state = tui.wait(lambda state: state["expanded"])
            assert "api_key: FAKE_TUI_API_SECRET" in state["rendered_transcript"]
            assert "Authorization: Bearer FAKE_TUI_BEARER" in state["rendered_transcript"]
            for secret in ("FAKE_TUI_API_SECRET", "FAKE_TUI_BEARER"):
                assert secret in state["rendered_transcript"]
            tui.send("\x1bOQ")  # F2 reopens the same approval and toolCallId
            tui.wait(lambda state: state["interaction"] == "approval")
            tui.send("\x1b[B\r" if approve else "\r")
            tui.wait(lambda state: state["interrupt"] is None and state["status"] == "Ready", timeout=15)
        else:
            state = tui.wait(lambda state: marker.exists() and state["status"] == "Ready", timeout=15)
            assert state["interaction"] is None and state["interrupt"] is None
            tui.send("\x0f")  # Ctrl+O shows details of the auto-approved tool.
            state = tui.wait(lambda state: state["expanded"])
            assert "api_key: FAKE_TUI_API_SECRET" in state["rendered_transcript"]
            assert "Authorization: Bearer FAKE_TUI_BEARER" in state["rendered_transcript"]
        if approve:
            assert marker.read_text() == "TUI_E2E_APPROVE_002"
            actual = json.loads(Path(str(marker) + ".args.json").read_text())
            assert actual["auth"] == {
                "api_key": "FAKE_TUI_API_SECRET", "Authorization": "Bearer FAKE_TUI_BEARER",
            }
            assert actual["nonce"] == "TUI_E2E_APPROVE_002"
        else:
            assert not marker.exists()
            assert not Path(str(marker) + ".args.json").exists()
    finally:
        tui.close()
    for secret in (b"FAKE_TUI_API_SECRET", b"FAKE_TUI_BEARER"):
        assert secret in tui.terminal


def _mcp_add_wizard(tui, command):
    tui.send("/mcp add\r")
    tui.wait(lambda state: state["interaction"] == "mcp_name")
    tui.send("tui_e2e\r")
    tui.wait(lambda state: state["interaction"] == "mcp_transport")
    tui.send("\x1b[B\r")
    tui.wait(lambda state: state["interaction"] == "mcp_target")
    tui.send(command + "\r")
    return tui.wait(lambda state: state["interaction"] == "mcp_confirm")


def test_real_pty_mcp_add_confirmation_multiline_cancel_and_save(tmp_path):
    import shlex

    tui = _mcp_tui(tmp_path, "wizard")
    command = shlex.join([sys.executable, str(tmp_path / "server_with_[brackets].py")])
    try:
        # A real SIGWINCH exercises narrow-terminal wrapping as well as Rich text.
        fcntl.ioctl(tui.master, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 60, 0, 0))
        os.kill(tui.process.pid, signal.SIGWINCH)
        state = _mcp_add_wizard(tui, command)
        lines = state["rendered_interaction"].splitlines()
        assert any(line.strip() == "Name: tui_e2e" for line in lines)
        assert any(line.strip() == "Transport: stdio" for line in lines)
        assert "[brackets]" in state["rendered_interaction"]
        assert command in state["question"]
        tui.send("\r")  # default Cancel
        tui.wait(lambda state: state["interaction"] is None)
        assert not (tui.workspace / "mcp.json").exists()
        _mcp_add_wizard(tui, command)
        tui.send("\x1b[B\r")
        tui.wait(lambda state: "connected" in state["transcript"].lower(), timeout=20)
        saved = json.loads((tui.workspace / "mcp.json").read_text())
        assert "tui_e2e" in str(saved)
    finally:
        tui.close()


_INTERACTION_LOG_PROBE = r'''
import asyncio, json, logging, sys, warnings
from pathlib import Path
from deepagents.backends import StateBackend
from langchain_core.messages import AIMessage
from fastmcp.client.logging import LogMessage, default_log_handler
from agent.cli.app import CliApplication
from agent.cli.interactions import InteractionController
from agent.cli.rendering import render_interaction
from agent.runtime.runner import AgentRunner
from tests.conftest import scripted_model

async def main():
    runner = AgentRunner(model=scripted_model([AIMessage(content='done')]), backend=StateBackend())
    app = CliApplication(runner)
    app.dialogs.current = InteractionController.human({'question':'这个标识是什么用途？', 'fields':[{
        'id':'purpose', 'type':'single_select', 'options':[
            {'value':'auth','label':'是 OAuth 授权码或标识，需要进一步操作',
             'description':'授权流程里的 code / client_id / session_id，想检查或验证'},
            {'value':'typo','label':'贴错了，不用理'},
            {'value':'task','label':'是另一个任务的输入'},
        ]}]})
    target = Path(sys.argv[2])
    app._mcp_log_path = target.parent / 'mcp.log'
    def snapshot():
        current = app.dialogs.current
        data = {'status':app.state.status, 'input':app.buffer.text,
                'option':current.option_index if current else -1,
                'custom':bool(current and current.custom_entry),
                'rendered':render_interaction(current, 48) if current else '',
                'mcp_logs':app._mcp_log_path.read_text() if app._mcp_log_path.exists() else '',
                'transcript':'\n'.join(str(getattr(b,'content','')) for b in app.state.blocks)}
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(data))
        temporary.replace(target)
    async def observe():
        while True:
            snapshot()
            await asyncio.sleep(.03)
    async def server_logs():
        await asyncio.sleep(.25)
        await default_log_handler(LogMessage(level='critical',data='SERVER_LOG_MARKER'))
        await asyncio.to_thread(logging.getLogger('fastmcp.client.auth.oauth').info,
                                'OAuth callback waiting AUTH_LOG_MARKER')
        await asyncio.to_thread(warnings.warn_explicit, 'OAuth SDK warning WARNING_MARKER', UserWarning, '/sdk/fastmcp/client/auth/oauth.py', 269)
    observer = asyncio.create_task(observe())
    logs = asyncio.create_task(server_logs())
    try:
        await app.run_async()
    finally:
        observer.cancel()
        logs.cancel()
        runner.close()
asyncio.run(main())
'''


def test_mcp_logs_do_not_corrupt_choice_input_during_resize(tmp_path):
    tui = Tui(tmp_path, probe=_INTERACTION_LOG_PROBE)
    try:
        state = tui.wait(lambda s: 'AUTH_LOG_MARKER' in s['mcp_logs'] and 'WARNING_MARKER' in s['mcp_logs'])
        assert 'SERVER_LOG_MARKER' in state['mcp_logs']
        assert 'AUTH_LOG_MARKER' not in state['transcript']
        assert 'WARNING_MARKER' not in state['transcript']
        assert state['option'] == 0
        assert state['rendered'].count('→') == 1
        fcntl.ioctl(tui.master, termios.TIOCSWINSZ, struct.pack('HHHH', 32, 48, 0, 0))
        os.kill(tui.process.pid, signal.SIGWINCH)
        for option in (1, 2, 3):
            tui.send('\x1b[B')
            state = tui.wait(lambda s, option=option: s['option'] == option)
            assert state['rendered'].count('→') == 1
        tui.send('\r')
        tui.wait(lambda s: s['custom'])
        tui.send('custom-answer')
        state = tui.wait(lambda s: s['input'] == 'custom-answer')
        assert 'Other: enter your answer' in state['rendered']
        tui.read()
        assert b'logging.py:' not in tui.terminal
    finally:
        tui.close()


def _subagent_stream_probe():
    return _STREAM_PROBE.replace(
        "runner = AgentRunner(settings=settings, backend=StateBackend(), session_store=store, thread_id='pty-cancel')",
        """
    from dataclasses import replace
    from agent.bootstrap.config import SandboxConfig
    settings = replace(settings, sandbox=SandboxConfig(workspace=workspace), config_dir=workspace.parent/'private')
    runner = AgentRunner(settings=settings, session_store=store, thread_id='pty-cancel')
    runner.request_permission_change('allow')
""".strip(),
    ).replace(
        "from agent.cli.app import CliApplication",
        "from agent.cli.app import CliApplication\nfrom agent.cli.rendering import render_transcript",
    ).replace(
        "app = CliApplication(runner)",
        "app = CliApplication(runner)\n"
        "    samples = []\n"
        "    _apply_state = app.state.apply\n"
        "    def _apply_state_and_sample(event):\n"
        "        _apply_state(event)\n"
        "        if len(samples) < 400:\n"
        "            samples.append({'subagents': app.state.subagent_count,\n"
        "                            'rendered': render_transcript(app.state, 100),\n"
        "                            'status_line': ''.join(part[1] for part in app._status_text())})\n"
        "    app.state.apply = _apply_state_and_sample",
    ).replace(
        "'running': app.state.running,",
        "'running': app.state.running, 'subagents': app.state.subagent_count,"
        " 'rendered': render_transcript(app.state, 100),"
        " 'status_line': ''.join(x[1] for x in app._status_text()), 'samples': samples,",
    )


@pytest.mark.parametrize('cancel_key', ['\x1b', '\x03\x03'])
def test_real_pty_subagent_counter_and_cancel(tmp_path, cancel_key):
    from tests.model_stream_server import ScriptedSSEServer, Turn
    probe = _subagent_stream_probe()
    call = {'name': 'start_task', 'id': 'delegate', 'args': {
        'description': 'private child task'}}
    with ScriptedSSEServer('chat_completions', [Turn(tool_calls=[call]), Turn(mode='hang')]) as server:
        tui = Tui(tmp_path, probe=probe, extra_args=(server.base_url, 'chat_completions'))
        try:
            tui.wait(lambda state: state['status'] == 'Ready', timeout=20)
            tui.send('delegate task\r')
            child = server.wait_for_connection(1)
            assert child.hanging.wait(8)
            # The terminal renderer writes the last column separately to avoid wrapping.
            running = tui.wait(lambda state: state['subagents'] == 1 and b'1 subagen' in tui.terminal)
            assert running['status_line'].endswith('1 subagent')
            assert 'Running SubAgent' in running['rendered']
            assert 'private child task' in running['rendered']
            tui.send(cancel_key)
            state = tui.wait(lambda state: not state['running'] and state['subagents'] == 0, timeout=8)
            assert state['live_streams'] == 0
            assert 'subagent' not in state['status_line']
            assert child.closed.wait(2) and child.closed_by_client_at is not None
            assert 'SubAgent' in state['rendered']
            assert 'private child task' in state['rendered']
            assert 'cancelled' in state['rendered'].lower()
            assert 'Thinking' not in state['rendered']
        finally:
            tui.close()


def test_real_pty_parallel_subagent_cards_complete_independently(tmp_path):
    from tests.model_stream_server import ScriptedSSEServer, Turn
    calls = [{'name': 'start_task', 'id': identifier, 'args': {
        'description': description}}
        for identifier, description in [('median', 'Fix median3'), ('date', 'Fix is_leap_year')]]
    with ScriptedSSEServer('chat_completions', [
        Turn(tool_calls=calls),
        Turn(text='First child result', reasoning='private child reasoning', gap_before_text=2),
        Turn(text='Second child result', gap_before_text=5),
        Turn(text='Parent completed both fixes'),
    ]) as server:
        tui = Tui(tmp_path, probe=_subagent_stream_probe(), extra_args=(server.base_url, 'chat_completions'))
        try:
            tui.wait(lambda state: state['status'] == 'Ready', timeout=20)
            tui.send('Fix two independent files\r')
            state = tui.wait(lambda state: state['subagents'] == 2, timeout=15)
            assert state['status_line'].endswith('2 subagents')
            assert state['rendered'].count('Running SubAgent') == 2
            assert 'Fix median3' in state['rendered'] and 'Fix is_leap_year' in state['rendered']
            # Tool completions are posted back to back. A 20ms snapshot can miss
            # the frame where exactly one card is still running, so the probe
            # records every state update.
            state = tui.wait(lambda state: any(
                item['subagents'] == 1 and 'First child result' in item['rendered']
                for item in state.get('samples', [])
            ), timeout=15)
            sample = next(
                item for item in state['samples']
                if item['subagents'] == 1 and 'First child result' in item['rendered']
            )
            assert sample['status_line'].endswith('1 subagent')
            assert sample['rendered'].count('Running SubAgent') == 1
            assert '└ result' not in sample['rendered']
            state = tui.wait(lambda state: not state['running'] and 'Parent completed both fixes' in state['rendered'], timeout=10)
            assert state['subagents'] == 0 and state['live_streams'] == 0
            assert 'subagent' not in state['status_line']
            assert state['rendered'].count('SubAgent') == 2 and 'Running SubAgent' not in state['rendered']
            assert 'First child result' in state['rendered'] and 'Second child result' in state['rendered']
            assert 'private child reasoning' not in state['rendered']
        finally:
            tui.close()


def test_real_pty_rapid_resize_burst_stays_responsive(tmp_path):
    probe = _PROBE.replace(
        "app = CliApplication(runner)",
        """
    from datetime import datetime, timezone
    from agent.cli.state import MessageBlock, TurnSummaryBlock
    app = CliApplication(runner)
    now = datetime.now(timezone.utc)
    for i in range(150):
        app.state.blocks.append(MessageBlock(kind='user', content=f'Prompt {i}: inspect module {i}'))
        app.state.blocks.append(MessageBlock(kind='assistant', content=f'### Reply {i}\\n\\n```python\\ndef f_{i}(): return {i}\\n```\\n' + 'detail ' * 15))
        app.state.blocks.append(TurnSummaryBlock(elapsed_seconds=1.0, finished_at=now))
""".strip(),
    ).replace(
        "'editor_cols':editor.window_width if editor else 0,",
        "'editor_cols':editor.window_width if editor else 0, 'cols':app.application.output.get_size().columns, 'renders':app.application.render_counter, 'resizing':app.application.is_resizing,",
    )
    tui = Tui(tmp_path, probe=probe)
    try:
        before = tui.wait(lambda s: s['status'] == 'Ready' and s['editor_cols'] > 0)
        # Send 20 rapid TIOCSWINSZ resize events crossing the 120-col Companion threshold.
        sizes = [(40, col) for col in range(138, 98, -2)]
        sizes.append((42, 130))
        started = time.monotonic()
        for rows, cols in sizes:
            fcntl.ioctl(tui.master, termios.TIOCSWINSZ, struct.pack('HHHH', rows, cols, 0, 0))
            time.sleep(0.008)
        settled = tui.wait(
            lambda s: s['cols'] == 130 and not s['resizing'] and 80 <= s['editor_cols'] < 110,
            timeout=5,
        )
        elapsed = time.monotonic() - started
        assert elapsed < 3.0, elapsed
        assert settled['renders'] - before['renders'] < len(sizes)
        tui.send('responsive after resize')
        after = tui.wait(lambda s: s['input'] == 'responsive after resize', timeout=3)
        assert after['cols'] == 130
    finally:
        tui.close()


def test_real_pty_two_stage_inline_slash_completion(tmp_path):
    probe = _PROBE.replace(
        "'completion':app.buffer.complete_state is not None,",
        (
            "'completion':app.buffer.complete_state is not None,"
            " 'completions':[c.text for c in app.buffer.complete_state.completions] if app.buffer.complete_state else [],"
            " 'complete_index':app.buffer.complete_state.complete_index if app.buffer.complete_state else None,"
            " 'completion_rows':app.completion_window.render_info.window_height if app.completion_window.render_info else 0,"
            " 'completion_lines':[''.join(t for _, t in app.completion_control.create_content(80, 30).get_line(i))"
            " for i in range(app.completion_control.create_content(80, 30).line_count)],"
        ),
    )
    tui = Tui(tmp_path, probe=probe)
    try:
        tui.wait(lambda s: s['status'] == 'Ready')
        # 1. Typing '/' opens Stage 1 inline (8 visible items + 1 overflow row = 9 rows).
        tui.send('/')
        s1 = tui.wait(lambda s: s['input'] == '/' and s['completion'] and s['completion_rows'] == 9)
        assert s1['completion_lines'][0].startswith('> /new')
        assert s1['completion_lines'][-1].startswith('  ↓ ') and s1['completion_lines'][-1].endswith(' more')

        # 2. Up at top clamps at 0; Down navigates past the first page without mutating buffer text.
        tui.send('\x1b[A')
        s_top = tui.wait(lambda s: s['complete_index'] == 0)
        assert s_top['input'] == '/'
        tui.send('\x1b[B' * 10)
        s_mid = tui.wait(lambda s: s['complete_index'] == 10)
        assert s_mid['input'] == '/'

        # 3. Filter to '/mcp' (1 candidate -> no overflow row), 1st Tab accepts without opening Stage 2.
        tui.send('\x15/mc')
        s_flt = tui.wait(lambda s: s['input'] == '/mc' and s['completions'] == ['/mcp'] and s['completion_rows'] == 1)
        assert s_flt['completion_lines'] == [s_flt['completion_lines'][0]]
        assert not any('more' in line for line in s_flt['completion_lines'])
        tui.send('\t')
        tui.wait(lambda s: s['input'] == '/mcp' and not s['completion'])

        # 4. 2nd Tab explicitly opens Stage 2 subcommands; Down selects 'test'; Tab accepts it.
        tui.send('\t')
        s2 = tui.wait(
            lambda s: s['input'] == '/mcp '
            and s['completion']
            and s['completions'] == ['add', 'test', 'tools', 'enable', 'remove', 'disable']
        )
        assert s2['completion_lines'][0].startswith('> add')
        tui.send('\x1b[B')
        tui.wait(lambda s: s['complete_index'] == 1 and s['input'] == '/mcp ')
        tui.send('\t')
        tui.wait(lambda s: s['input'] == '/mcp test' and not s['completion'])

        # 5. Manually typing '/mcp ' does NOT auto-open Stage 2.
        tui.send('\x15/mcp ')
        tui.wait(lambda s: s['input'] == '/mcp ')
        time.sleep(0.15)
        final = tui.wait(lambda s: s['input'] == '/mcp ')
        assert not final['completion']
    finally:
        tui.close()


def test_real_pty_live_theme_preview_revert_and_persist(tmp_path):
    config_dir = tmp_path / 'config'
    config_dir.mkdir()
    probe = _PROBE.replace(
        "app = CliApplication(runner)",
        f"app = CliApplication(runner, config_dir=Path({str(config_dir)!r}))",
    ).replace(
        "'completion':app.buffer.complete_state is not None,",
        (
            "'completion':app.buffer.complete_state is not None,"
            " 'theme':app.theme.name,"
            " 'canvas_bg':app.theme.palette.canvas_bg,"
            " 'completions':[c.text for c in app.buffer.complete_state.completions] if app.buffer.complete_state else [],"
        ),
    )
    tui = Tui(tmp_path, probe=probe)
    try:
        s0 = tui.wait(lambda s: s['status'] == 'Ready')
        assert s0['theme'] == 'lain-violet'
        assert s0['canvas_bg'] == '#0d0a12'

        # 1. Open /theme picker, Down previews 'classic' live, Esc reverts to 'lain-violet'.
        tui.send('/theme\r')
        tui.wait(lambda s: s['interaction'] == 'theme')
        tui.send('\x1b[B')
        preview = tui.wait(lambda s: s['theme'] == 'classic' and s['canvas_bg'] == '#08090b')
        assert preview['interaction'] == 'theme'
        tui.send('\x1b')
        reverted = tui.wait(lambda s: s['interaction'] is None and s['theme'] == 'lain-violet')
        assert reverted['canvas_bg'] == '#0d0a12'
        assert not (config_dir / 'ui_state.json').exists()

        # 2. Two-stage Tab completion on /theme lists all presets + reload + export.
        tui.send('/them')
        tui.wait(lambda s: s['input'] == '/them' and s['completions'] == ['/theme'])
        tui.send('\t')
        tui.wait(lambda s: s['input'] == '/theme' and not s['completion'])
        tui.send('\t')
        s_tab = tui.wait(lambda s: s['input'] == '/theme ' and s['completion'])
        for expected in ('lain-violet', 'classic', 'tokyo-night', 'terminal', 'reload', 'export'):
            assert expected in s_tab['completions']

        # 3. Direct /theme classic applies immediately and persists to ui_state.json.
        tui.send('classic\r')
        applied = tui.wait(lambda s: s['theme'] == 'classic' and s['input'] == '')
        assert applied['canvas_bg'] == '#08090b'
        saved = json.loads((config_dir / 'ui_state.json').read_text(encoding='utf-8'))
        assert saved['theme'] == 'classic'
    finally:
        tui.close()
