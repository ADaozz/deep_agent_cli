"""Current keyboard, exit, and session-lease decisions.

These tests record what the CLI does today. The map is docs/refactor-baseline.md.
They should fail when a later change moves a decision accidentally.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from deepagents.backends import StateBackend
from langchain_core.messages import AIMessage
from prompt_toolkit.application.current import set_app
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output import DummyOutput

from agent.cli.app import INPUT_CLEARED_HINT, CliApplication
from agent.cli.interactions import InteractionController
from agent.cli.lifecycle import TaskStop
from agent.runtime.runner import AgentRunner
from agent.runtime.contracts import RunResult
from agent.sessions.store import SessionStore
from tests.conftest import scripted_model


_APPROVAL = [{"id": "call-1", "name": "write", "args": {"file_path": "/workspace/note.txt"}}]


class Harness:
    def __init__(self, app: CliApplication, runner: AgentRunner, cancels: list[int], left: list[bool]) -> None:
        self.app = app
        self.runner = runner
        self.cancels = cancels
        self.left = left
        self.decisions: list[str] = []

    def press(self, keys: tuple[str, ...]) -> None:
        binding = next(item for item in self.app.bindings.bindings if item.keys == keys)
        binding.handler(SimpleNamespace(current_buffer=self.app.buffer))

    def close(self) -> None:
        self.app._io_executor.shutdown(wait=False, cancel_futures=True)
        self.runner.close()


def _open(store: SessionStore | None = None) -> tuple[Harness, object]:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(),
        session_store=store,
        thread_id=None if store is not None else "exit-contract",
    )
    pipe = create_pipe_input()
    app = CliApplication(runner, input=pipe.__enter__(), output=DummyOutput())
    cancels: list[int] = []
    left: list[bool] = []
    runner.request_cancel = lambda: cancels.append(1)  # type: ignore[method-assign]
    # prompt_toolkit refuses Application.exit() until run_async() is active.
    # The decisions above that call are what this contract locks.
    app.application.exit = lambda *args, **kwargs: left.append(True)  # type: ignore[method-assign]
    harness = Harness(app, runner, cancels, left)
    runner.approve_tool = lambda *args, **kwargs: harness.decisions.append("approve")  # type: ignore[method-assign]
    runner.reject_tool = lambda *args, **kwargs: harness.decisions.append("reject")  # type: ignore[method-assign]
    return harness, pipe


def _finish(harness: Harness, pipe: object) -> None:
    try:
        harness.close()
    finally:
        pipe.__exit__(None, None, None)


@pytest.fixture
def cli():
    harness, pipe = _open()
    try:
        yield harness
    finally:
        _finish(harness, pipe)


def _clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    import agent.cli.app as cli_module

    clock = [0.0]
    monkeypatch.setattr(cli_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    return clock


def test_ctrl_c_exit_window_is_one_clock(cli: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _clock(monkeypatch)
    cli.app.buffer.text = "draft"
    cli.press(("c-c",))
    assert cli.app.buffer.text == ""
    assert not cli.app._exiting
    assert cli.app._last_ctrl_c == 0.0
    assert cli.cancels == []

    clock[0] = 0.999
    cli.press(("c-c",))
    assert cli.app._exiting
    assert cli.left == [True]
    assert cli.cancels == []


@pytest.mark.parametrize("switch_to_main", [False, True])
def test_lain_ctrl_c_shares_exit_window_and_preserves_main_draft(
    cli: Harness, monkeypatch: pytest.MonkeyPatch, switch_to_main: bool
) -> None:
    clock = _clock(monkeypatch)
    app = cli.app
    terminal = app.application
    terminal.output.get_size = lambda: Size(48, 180)
    terminal.timeoutlen = None
    payload = "main draft\n" * 100
    app.buffer.text = app.drafts.pasted.display(payload)
    app.lain_buffer.text = "Lain draft"

    def press(sequence: bytes) -> None:
        terminal.input.send_bytes(sequence)
        terminal.key_processor.feed_multiple(terminal.input.read_keys())
        terminal.key_processor.process_keys()

    with set_app(terminal):
        press(b"\x1b[1;5C")
        assert terminal.layout.current_control is app.lain_editor
        press(b"\x03")
        assert app.lain_buffer.text == ""
        assert app.drafts.pasted.has_blocks
        assert app.drafts.pasted.expand(app.buffer.text) == payload
        assert app._last_ctrl_c == 0.0
        assert not app._exiting

        if switch_to_main:
            press(b"\x1b[1;5D")
            assert terminal.layout.current_control is app.editor_control
        clock[0] = 0.5
        press(b"\x03")
        assert app._exiting
        assert cli.left == [True]


def test_running_ctrl_c_then_exit_cancels_once_per_exit(cli: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _clock(monkeypatch)
    cli.app.state.running = True
    cli.app.state.status = "Working…  Esc to cancel"
    cli.app.buffer.text = "draft"
    cli.press(("c-c",))
    assert cli.app.buffer.text == ""
    assert cli.app.state.running
    assert cli.app.state.status == "Working…  Esc to cancel"
    assert INPUT_CLEARED_HINT not in cli.app.state.status
    assert cli.cancels == []

    clock[0] = 0.2
    cli.press(("c-c",))
    assert cli.app._exiting
    assert cli.cancels == [1]
    cli.press(("c-c",))
    assert cli.cancels == [1]


def test_ctrl_c_dismisses_interaction_without_arming_exit(cli: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _clock(monkeypatch)
    cli.app.dialogs.current = InteractionController.approval(_APPROVAL)
    cli.press(("c-c",))
    assert cli.app.dialogs.current is None
    assert cli.app._last_ctrl_c is None
    assert not cli.app._exiting
    assert cli.decisions == []
    assert cli.app.state.status == "Approval still pending · F2 to decide"

    clock[0] = 0.1
    cli.press(("c-c",))
    assert not cli.app._exiting
    assert cli.app._last_ctrl_c == 0.1


def test_ctrl_c_at_window_boundary_clears_again(cli: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _clock(monkeypatch)
    cli.press(("c-c",))
    clock[0] = 1.0
    cli.app.buffer.text = "later"
    cli.press(("c-c",))
    assert cli.app.buffer.text == ""
    assert not cli.app._exiting
    assert cli.left == []
    assert cli.app._last_ctrl_c == 1.0


def test_ctrl_d_edits_nonempty_input_and_exits_when_empty(cli: Harness) -> None:
    cli.app.buffer.text = "ab"
    cli.app.buffer.cursor_position = 0
    cli.press(("c-d",))
    assert cli.app.buffer.text == "b"
    assert not cli.app._exiting

    cli.app.buffer.text = "ab"
    cli.app.buffer.cursor_position = 2
    cli.press(("c-d",))
    assert cli.app.buffer.text == "ab"
    assert not cli.app._exiting

    cli.app.dialogs.current = InteractionController.approval(_APPROVAL)
    cli.app.buffer.text = ""
    cli.press(("c-d",))
    # D12: Ctrl+D must not silently exit while a modal interaction is open.
    assert not cli.app._exiting
    assert cli.app.dialogs.current is not None
    assert cli.decisions == []
    assert cli.cancels == []

    # Once idle with an empty buffer and no modal open, Ctrl+D exits cleanly.
    cli.app.dialogs.current = None
    cli.press(("c-d",))
    assert cli.app._exiting
    assert cli.left == [True]


def test_slash_exit_uses_exit_entry(cli: Harness) -> None:
    cli.app.state.running = True

    async def invoke(times: int) -> None:
        handler = cli.app.command_by_name["exit"].handler
        for _ in range(times):
            await handler(cli.app, "ignored")

    asyncio.run(invoke(2))
    assert cli.app._exiting
    assert cli.left == [True]
    assert cli.cancels == [1]


def test_exit_does_not_start_another_ui_task(cli: Harness) -> None:
    cli.app.state.running = True
    cli.app.exit()

    async def scenario() -> None:
        ran: list[int] = []

        async def helper() -> None:
            ran.append(1)

        task = cli.app.lifecycle.spawn(helper(), stop=TaskStop.CANCEL, name="clipboard-paste")
        await task
        assert ran == []

    asyncio.run(scenario())
    assert cli.cancels == [1]
    cli.app.exit()
    assert cli.cancels == [1]


def test_repeated_exit_is_ignored(cli: Harness) -> None:
    cli.app.state.running = True
    cli.app.exit()
    cli.app.exit()
    assert cli.cancels == [1]
    assert cli.left == [True]
    assert cli.app._exiting


def test_escape_after_exit_requests_cancel_again_while_running(cli: Harness) -> None:
    """exit() does not mark the run cancel as already sent."""
    cli.app.state.running = True
    cli.app.exit()
    cli.press(("escape",))
    assert cli.cancels == [1, 1]
    assert cli.app.run_view.cancel_sent


def test_escape_prefers_slash_line_over_scroll(cli: Harness) -> None:
    cli.app.transcript.transcript_line_count = 500
    cli.app.transcript.transcript_anchor = 0
    cli.app.buffer.text = "/status"
    cli.press(("escape",))
    assert cli.app.buffer.text == ""
    assert cli.app.transcript.transcript_anchor == 0
    assert cli.cancels == []

    cli.app.buffer.text = "hello"
    cli.press(("escape",))
    assert cli.app.buffer.text == "hello"
    assert cli.app.transcript.transcript_anchor is None


def test_escape_cancels_approval_without_a_review_page(cli: Harness) -> None:
    cli.app.dialogs.current = InteractionController.approval(_APPROVAL)
    cli.press(("escape",))
    assert cli.app.dialogs.current is None
    assert cli.app.state.status == "Approval still pending · F2 to decide"
    assert cli.decisions == []


def test_escape_backs_out_of_a_picker_without_applying_it(cli: Harness) -> None:
    cli.app.dialogs.show_select(
        "Resume session",
        [{"value": "s1", "label": "Session 1"}],
        kind="resume",
        field_id="session",
        label="Session",
        question="Select a session",
        on_finish=cli.app.sessions._on_resume_finish,
    )
    cli.press(("escape",))
    assert cli.app.dialogs.current is None
    assert cli.app.state.status == "Resume cancelled"
    assert not cli.app._exiting


def test_session_wait_ctrl_c_uses_the_shared_exit_window(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = SessionStore(tmp_path / "wait.sqlite3")
    harness, pipe = _open(store)
    clock = _clock(monkeypatch)
    try:
        target = "abcdef1234567890"
        harness.app.sessions._wait_target = target
        harness.app.state.status = harness.app.sessions.wait_status()
        harness.app.buffer.text = "draft"
        harness.press(("escape",))
        assert harness.app.sessions._wait_cancelled
        assert not harness.app._exiting
        assert harness.cancels == []

        harness.app.sessions._wait_cancelled = False
        harness.app.buffer.text = "draft"
        harness.press(("c-c",))
        assert harness.app.buffer.text == ""
        assert not harness.app.sessions._wait_cancelled
        assert harness.app.state.status == INPUT_CLEARED_HINT
        clock[0] = 0.4
        harness.press(("c-c",))
        assert harness.app._exiting
        assert harness.app.sessions._wait_cancelled
        assert harness.cancels == []
    finally:
        _finish(harness, pipe)
        store.close()


def test_escape_during_mcp_background_does_not_cancel_a_run(cli: Harness) -> None:
    cli.app.mcp_controller.busy = True
    cli.press(("escape",))
    assert cli.cancels == []
    assert "background" in cli.app.state.status

    cli.app.state.running = True
    cli.press(("escape",))
    assert cli.cancels == [1]
    assert cli.app.state.status.startswith("Cancelling")


def test_escape_during_compaction_does_not_cancel(cli: Harness) -> None:
    cli.app.run_view.compacting = True
    cli.press(("escape",))
    assert cli.cancels == []
    assert cli.app.state.status == "Wait for compaction to finish"


def test_ui_exit_keeps_the_session_lease(tmp_path) -> None:
    store = SessionStore(tmp_path / "lease.sqlite3")
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(),
        session_store=store,
    )
    thread = runner.thread_id
    pipe = create_pipe_input()
    pipe.__enter__()
    try:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        app.application.exit = lambda *args, **kwargs: None  # type: ignore[method-assign]
        app.exit()
        assert app._exiting
        assert runner._runtime.lease is not None
        assert store.try_acquire_session(thread) is None
        runner.close()
        assert runner._runtime.lease is None
        taken = store.try_acquire_session(thread)
        assert taken is not None
        taken.release()
    finally:
        pipe.__exit__(None, None, None)
        store.close()


def test_completed_run_does_not_start_follow_up_after_exit() -> None:
    harness, pipe = _open()
    app, runner = harness.app, harness.runner
    reservations: list[int] = []
    real_reserve = runner.reserve_run

    def reserve() -> int:
        reservations.append(1)
        return real_reserve()

    runner.reserve_run = reserve  # type: ignore[method-assign]
    try:
        runner.follow_up("still queued")
        app.state.running = True
        epoch = app.run_view.epoch
        app.exit()
        app.run_events._handle_result(RunResult(status="completed", output="done"))
        assert reservations == []
        assert app.run_view.epoch == epoch
        assert runner.control.pending_follow_up_count() == 1
        assert runner.control.pending_message_texts() == ["still queued"]
    finally:
        _finish(harness, pipe)


def test_exit_does_not_mark_a_queued_follow_up_applied() -> None:
    harness, pipe = _open()
    app, runner = harness.app, harness.runner
    try:
        runner.control.follow_up("keep me")
        app.state.running = True
        app.exit()
        app.run_dispatch._start_queued_run()
        assert runner.control.pending_follow_up_count() == 1
        assert runner.control.pending_message_texts() == ["keep me"]
        assert all(getattr(block, "content", None) != "keep me" for block in app.state.blocks)
    finally:
        _finish(harness, pipe)


def test_exit_does_not_reserve_another_run() -> None:
    harness, pipe = _open()
    app, runner = harness.app, harness.runner
    reservations: list[int] = []
    runner.reserve_run = lambda: reservations.append(1)  # type: ignore[method-assign]
    try:
        runner.steer("first")
        runner.follow_up("second")
        app.state.running = True
        app.exit()
        app.run_dispatch._start_run("direct")
        app.run_dispatch._start_queued_run()
        app.run_events._handle_result(RunResult(status="completed", output="done"))
        assert reservations == []
        assert runner.control.pending_message_texts() == ["first", "second"]
    finally:
        _finish(harness, pipe)


def test_completed_run_still_starts_steering_before_follow_up() -> None:
    harness, pipe = _open()
    app, runner = harness.app, harness.runner
    started: list[str] = []
    real_start = app.run_dispatch._start_run

    def start(text: str, **kwargs: object) -> None:
        resume = kwargs.get("resume_call")
        args = getattr(resume, "args", ())
        started.append(args[0] if args else text)
        if kwargs.get("resume_call") is None:
            real_start(text, **kwargs)  # type: ignore[arg-type]

    app.run_dispatch._start_run = start  # type: ignore[method-assign]
    try:
        runner.steer("steer-first")
        runner.follow_up("follow-second")
        app.run_events._handle_result(RunResult(status="completed", output="done"))
        assert started == ["steer-first"]
        assert runner.control.pending_steering_count() == 0
        assert runner.control.pending_message_texts() == ["follow-second"]
        app.run_events._handle_result(RunResult(status="completed", output="again"))
        assert started == ["steer-first", "follow-second"]
        assert runner.control.pending_message_texts() == []
    finally:
        _finish(harness, pipe)
