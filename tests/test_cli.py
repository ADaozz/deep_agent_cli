"""Run control, session switching, paste, and compact commands."""

from langchain_core.messages import AIMessage
from deepagents.backends import StateBackend
from prompt_toolkit.buffer import CompletionState
from prompt_toolkit.completion import Completion
from prompt_toolkit.application.current import set_app
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output import DummyOutput

import asyncio
from contextlib import contextmanager
import logging
import os
import signal
import sys
from types import SimpleNamespace
import pytest

from agent.cli.interactions import InteractionController
from agent.cli.clipboard import ClipboardImage, ClipboardText
from agent.cli.app import CliApplication
from agent.cli.formatting import format_context_usage
from agent.cli.state import MessageBlock, ToolBlock
from agent.cli.pasted_content import PASTED_CONTENT_MIN_CHARS
from agent.bootstrap.config import Settings
from agent.models.profile import ModelProfile
from agent.runtime.runner import AgentRunner
from agent.runtime.contracts import RunEvent, RunResult
from agent.sessions.store import SessionStore
from agent.bootstrap.factory import create_agent
from tests.cli_support import (
    await_cli_io as _await_cli_io,
    escape as _escape,
    with_painted_app as _with_painted_app,
)
from tests.conftest import scripted_model


def test_cli_steer_and_follow_up_use_run_controller() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        thread_id="cli-steer",
    )
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        app.state.running = True
        app.buffer.text = "steer now"
        app.run_dispatch._submit_buffer("steer")
        assert runner.control.pending_steering_count() == 1
        assert not app.state.blocks
        app.buffer.text = "later"
        app.run_dispatch._submit_buffer("followUp")
        assert runner.control.pending_follow_up_count() == 1
        assert not app.state.blocks
        assert "steer now" in "".join(value for _, value in app._queue_text())
        assert runner.control.pop_steering() == "steer now"
        assert [block.content for block in app.state.blocks] == ["steer now"]
        assert "later" in "".join(value for _, value in app._queue_text())
        assert runner.control.pop_follow_up() == "later"
        assert [block.content for block in app.state.blocks] == ["steer now", "later"]
        assert runner.control.pending_message_texts() == []
        assert " · queued " not in "".join(value for _, value in app._status_text())


@pytest.mark.parametrize("propose_tools", [False, True])
def test_cli_enter_during_stream_replans_before_tools(monkeypatch, propose_tools) -> None:
    from threading import Event
    from langchain_core.messages import AIMessageChunk, HumanMessage
    from langchain_core.outputs import ChatGenerationChunk

    streaming = Event()
    submitted = Event()
    calls = []
    model = scripted_model([])
    object.__setattr__(model, "streaming", True)
    model.model_fields_set.add("streaming")

    def stream(self, messages, **kwargs):
        calls.append(messages)
        if len(calls) == 1:
            yield ChatGenerationChunk(message=AIMessageChunk(content="Working"))
            streaming.set()
            assert submitted.wait(5), "UI did not submit while the model was streaming"
            if propose_tools:
                yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[{
                    "name": "write", "args": '{"file_path":"/stale.txt","content":"stale"}',
                    "id": "stale-call", "index": 0,
                }]))
        else:
            yield ChatGenerationChunk(message=AIMessageChunk(content="Corrected"))

    monkeypatch.setattr(type(model), "_stream", stream)
    runner = AgentRunner(model=model, backend=StateBackend())

    async def scenario():
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            app.run_view.loop = asyncio.get_running_loop()
            try:
                app.run_dispatch._start_run("start")
                assert await _await_cli_io(asyncio.to_thread(streaming.wait, 5), timeout=6)
                app.buffer.text = "change direction"
                app.run_dispatch._submit_buffer("steer")
                assert runner.control.pending_steering_count() == 1
                submitted.set()
                await _await_cli_io(app.run_view.task, timeout=10)
                assert len(calls) == 2, runner.prepared.graph.get_state(runner._thread_config()).values["messages"]
                assert any(isinstance(m, HumanMessage) and m.content == "change direction" for m in calls[1])
                assert runner.control.pending_steering_count() == 0
                assert not any(isinstance(block, ToolBlock) for block in app.state.blocks)
                assert [block.content for block in app.state.blocks if isinstance(block, MessageBlock) and block.kind == "user"] == ["start", "change direction"]
            finally:
                submitted.set()
                app._io_executor.shutdown(wait=True)
                runner.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["steer", "followUp"])
def test_cli_drains_input_arriving_after_worker_completion(mode) -> None:
    runner = AgentRunner(model=scripted_model([
        AIMessage(content="first done"), AIMessage(content="queued done"),
    ]), backend=StateBackend())

    async def scenario():
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            app.run_view.loop = asyncio.get_running_loop()
            try:
                result = runner.invoke("first")
                # The worker returned, but the UI has not handled its result.
                app.state.running = True
                app.buffer.text = "late input"
                app.run_dispatch._submit_buffer(mode)
                assert runner.control.pending_message_texts() == ["late input"]
                app.run_events._handle_result(result)
                assert app.run_view.task is not None
                await _await_cli_io(app.run_view.task)
                assert runner.control.pending_message_texts() == []
                messages = runner.prepared.graph.get_state(runner._thread_config()).values["messages"]
                assert messages[-1].content == "queued done"
                assert [block.content for block in app.state.blocks if isinstance(block, MessageBlock) and block.kind == "user"] == ["late input"]
            finally:
                app._io_executor.shutdown(wait=True)
                runner.close()

    asyncio.run(scenario())


def test_cli_new_input_appends_to_existing_queue_when_idle(monkeypatch) -> None:
    runner = AgentRunner(model=scripted_model([AIMessage(content="unused")]), backend=StateBackend())
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        monkeypatch.setattr(app.run_dispatch, "_start_queued_run", lambda: None)
        runner.follow_up("older")
        app.buffer.text = "newer"
        app.run_dispatch._submit_buffer("steer")
        assert runner.control.pending_message_texts() == ["older", "newer"]
        assert not app.state.blocks
        assert app.buffer.text == ""


def test_cli_esc_requests_cancel() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        thread_id="cli-esc",
    )
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        app.state.running = True
        runner.control.begin_run()
        runner.steer("please stop")
        runner.follow_up("after cancel")
        # Invoke the escape binding through the key bindings table.
        for binding in app.bindings.bindings:
            keys = getattr(binding, "keys", ())
            if keys == ("escape",) or (isinstance(keys, tuple) and keys == ("escape",)):
                class _E:
                    current_buffer = app.buffer
                binding.handler(_E())  # type: ignore[misc]
                break
        else:
            app.runner.request_cancel()
        assert not runner.control.cancel_requested
        assert "please stop" in app.buffer.text
        assert "after cancel" in app.buffer.text
        assert not runner.control.pending_message_texts()
        assert not app.run_view.send_queue_after_cancel


def test_queued_input_is_shown_only_after_clean_interrupt(monkeypatch) -> None:
    runner = AgentRunner(model=scripted_model([AIMessage(content="ok")]), backend=StateBackend())
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        runner.control.begin_run()
        app.state.running = True
        runner.steer("jjj")
        assert not app.state.blocks
        panel = "".join(text for _, text in app._queue_text())
        assert "Messages to be submitted after next tool call" in panel
        assert "↳ jjj" in panel
        app.run_dispatch.submit_enter(1.0)
        assert not runner.control.cancel_requested
        app.run_dispatch.submit_enter(1.2)
        assert runner.control.cancel_requested
        runner.control.end_run()
        started = []
        monkeypatch.setattr(app.run_dispatch, "_start_run", lambda *args, **kwargs: started.append(kwargs))
        app.run_events._handle_result(RunResult(status="cancelled"))
        assert len(started) == 1
        assert [block.content for block in app.state.blocks if block.kind == "user"] == ["jjj"]
        assert any(block.content == "Model interrupted to submit steer instructions." and block.status_marker == "interrupted" for block in app.state.blocks)
        assert not app._queue_expanded()


def test_double_enter_queues_text_then_interrupts_and_timeout_does_not() -> None:
    runner = AgentRunner(model=scripted_model([AIMessage(content="ok")]), backend=StateBackend())
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        runner.control.begin_run()
        app.state.running = True
        app.buffer.text = "new request"
        app.run_dispatch.submit_enter(1.0)
        assert runner.control.pending_message_texts() == ["new request"]
        assert not runner.control.cancel_requested
        app.run_dispatch.submit_enter(3.0)
        assert not runner.control.cancel_requested
        app.run_dispatch.submit_enter(3.2)
        assert runner.control.cancel_requested
        assert app.run_view.send_queue_after_cancel


def test_cli_resume_prefix_switches_session(tmp_path) -> None:
    from agent.sessions.store import SessionStore

    store = SessionStore(tmp_path / "cli-resume.sqlite3")
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="saved")]),
        backend=StateBackend(),
        session_store=store,
    )
    first = runner.thread_id
    runner.invoke("remember")
    runner.new_session()
    assert runner.thread_id != first

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            await _await_cli_io(app.resume_session(first[:8]))
            assert app.runner.thread_id == first
            assert not any(getattr(block, "content", "").startswith("Resumed session ") for block in app.state.blocks)
            assert any(
                getattr(block, "content", "") == "saved"
                for block in app.state.blocks
            )

    asyncio.run(scenario())


def test_cli_returns_queued_input_on_new_and_resume(tmp_path) -> None:
    store = SessionStore(tmp_path / "queued.sqlite3")
    runner = AgentRunner(model=scripted_model([AIMessage(content="saved")]),
                         backend=StateBackend(), session_store=store)
    original = runner.thread_id

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            runner.follow_up("first draft")
            app.new_session()
            assert runner.thread_id != original
            assert "first draft" in app.buffer.text
            assert runner.control.pending_follow_up_count() == 0

            runner.steer("second draft")
            await _await_cli_io(app.resume_session(original[:8]))
            assert runner.thread_id == original
            assert "second draft" in app.buffer.text

            runner.follow_up("third draft")
            target = next(item.id for item in runner.list_sessions() if item.id != original)
            await _await_cli_io(app.resume_session(target[:8]))
            assert runner.thread_id == target
            assert "third draft" in app.buffer.text
            assert runner.control.pending_follow_up_count() == 0

    asyncio.run(scenario())
    store.close()


def test_exact_single_image_path_paste_becomes_attachment(tmp_path) -> None:
    image_path = tmp_path / "screen.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\nimage")
    settings = Settings(
        llm_profiles=(ModelProfile("vision", "fake", input=("text", "image")),),
        llm_default="vision",
    )
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(), thread_id="paste-image", settings=settings,
    )

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            app.attachments_controller._handle_pasted_text(str(image_path))
            for _ in range(50):
                if app.state.attachments:
                    break
                await asyncio.sleep(0.02)
            assert len(app.state.attachments) == 1
            assert app.buffer.text == ""
            app.attachments_controller._handle_pasted_text(f"Please inspect {image_path}")
            assert app.buffer.text == f"Please inspect {image_path}"
            app._io_executor.shutdown(wait=True)

    asyncio.run(scenario())


def test_image_path_paste_stays_text_for_text_model(tmp_path) -> None:
    image_path = tmp_path / "screen.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\nimage")
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(), thread_id="paste-text", settings=Settings(),
    )
    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            app.attachments_controller._handle_pasted_text(str(image_path))
            assert app.buffer.text == str(image_path)
            assert "pasted as text" in app.state.status

    asyncio.run(scenario())


def test_long_paste_displays_block_but_submits_full_text() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(), thread_id="long-paste",
    )
    pasted = "内容" * PASTED_CONTENT_MIN_CHARS
    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            app.buffer.complete_while_typing = lambda: False
            submitted: list[str] = []
            app.run_dispatch._start_run = lambda text, **_kwargs: submitted.append(text)  # type: ignore[method-assign]
            app.buffer.insert_text("请检查 ")
            app.attachments_controller._handle_pasted_text(pasted)
            app.buffer.insert_text(" 谢谢")
            assert app.buffer.text == f"请检查 [Pasted Content {len(pasted)} chars] 谢谢"
            with set_app(app.application):
                line = app.editor_control.create_content(80, 10).get_line(0)
            assert any("class:pasted-content" in fragment[0] for fragment in line)
            app.run_dispatch._submit_buffer("steer")
            assert submitted == [f"请检查 {pasted} 谢谢"]
            assert app.buffer.text == ""
            assert not app.drafts.pasted.has_blocks
            assert f"请检查 {pasted} 谢谢" in app.buffer.history.get_strings()

    asyncio.run(scenario())


def test_edited_paste_marker_blocks_submit_until_restored() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(), thread_id="edited-paste",
    )
    pasted = "内容" * PASTED_CONTENT_MIN_CHARS
    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            app.buffer.complete_while_typing = lambda: False
            submitted: list[str] = []
            app.run_dispatch._start_run = lambda text, **_kwargs: submitted.append(text)  # type: ignore[method-assign]
            app.attachments_controller._handle_pasted_text(pasted)
            app.buffer.text = f"[Pasted Content {len(pasted) + 1} chars]"
            app.run_dispatch._submit_buffer("steer")
            assert submitted == []
            assert app.buffer.text == f"[Pasted Content {len(pasted) + 1} chars]"
            assert any(
                "marker was edited or truncated" in getattr(block, "content", "")
                for block in app.state.blocks
            )
            app.buffer.text = f"[Pasted Content {len(pasted)} chars]"
            app.run_dispatch._submit_buffer("steer")
            assert submitted == [pasted]

    asyncio.run(scenario())


def test_attach_gate_considers_pending_vision_model(tmp_path) -> None:
    image_path = tmp_path / "shot.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\nimage")
    settings = Settings(
        llm_profiles=(
            ModelProfile("text", "model-a"),
            ModelProfile("vision", "model-b", input=("text", "image")),
        ),
        llm_default="text",
    )
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(), thread_id="attach-gate", settings=settings,
    )
    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            assert not await app.attachments_controller._attach_path(str(image_path))
            assert "Current or pending model does not support image input" in app.state.status
            runner.request_model_change("vision")
            assert await app.attachments_controller._attach_path(str(image_path))
            assert [ref.filename for ref in app.state.attachments] == ["shot.png"]
            app._io_executor.shutdown(wait=True)

    asyncio.run(scenario())


def test_long_clipboard_text_uses_same_compact_paste_path() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(), thread_id="clipboard-long-paste",
    )
    pasted = "长" * PASTED_CONTENT_MIN_CHARS

    class FakeClipboard:
        def inspect(self):  # type: ignore[no-untyped-def]
            return ClipboardText(pasted)

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            app.buffer.complete_while_typing = lambda: False
            app.attachments_controller.clipboard = FakeClipboard()  # type: ignore[assignment]
            await app.attachments_controller._paste_clipboard()
            assert app.buffer.text == f"[Pasted Content {len(pasted)} chars]"
            assert app.drafts.pasted.expand(app.buffer.text) == pasted
            app._io_executor.shutdown(wait=True)

    asyncio.run(scenario())


def test_clipboard_image_is_not_exported_for_text_model() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(), thread_id="clipboard-gate", settings=Settings(),
    )

    class FakeClipboard:
        exported = False

        def inspect(self):
            return ClipboardImage()

        def export_image(self):
            self.exported = True
            raise AssertionError("export must happen after the capability gate")

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            fake = FakeClipboard()
            app.attachments_controller.clipboard = fake  # type: ignore[assignment]
            await app.attachments_controller._paste_clipboard()
            assert fake.exported is False
            assert "does not support image" in app.state.status
            app._io_executor.shutdown(wait=True)

    asyncio.run(scenario())


def test_cli_waits_for_a_busy_session_and_takes_over(tmp_path) -> None:
    store = SessionStore(tmp_path / "cli-wait.sqlite3")
    holder = AgentRunner(
        model=scripted_model([AIMessage(content="held")]),
        backend=StateBackend(),
        session_store=store,
    )
    holder.invoke("content for the picker")
    target = holder.thread_id
    waiter = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(),
        session_store=store,
    )

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(waiter, input=pipe, output=DummyOutput())
            await _await_cli_io(app.resume_session(target[:8]))
            assert app.sessions.wait_target == target
            assert "Waiting for session" in app.state.status
            assert app.dialogs.current is None

            # Input cannot reach the runner while the wait is active.
            app.buffer.text = "blocked during wait"
            app.run_dispatch._submit_buffer("steer")
            assert waiter.control.pending_steering_count() == 0
            assert app.state.running is False

            holder.close()
            await _await_cli_io(app.sessions.wait_task)
            assert app.sessions.wait_target is None
            assert waiter.thread_id == target
            assert any(getattr(block, "content", "") == "held" for block in app.state.blocks)
            waiter.close()

    asyncio.run(scenario())
    store.close()


def test_cli_esc_cancels_wait_and_returns_to_picker(tmp_path) -> None:
    store = SessionStore(tmp_path / "cli-esc-wait.sqlite3")
    holder = AgentRunner(
        model=scripted_model([AIMessage(content="held")]),
        backend=StateBackend(),
        session_store=store,
    )
    holder.invoke("content for the picker")
    target = holder.thread_id
    waiter = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(),
        session_store=store,
    )

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(waiter, input=pipe, output=DummyOutput())
            await _await_cli_io(app.resume_session(target[:8]))
            assert app.sessions.wait_target == target

            for binding in app.bindings.bindings:
                keys = getattr(binding, "keys", ())
                if keys == ("escape",) or (isinstance(keys, tuple) and keys == ("escape",)):
                    class _E:
                        current_buffer = app.buffer
                    binding.handler(_E())  # type: ignore[misc]
                    break

            assert app.sessions._wait_cancelled is True
            await _await_cli_io(app.sessions.wait_task)
            assert app.sessions.wait_target is None
            # Esc keeps the runner detached and reopens the picker.
            assert waiter._runtime.lease is None
            assert app.dialogs.current is not None
            assert app.dialogs.current.kind == "resume"
            waiter.close()

    asyncio.run(scenario())
    holder.close()
    store.close()


def test_cli_startup_resume_waits_for_a_busy_session(tmp_path) -> None:
    store = SessionStore(tmp_path / "cli-startup-wait.sqlite3")
    holder = AgentRunner(
        model=scripted_model([AIMessage(content="held")]),
        backend=StateBackend(),
        session_store=store,
    )
    holder.invoke("content for the picker")
    target = holder.thread_id
    waiter = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(),
        session_store=store,
    )

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(waiter, input=pipe, output=DummyOutput())
            app.sessions.startup_session_id = target
            await _await_cli_io(app.sessions.start())
            # Startup shares the controller workflow: busy means waiting UI.
            assert app.sessions.wait_target == target
            assert "Waiting for session" in app.state.status

            holder.close()
            await _await_cli_io(app.sessions.wait_task)
            assert app.sessions.wait_target is None
            assert waiter.thread_id == target
            assert any(getattr(block, "content", "") == "held" for block in app.state.blocks)
            waiter.close()

    asyncio.run(scenario())
    store.close()



def test_status_shows_aligned_session_overview(tmp_path) -> None:
    from dataclasses import replace as dc_replace
    from agent.execution.policy import SandboxConfig
    from agent.execution.backend import select_backend

    config = dc_replace(SandboxConfig(workspace=tmp_path), bwrap_path="/bin/true")
    backend = select_backend(config, check=False).backend
    runner = AgentRunner(
        prepared=create_agent(model=scripted_model([AIMessage(content="done")]), backend=backend, skills=[]),
        thread_id="sandbox-status",
    )
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        app.show_status()
        assert app.state.blocks[-1].command_title == "/status"
        status = app.state.blocks[-1].content
        assert "tool_list" not in status
        app.show_help()
        help_panel = app.state.blocks[-1]
        assert help_panel.command_title == "/help"
        assert "Keyboard shortcuts" in help_panel.content and "\nCommands\n" in help_panel.content
        assert "/session" not in help_panel.content
        assert "session" not in app.run_dispatch.command_by_name
        assert "Visit https://github.com/ADaozz/deep_agent_cli to view project." in status
        assert "ChatGPT workspace" not in status
        assert ">_ DeepAgent CLI (v" in status
        assert "Server:              local AgentRuntime" in status
        assert "Session:             sandbox-status" in status
        assert "Permissions:         restricted/ask" in status
        assert "Context window:" in status
        from prompt_toolkit.completion import CompleteEvent
        from prompt_toolkit.document import Document

        assert not list(app.slash_completer.get_completions(Document("/sess"), CompleteEvent()))
        asyncio.run(app.run_dispatch._dispatch_command("/session"))
        assert app.state.blocks[-1].content == "Unknown command: /session"
    runner.close()


@pytest.mark.parametrize("selected", [False, True])
def test_escape_completion_preserves_current_document(selected) -> None:
    from prompt_toolkit.document import Document

    def scenario(app: CliApplication) -> None:
        app.buffer.document = Document("/mod", 4)
        app.buffer.complete_state = CompletionState(app.buffer.document, [Completion("model", start_position=-3)])
        if selected:
            app.buffer.go_to_completion(0)
        before = app.buffer.document
        _escape(app)
        assert app.buffer.complete_state is None
        assert app.buffer.document == before
        assert not app.runner.control.cancel_requested
        app.buffer.insert_text("x")
        assert app.buffer.text == before.text + "x"
        app.buffer.document = Document("/mod", 4)
        app.buffer.complete_state = CompletionState(app.buffer.document, [Completion("model", start_position=-3)])
        tab = next(b for b in app.bindings.bindings if b.keys == ("c-i",))
        class Event:
            current_buffer = app.buffer
        tab.handler(Event())
        assert app.buffer.text.startswith("/model")
        assert app.buffer.complete_state is None

    _with_painted_app("escape-completion", scenario)


@pytest.mark.parametrize("gap,exits", [(0.3, True), (0.7, True), (0.999, True), (1.0, False), (1.2, False)])
def test_ctrl_c_exit_window_boundaries(monkeypatch, gap, exits) -> None:
    from types import SimpleNamespace
    import agent.cli.app as cli_module

    def scenario(app: CliApplication) -> None:
        clock = [0.0]
        monkeypatch.setattr(cli_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
        exited = []
        monkeypatch.setattr(app, "exit", lambda: exited.append(True))
        binding = next(b for b in app.bindings.bindings if b.keys == ("c-c",))
        class Event:
            current_buffer = app.buffer
        app.buffer.text = "draft"
        binding.handler(Event())
        assert not exited and app.buffer.text == ""
        clock[0] = gap
        app.buffer.text = "another draft"
        binding.handler(Event())
        assert bool(exited) is exits
        if not exits:
            assert app.buffer.text == ""
            assert app._last_ctrl_c == gap
            clock[0] += 0.7
            binding.handler(Event())
            assert exited

    _with_painted_app("ctrl-c-boundary", scenario)


def test_context_uses_only_api_input_and_preserves_zero():
    assert format_context_usage({"input_tokens": 0, "total_tokens": 90000}, 128000) == "128k Context · 0.0% used"
    assert format_context_usage({"total_tokens": 90000}, 128000) == "128k Context · Unknown"
    assert format_context_usage({"input_tokens": 1280, "total_tokens": 90000}, 128000) == "128k Context · 1.0% used"


@pytest.mark.parametrize("event_type", ["run_started", "assistant_started", "compaction_finished", "run_cancelled", "run_failed"])
def test_context_lifecycle_preserves_previous_usage(event_type):
    from agent.cli.state import CliState
    state = CliState(usage={"input_tokens": 500})
    state.apply(RunEvent(type=event_type))
    assert state.usage == {"input_tokens": 500}
    state.apply(RunEvent(type="usage", result={"input_tokens": 0}))
    assert state.usage == {"input_tokens": 0}
    state.apply(RunEvent(type="usage", result={}))
    assert state.usage == {"input_tokens": 0}


@pytest.mark.parametrize("usage", [{}, {"output_tokens": 12}, {"total_tokens": 512},
                                   {"input_tokens": None}, {"input_tokens": -1},
                                   {"input_tokens": True}])
def test_context_ignores_usage_without_valid_input_tokens(usage):
    from agent.cli.state import CliState
    state = CliState(usage={"input_tokens": 500, "output_tokens": 10, "total_tokens": 510})
    state.apply(RunEvent(type="usage", result=usage))
    assert state.usage == {"input_tokens": 500, "output_tokens": 10, "total_tokens": 510}
    state.apply(RunEvent(type="usage", result={"input_tokens": 750}))
    assert state.usage == {"input_tokens": 750}


def test_escape_before_worker_starts_cancels_the_dispatched_run() -> None:
    """C16 in the TUI: Esc lands after running=True but before begin_run."""
    import threading

    calls = []

    class CountingModel(type(scripted_model([]))):
        def _generate(self, *args, **kwargs):
            calls.append(1)
            return super()._generate(*args, **kwargs)

    runner = AgentRunner(model=CountingModel(messages=iter([AIMessage(content="never")])),
                         backend=StateBackend(), thread_id="esc-before-start")

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            app.run_view.loop = asyncio.get_running_loop()
            gate = threading.Event()
            blockers = [app._io_executor.submit(gate.wait, 5) for _ in range(2)]
            app.run_dispatch._start_run("dispatched")
            assert app.state.running
            _escape(app)
            _escape(app)
            gate.set()
            for blocker in blockers:
                blocker.result(5)
            await asyncio.wait_for(app.run_view.task, 5)
            assert not app.state.running
            assert app.state.status == "Cancelled"
            assert calls == []
            assert not any("Operation cancelled." in getattr(block, "content", "") for block in app.state.blocks)
            app._io_executor.shutdown(wait=True)

    try:
        asyncio.run(scenario())
    finally:
        runner.close()


def test_repeated_escape_sends_one_cancel_per_run() -> None:
    runner = AgentRunner(model=scripted_model([AIMessage(content="ok")]), backend=StateBackend(),
                         thread_id="esc-once")
    sent = []
    runner.request_cancel = lambda: sent.append(1)  # type: ignore[method-assign]
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        app.state.running = True
        for _ in range(4):
            _escape(app)
        assert sent == [1]
        assert "Cancelling" in app.state.status
        app.run_view.cancel_sent = False
        app.state.running = False
    runner.close()


def test_stale_run_events_do_not_reach_the_current_run() -> None:
    runner = AgentRunner(model=scripted_model([AIMessage(content="ok")]), backend=StateBackend(),
                         thread_id="stale-events")
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        app.run_view.epoch = 2
        app.state.running = True
        app._apply_run_event(RunEvent(type="run_cancelled"), 1)
        app._apply_run_event(RunEvent(type="assistant_delta", content="old run text"), 1)
        assert app.state.running
        assert not any("old run text" in getattr(block, "content", "") for block in app.state.blocks)
        app._apply_run_event(RunEvent(type="assistant_delta", content="current text"), 2)
        assert any(getattr(block, "content", "") == "current text" for block in app.state.blocks)
        # Control events from the UI thread carry no epoch and always apply.
        app._apply_run_event(RunEvent(type="run_cancelling"), None)
        assert app.state.status == "Cancelling…"
    runner.close()


def test_unconfirmed_cancel_cleanup_is_reported() -> None:
    runner = AgentRunner(model=scripted_model([AIMessage(content="ok")]), backend=StateBackend(),
                         thread_id="cancel-unclosed")
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        app.state.running = True
        app.run_events._handle_result(RunResult(status="cancelled", error="Cancelled, but the model request did not confirm it stopped"))
        assert not app.state.running
        assert app.state.status == "Cancel cleanup not confirmed"
        assert any("did not confirm" in getattr(block, "content", "") for block in app.state.blocks)
    runner.close()


def test_removed_tool_argument_aliases_do_not_create_diff_previews() -> None:
    from agent.cli.previews import build_diff_preview

    assert build_diff_preview("edit", {
        "file_path": "/workspace/a.py", "old_text": "old", "new_text": "new",
    }) is None


def test_web_search_preview_does_not_parse_output_for_missing_artifact() -> None:
    from agent.cli.previews import build_web_search_preview

    preview = build_web_search_preview(ToolBlock(
        "search", "web_search", {"query": "example"}, status="completed",
        output="Web search results for: example\n5 results",
    ))
    assert preview.detail == ""


@pytest.mark.parametrize("decision", ["dismiss", "approve", "reject"])
def test_arriving_approval_keeps_typing_and_restores_draft_after_f2(decision) -> None:
    async def scenario() -> None:
        runner = AgentRunner(model=scripted_model([
            AIMessage(content="", tool_calls=[{
                "id": "draft-write", "name": "write",
                "args": {"file_path": "/draft.txt", "content": "hello"},
            }]),
            AIMessage(content="done"),
        ]), backend=StateBackend())
        waiting = runner.invoke("write")
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            task = asyncio.create_task(app.run_async())

            async def wait_until(predicate) -> None:
                for _ in range(300):
                    if predicate():
                        return
                    await asyncio.sleep(0.01)
                raise TimeoutError("approval input did not update")

            try:
                await wait_until(lambda: app.application.is_running)
                pipe.send_text("draft")
                await wait_until(lambda: app.buffer.text == "draft")
                app.run_events._handle_result(waiting)
                assert app.dialogs.current is None
                assert "F2" in app.state.status
                pipe.send_text(" 中文\x1b[D")
                await wait_until(lambda: app.buffer.text == "draft 中文" and app.buffer.cursor_position == 7)
                document = app.buffer.document
                pipe.send_text("\x1bOQ")
                await wait_until(lambda: app.dialogs.current is not None)
                assert app.dialogs.current.kind == "approval"
                assert app.buffer.text == ""
                if decision == "dismiss":
                    pipe.send_text("\x03")
                    await wait_until(lambda: app.dialogs.current is None)
                    assert runner.current_interrupt() is not None
                else:
                    if decision == "approve":
                        pipe.send_text("\x1b[B")
                        await wait_until(lambda: app.dialogs.current.option_index == 1)
                    pipe.send_text("\r")
                    await wait_until(lambda: app.run_view.task is not None and app.run_view.task.done())
                    assert runner.current_interrupt() is None
                assert app.buffer.document == document
                assert app.dialogs.approval_draft is None
            finally:
                app.exit()
                await asyncio.wait_for(task, timeout=3)
                runner.close()

    asyncio.run(scenario())


def test_approval_preserves_pasted_content_and_queues_new_input() -> None:
    async def scenario() -> None:
        runner = AgentRunner(model=scripted_model([
            AIMessage(content="", tool_calls=[{
                "id": "paste-write", "name": "write",
                "args": {"file_path": "/paste.txt", "content": "hello"},
            }]), AIMessage(content="done"),
        ]), backend=StateBackend())
        waiting = runner.invoke("write")
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            try:
                payload = "long pasted content\n" * 100
                app.attachments_controller._handle_pasted_text(payload)
                displayed = app.buffer.text
                assert app.drafts.pasted.has_blocks
                app.run_events._handle_result(waiting)
                assert app.dialogs.current is None
                app.interaction_flow._reopen_pending_interaction()
                app.interaction_flow._finish_interaction(cancelled=True)
                assert app.buffer.text == displayed
                assert app.drafts.pasted.expand(displayed) == payload
                app.run_dispatch._submit_buffer("steer")
                assert runner.control.pending_message_texts() == [payload]
                assert app.buffer.text == ""
                assert app.run_view.task is None
                assert runner.current_interrupt() is not None
                assert "F2" in app.state.status
            finally:
                app._io_executor.shutdown(wait=True)
                runner.close()

    asyncio.run(scenario())


def test_status_metrics_are_compact_indented_and_grouped_by_model_effort():
    runner = AgentRunner(model=scripted_model([AIMessage(content="unused")]), backend=StateBackend(), settings=Settings())
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        app.state.apply(RunEvent(type="run_started"))
        for metrics in [
            {"model": "deepseek-flash", "reasoning_effort": "low", "tps": 75.0, "reasoning_tps": 66.7, "answer_tps": 100.0},
            {"model": "deepseek-flash", "reasoning_effort": "high", "tps": 20.0},
            {"model": "qwen", "tps": 200.0},
        ]:
            app.state.apply(RunEvent(type="model_metrics", result=metrics))
        from agent.cli.ui_context import format_model_metrics
        assert "TPS" not in "".join(value for _, value in app._status_text())
        text = format_model_metrics(app.runner, app.state)
        assert text.startswith("deepseek-flash-low\n  5% low TPS: 75.0")
        assert "\ndeepseek-flash-high\n  5% low TPS: 20.0" in text
        assert "\nqwen\n  5% low TPS: 200.0" in text
        for section in text.split("\n\n"):
            lines = section.splitlines()
            assert len(lines) == 4 and all(line.startswith("  ") for line in lines[1:])
        assert "Prompt Tokens" not in text and "client-observed" not in text and "Duration" not in text
        for label in ("Total Output TPS:", "Reasoning TPS:", "Answer TPS:"):
            assert label not in text
        app.state.apply(RunEvent(type="run_completed"))
        assert not app._status_visible()
        app.show_status_details()
        assert text in app.state.blocks[-1].content


def test_status_tool_usage_table_has_a_column_per_model() -> None:
    runner = AgentRunner(model=scripted_model([]), backend=StateBackend())
    try:
        with create_pipe_input() as pipe:
            from agent.cli.ui_context import format_tool_usage
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            assert format_tool_usage(app.state) == "Tool usage: none yet"
            app.state.load_model_metrics([
                {"model": "deepseek-flash", "reasoning_effort": "low", "tool_calls": ["execute", "read"]},
                {"model": "deepseek-flash", "reasoning_effort": "high", "tool_calls": ["execute", "mcp__docs__search"]},
                {"model": "qwen3.8-max", "reasoning_effort": "default",
                 "tool_calls": ["read", "grep", "start_task", "read_task"]},
                {"model": "glm-5.3", "tps": 10.0},
            ])
            assert format_tool_usage(app.state).splitlines() == [
                "Tool usage",
                "  Tool     deepseek-flash  qwen3.8-max",
                "  execute               2            0",
                "  read                  1            1",
                "  grep                  0            1",
            ]
            app.show_status_details()
            assert format_tool_usage(app.state) in app.state.blocks[-1].content
    finally:
        runner.close()


def test_status_metrics_restore_on_restart_switch_and_clear(tmp_path):
    from agent.sessions.store import SessionStore
    from agent.cli.commands import _clear

    path = tmp_path / "metrics.sqlite3"
    store = SessionStore(path)
    runner = AgentRunner(model=scripted_model([]), backend=StateBackend(), session_store=store, settings=Settings())
    first_id = runner.thread_id
    reports = [{"model": "deepseek-flash", "reasoning_effort": "low", "tps": value} for value in [10.0, 20.0]]
    for report in reports:
        store.append_model_metrics(first_id, report)
    second_id = runner.new_session().id
    store.append_model_metrics(second_id, {"model": "qwen", "tps": 200.0})
    runner.close()
    store.close()
    store = SessionStore(path)
    runner = AgentRunner(model=scripted_model([]), backend=StateBackend(), session_store=store,
                         thread_id=first_id, settings=Settings())
    try:
        with create_pipe_input() as pipe:
            from agent.cli.ui_context import format_model_metrics
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            assert app.state.model_metrics_history == reports
            assert "  Average TPS: 15.0" in format_model_metrics(app.runner, app.state)
            assert "  5% low TPS: 10.0" in format_model_metrics(app.runner, app.state)
            asyncio.run(_clear(app, ""))
            assert app.state.model_metrics_history == reports
            app.sessions.apply_snapshot(runner.switch_session(second_id))
            assert format_model_metrics(app.runner, app.state).startswith("qwen\n")
            assert "  Average TPS: 200.0" in format_model_metrics(app.runner, app.state)
            assert "deepseek" not in format_model_metrics(app.runner, app.state)
            app.sessions.apply_snapshot(runner.switch_session(first_id))
            assert "  Average TPS: 15.0" in format_model_metrics(app.runner, app.state)
            app.sessions.new_session()
            assert app.state.model_metrics_history == []
    finally:
        runner.close()
        store.close()


def test_mcp_logs_use_background_file_and_restore_handlers(capsys, tmp_path) -> None:
    from fastmcp.client.logging import LogMessage, default_log_handler

    runner = AgentRunner(model=scripted_model([AIMessage(content="done")]), backend=StateBackend())
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        app.buffer.text = "unfinished input"
        app._mcp_log_path = tmp_path / "logs" / "mcp.log"
        before = len(app.state.blocks)
        logger = logging.getLogger("fastmcp")
        previous = (logger.handlers[:], logger.propagate)
        with app._capture_runtime_logs():
            handlers = logger.handlers[:]
            with app._capture_runtime_logs():
                asyncio.run(default_log_handler(LogMessage(level="critical", data="server alert")))
            assert logger.handlers == handlers  # UI exit keeps the outer shutdown log scope.
            logging.getLogger("fastmcp.client.auth.oauth").warning("OAuth callback waiting")
            logging.getLogger("mcp").warning("Shutdown cleanup completed")
            assert len(app.state.blocks) == before
            logs = app._mcp_log_path.read_text()
            assert "Received CRITICAL from server: server alert" in logs
            assert "OAuth callback waiting" in logs
            assert "Shutdown cleanup completed" in logs
            assert app.buffer.text == "unfinished input"
        assert (logger.handlers, logger.propagate) == previous
        assert capsys.readouterr().err == ""
    runner.close()


def test_long_chinese_choices_have_one_selected_row_and_no_second_wrap() -> None:
    from prompt_toolkit.formatted_text import to_formatted_text
    from prompt_toolkit import ANSI
    from agent.cli.rendering import render_interaction

    runner = AgentRunner(model=scripted_model([AIMessage(content="done")]), backend=StateBackend())
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        app.dialogs.current = InteractionController.human({"question": "这个标识是什么用途？", "fields": [{
            "id": "purpose", "type": "single_select", "options": [
                {"value": "auth", "label": "是 OAuth 授权码或标识，需要进一步操作", "description": "授权流程里的 code / client_id / session_id，想检查或验证"},
                {"value": "typo", "label": "贴错了，不用理", "description": "忽略这次粘贴，继续之前的任务"},
                {"value": "task", "label": "是另一个任务的输入", "description": "以这个标识执行下一步任务"},
            ],
        }]})
        window = next(w for w in app.application.layout.find_all_windows() if w.content is app.interaction_control)
        assert not window.wrap_lines()
        for index in range(4):
            app.dialogs.current.option_index = index
            fragments = to_formatted_text(ANSI(render_interaction(app.dialogs.current, 40)))
            text = "".join(item[1] for item in fragments)
            assert text.count("→") == 1
            assert "Other:" in text
            assert "Enter confirm" in text
    runner.close()


def test_python_warnings_do_not_overwrite_tui_input(capsys) -> None:
    import warnings

    runner = AgentRunner(model=scripted_model([AIMessage(content="done")]), backend=StateBackend())
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        app.buffer.text = "keep this input"
        previous = warnings.showwarning
        with app._capture_runtime_logs():
            warnings.warn("OAuth cache warning regression", UserWarning)
            assert app.state.blocks[-1].content == "UserWarning: OAuth cache warning regression"
            assert app.buffer.text == "keep this input"
        assert warnings.showwarning is previous
        assert capsys.readouterr().err == ""
    runner.close()


@pytest.mark.parametrize("sig,prints_resume", [(signal.SIGTERM, True), (signal.SIGHUP, False)])
def test_main_dies_from_terminating_signal_after_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys, sig, prints_resume,
) -> None:
    from agent.cli import main as cli_main

    events: list[object] = []

    class FakeRunner:
        def close(self) -> None:
            events.append("close")

    class FakeApp:
        def __init__(self, runner, config_dir=None) -> None:
            self.sessions = SimpleNamespace(startup_session_id=None, open_picker_on_start=False)
            self.terminated_by = None

        @contextmanager
        def _capture_runtime_logs(self):
            yield

        def run(self) -> None:
            self.terminated_by = sig

        def continue_session_message(self) -> str:
            return "resume-hint"

    settings = SimpleNamespace(config_dir=tmp_path, sandbox=SimpleNamespace(workspace=tmp_path))
    monkeypatch.setattr(cli_main, "initialize_user_files", lambda: None)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(cli_main.Settings, "load", staticmethod(lambda: settings))
    monkeypatch.setattr(cli_main, "require_keybindings_outside_workspace", lambda *_: None)
    monkeypatch.setattr(cli_main, "create_runner", lambda _settings: FakeRunner())
    monkeypatch.setattr(cli_main, "CliApplication", FakeApp)
    monkeypatch.setattr(cli_main, "restore_terminal_modes", lambda: events.append("restore"))
    monkeypatch.setattr(cli_main.signal, "signal", lambda s, handler: events.append(("signal", s, handler)))
    monkeypatch.setattr(cli_main.os, "kill", lambda pid, s: events.append(("kill", pid, s)))

    cli_main.main([])

    assert events == [
        "restore", "close", ("signal", sig, signal.SIG_DFL), ("kill", os.getpid(), sig),
    ]
    assert ("resume-hint" in capsys.readouterr().out) is prints_resume


def test_help_shortcuts_status_hint_state_and_docs_mcp_schema_alignment(tmp_path) -> None:
    from pathlib import Path
    import re
    from agent.mcp.config import load_mcp_file
    from agent.tools.execute import _execute_description
    from agent.runtime.permissions import PermissionMode

    # 1. /help lists current shortcuts (Tab, Shift+Tab, Ctrl+Home/End, Ctrl+→/←, panel/queue scroll)
    #    and set_status resets previous panel hints via state flag rather than English prefix matching.
    runner = AgentRunner(model=scripted_model([AIMessage(content="done")]), backend=StateBackend())
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        app.show_help()
        help_text = app.state.blocks[-1].content
        for expected in ("Tab", "Shift+Tab", "Ctrl+Home / End", "Ctrl+→ / Ctrl+←", "overflowing panel"):
            assert expected in help_text

        app.set_status("任意语言的面板提示", transient=False, panel_hint=True)
        assert app._status_is_panel_hint is True
        app.set_status("Transient notice", transient=True)
        assert app._status_before_notice == "Ready"
    runner.close()

    # 2. execute tool description reflects shared /tmp & /home with isolated PID/network namespaces.
    desc = _execute_description(permission=PermissionMode.ASK, workspace_root="/ws")
    assert "share the workspace (/ws), /tmp, /home" in desc
    assert "separate PID and network namespaces" in desc

    # 3. Every JSON example in docs/mcp.md parses cleanly through real load_mcp_file().
    mcp_doc = (Path(__file__).resolve().parent.parent / "docs" / "mcp.md").read_text(encoding="utf-8")
    json_blocks = re.findall(r"```json\n(.*?)\n```", mcp_doc, flags=re.DOTALL)
    assert len(json_blocks) >= 2
    for idx, block in enumerate(json_blocks):
        sample = tmp_path / f"mcp_{idx}.json"
        sample.write_text(block, encoding="utf-8")
        parsed = load_mcp_file(sample)
        assert parsed.fatal is None, (idx, parsed.fatal)
        assert parsed.invalid == {}, (idx, parsed.invalid)


def test_third_party_langchain_logs_and_stderr_do_not_leak_to_terminal(capsys, tmp_path, monkeypatch) -> None:
    import warnings
    from agent.redaction import SecretRef

    runner = AgentRunner(model=scripted_model([AIMessage(content="done")]), backend=StateBackend())
    secret_val = "sk-super-secret-value-12345"
    monkeypatch.setattr(runner, "summary_secrets", lambda: (SecretRef(name="TEST_KEY", value=secret_val),))
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        app.buffer.text = "keep this input"
        app._runtime_log_path = tmp_path / "logs" / "runtime.log"
        before_blocks = len(app.state.blocks)

        root = logging.getLogger()
        prev_root = root.handlers[:]
        prev_last_resort = logging.lastResort
        prev_warn = warnings.showwarning

        openai_logger = logging.getLogger("langchain_openai.chat_models.base")
        cb_logger = logging.getLogger("langchain_core.callbacks.manager")
        prev_cb_handlers = cb_logger.handlers[:]
        prev_cb_propagate = cb_logger.propagate
        explicit_stderr = logging.StreamHandler(sys.stderr)
        cb_logger.handlers = [explicit_stderr]
        cb_logger.propagate = False
        try:
            with app._capture_runtime_logs():
                openai_logger.warning("OpenAI warning with %s", secret_val)
                openai_logger.error("OpenAI validation error")
                cb_logger.warning("Callback error with %s", secret_val)
                warnings.showwarning(
                    "stderr warning regression", UserWarning,
                    "langchain_core/callbacks.py", 12, file=sys.stderr,
                )
                assert app.buffer.text == "keep this input"
                # LangChain logger spam goes to runtime.log, not transcript blocks.
                assert all(
                    "OpenAI warning" not in str(getattr(b, "content", ""))
                    and "Callback error" not in str(getattr(b, "content", ""))
                    for b in app.state.blocks[before_blocks:]
                )
                assert app.state.blocks[-1].content == "UserWarning: stderr warning regression"
            assert root.handlers == prev_root
            assert logging.lastResort is prev_last_resort
            assert cb_logger.handlers == [explicit_stderr]
            assert warnings.showwarning is prev_warn
            captured = capsys.readouterr()
            assert captured.err == ""
            assert captured.out == ""
            log_text = app._runtime_log_path.read_text(encoding="utf-8")
            assert "OpenAI warning" in log_text
            assert "OpenAI validation error" in log_text
            assert "Callback error" in log_text
            assert secret_val not in log_text
            assert "$TEST_KEY" in log_text
        finally:
            cb_logger.handlers = prev_cb_handlers
            cb_logger.propagate = prev_cb_propagate
    runner.close()


def test_live_run_async_captures_stray_stdio_without_desyncing_vt100_scroll(tmp_path) -> None:
    import io
    import re
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.output.vt100 import Vt100_Output
    from prompt_toolkit.utils import get_cwidth
    from agent.cli.state import MessageBlock, ToolBlock

    class Vt100Emulator:
        def __init__(self, cols: int, rows: int) -> None:
            self.cols, self.rows = cols, rows
            self.grid = [[" "] * cols for _ in range(rows)]
            self.cx = self.cy = 0
            self.autowrap = True
            self.scrolled = 0
            self.saved = (0, 0)

        def feed(self, data: str) -> None:
            i, n = 0, len(data)
            while i < n:
                ch = data[i]
                if ch == "\x1b":
                    if i + 1 < n and data[i + 1] == "[":
                        m = re.match(r"\x1b\[(\??[0-9;]*)([A-Za-z])", data[i:])
                        if m:
                            params, cmd = m.group(1), m.group(2)
                            i += m.end()
                            nums = [int(p) for p in params.lstrip("?").split(";") if p.isdigit()]
                            p1 = nums[0] if nums else 0
                            if cmd == "A":
                                self.cy = max(0, self.cy - (p1 or 1))
                            elif cmd == "B":
                                self.cy = min(self.rows - 1, self.cy + (p1 or 1))
                            elif cmd == "C":
                                self.cx = min(self.cols - 1, self.cx + (p1 or 1))
                            elif cmd == "D":
                                self.cx = max(0, self.cx - (p1 or 1))
                            elif cmd in ("H", "f"):
                                r = (nums[0] if len(nums) >= 1 else 1) - 1
                                c = (nums[1] if len(nums) >= 2 else 1) - 1
                                self.cy = max(0, min(self.rows - 1, r))
                                self.cx = max(0, min(self.cols - 1, c))
                            elif cmd == "K":
                                if p1 == 0:
                                    for x in range(self.cx, self.cols):
                                        self.grid[self.cy][x] = " "
                                elif p1 == 1:
                                    for x in range(0, self.cx + 1):
                                        self.grid[self.cy][x] = " "
                                elif p1 == 2:
                                    self.grid[self.cy] = [" "] * self.cols
                            elif cmd == "J":
                                if p1 == 0:
                                    for x in range(self.cx, self.cols):
                                        self.grid[self.cy][x] = " "
                                    for y in range(self.cy + 1, self.rows):
                                        self.grid[y] = [" "] * self.cols
                                elif p1 == 2:
                                    self.grid = [[" "] * self.cols for _ in range(self.rows)]
                            elif cmd == "l" and params == "?7":
                                self.autowrap = False
                            elif cmd == "h" and params == "?7":
                                self.autowrap = True
                            continue
                    elif i + 1 < n and data[i + 1] == "7":
                        self.saved = (self.cx, self.cy)
                        i += 2
                        continue
                    elif i + 1 < n and data[i + 1] == "8":
                        self.cx, self.cy = self.saved
                        i += 2
                        continue
                    elif i + 1 < n and data[i + 1] in ("]", "P", "_"):
                        end = data.find("\x1b\\", i + 2)
                        end2 = data.find("\x07", i + 2)
                        cands = [e for e in (end, end2) if e != -1]
                        if cands:
                            e = min(cands)
                            i = e + (2 if e == end else 1)
                            continue
                    i += 1
                elif ch == "\x08":
                    self.cx = max(0, self.cx - 1)
                    i += 1
                elif ch == "\r":
                    self.cx = 0
                    i += 1
                elif ch == "\n":
                    if self.cy + 1 >= self.rows:
                        self.grid.pop(0)
                        self.grid.append([" "] * self.cols)
                        self.scrolled += 1
                    else:
                        self.cy += 1
                    i += 1
                else:
                    w = max(0, get_cwidth(ch))
                    if w == 0:
                        i += 1
                        continue
                    if self.cx + w > self.cols:
                        if self.autowrap:
                            self.cx = 0
                            if self.cy + 1 >= self.rows:
                                self.grid.pop(0)
                                self.grid.append([" "] * self.cols)
                                self.scrolled += 1
                            else:
                                self.cy += 1
                        else:
                            self.cx = self.cols - w
                    if self.cx < self.cols:
                        if self.grid[self.cy][self.cx] == "" and self.cx > 0:
                            self.grid[self.cy][self.cx - 1] = " "
                        if w == 2 and self.cx + 1 < self.cols and self.grid[self.cy][self.cx + 1] != "":
                            if self.cx + 2 < self.cols and self.grid[self.cy][self.cx + 2] == "":
                                self.grid[self.cy][self.cx + 2] = " "
                        if w == 1 and self.cx + 1 < self.cols and self.grid[self.cy][self.cx + 1] == "":
                            self.grid[self.cy][self.cx + 1] = " "
                        self.grid[self.cy][self.cx] = ch
                        if w == 2 and self.cx + 1 < self.cols:
                            self.grid[self.cy][self.cx + 1] = ""
                    self.cx = min(self.cols - 1, self.cx + w) if not self.autowrap else self.cx + w
                    i += 1

        def lines(self) -> list[str]:
            return ["".join(row).rstrip() for row in self.grid]

    class LiveStdout:
        def __init__(self, target: Vt100Emulator) -> None:
            self._target = target

        def write(self, data: str) -> None:
            self._target.feed(data)

        def flush(self) -> None:
            pass

        def isatty(self) -> bool:
            return True

        def fileno(self) -> int:
            raise io.UnsupportedOperation()

    async def driver() -> None:
        cols, rows = 120, 30
        emu = Vt100Emulator(cols, rows)
        runner = AgentRunner(model=scripted_model([AIMessage(content="ok")]), backend=StateBackend(), thread_id="live-stdio")
        orig_stdout, orig_stderr = sys.stdout, sys.stderr
        try:
            with create_pipe_input() as pipe:
                out = Vt100_Output(LiveStdout(emu), get_size=lambda: Size(rows=rows, columns=cols), term="xterm-256color")
                app = CliApplication(runner, input=pipe, output=out)
                app._runtime_log_path = tmp_path / "logs" / "runtime.log"
                app.buffer.text = "active editor draft"
                app.state.running = True
                app.state.status = "Working…  Esc to cancel"
                for i in range(16):
                    app.state.blocks.append(MessageBlock(kind="user", content=f"Prompt {i}"))
                    app.state.blocks.append(MessageBlock(kind="assistant", content=f"Answer {i} unique body"))
                app.state.blocks.append(ToolBlock("rt", "execute", {"command": "sleep 5"}, output="r1\nr2", artifact={"running": True}, status="running"))

                task = asyncio.create_task(app.run_async())
                await asyncio.sleep(0.15)
                assert sys.stdout is not orig_stdout
                assert sys.stderr is not orig_stderr

                logging.getLogger("langchain_openai.chat_models.base").warning("LangChain chunk warning")
                sys.stderr.write("langchain error\n")
                print("stray stdout")
                pipe.send_text("\x1b[<64;20;15M")
                await asyncio.sleep(0.1)
                pipe.send_text("\x1b[<64;20;15M")
                await asyncio.sleep(0.1)

                scr = app.application.renderer._last_screen
                assert scr is not None
                scr_lines = []
                for y in range(rows):
                    chars, x = [], 0
                    while x < cols:
                        cell = scr.data_buffer[y][x]
                        chars.append(cell.char)
                        x += cell.width or 1
                    scr_lines.append("".join(chars).rstrip())
                emu_lines = emu.lines()
                assert emu.scrolled == 0
                assert emu_lines == scr_lines
                working_rows = [y for y, line in enumerate(emu_lines) if "Working…" in line]
                editor_rows = [y for y, line in enumerate(emu_lines) if "active editor draft" in line]
                assert len(working_rows) == 1
                assert len(editor_rows) == 1
                assert working_rows[0] < editor_rows[0]
                answers = [line.strip() for line in emu_lines if "unique body" in line]
                assert len(answers) == len(set(answers))

                app.application.exit()
                await asyncio.wait_for(task, timeout=2.0)

            assert sys.stdout is orig_stdout
            assert sys.stderr is orig_stderr
            runtime_log = app._runtime_log_path.read_text(encoding="utf-8")
            assert "LangChain chunk warning" in runtime_log
            assert "langchain error" in runtime_log
            assert "stray stdout" in runtime_log
        finally:
            assert sys.stdout is orig_stdout
            assert sys.stderr is orig_stderr
            runner.close()

    asyncio.run(driver())


def test_rich_handler_buffer_writes_mcp_redaction_and_warning_sanitization(capsys, tmp_path, monkeypatch) -> None:
    import io
    import warnings
    from rich.console import Console
    from rich.logging import RichHandler
    from agent.redaction import SecretRef

    runner = AgentRunner(model=scripted_model([AIMessage(content="done")]), backend=StateBackend())
    secret_val = "sk-rich-mcp-secret-98765"
    monkeypatch.setattr(runner, "summary_secrets", lambda: (SecretRef(name="API_TOKEN", value=secret_val),))
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        app._runtime_log_path = tmp_path / "logs" / "runtime.log"
        app._mcp_log_path = tmp_path / "logs" / "mcp.log"

        rich_logger = logging.getLogger("test_third_party.rich_stdio")
        mem_logger = logging.getLogger("test_third_party.rich_memory")
        prev_rich = (rich_logger.handlers[:], rich_logger.propagate)
        prev_mem = (mem_logger.handlers[:], mem_logger.propagate)
        mem_buf = io.StringIO()
        rich_stdio = RichHandler(console=Console(stderr=True))
        rich_mem = RichHandler(console=Console(file=mem_buf))
        rich_logger.handlers = [rich_stdio]
        rich_logger.propagate = False
        mem_logger.handlers = [rich_mem]
        mem_logger.propagate = False
        try:
            with app._capture_runtime_logs():
                assert rich_mem in mem_logger.handlers
                assert rich_stdio not in rich_logger.handlers
                rich_logger.warning("rich stderr leak %s", secret_val)
                mem_logger.warning("in-memory rich log")
                logging.getLogger("mcp").warning("mcp secret %s", secret_val)
                with app._capture_terminal_stdio():
                    zh = "中".encode("utf-8")
                    sys.stderr.buffer.write(b"buf err split " + zh[:1])
                    sys.stderr.buffer.write(zh[1:] + b"\n")
                    sys.stdout.buffer.write(b"buf out line\n")
                    warnings.showwarning(
                        f"\x1b[31mwarn ansi {secret_val}\x1b[0m",
                        UserWarning,
                        "third_party/mod.py",
                        7,
                        file=sys.stderr,
                    )
                app._show_runtime_log(f"\x1b[2Jdirect log {secret_val}")
            assert rich_logger.handlers == [rich_stdio]
            assert mem_logger.handlers == [rich_mem]

            captured = capsys.readouterr()
            assert captured.err == ""
            assert captured.out == ""
            assert "in-memory rich log" in mem_buf.getvalue()

            runtime_text = app._runtime_log_path.read_text(encoding="utf-8")
            assert "rich stderr leak" in runtime_text
            assert "buf err split 中" in runtime_text
            assert "buf out line" in runtime_text
            assert secret_val not in runtime_text
            assert "$API_TOKEN" in runtime_text

            mcp_text = app._mcp_log_path.read_text(encoding="utf-8")
            assert "mcp secret" in mcp_text
            assert secret_val not in mcp_text
            assert "$API_TOKEN" in mcp_text

            warn_block = app.state.blocks[-2].content
            direct_block = app.state.blocks[-1].content
            assert warn_block == "UserWarning: warn ansi $API_TOKEN"
            assert direct_block == "direct log $API_TOKEN"
            assert "\x1b" not in warn_block and "\x1b" not in direct_block
            assert secret_val not in warn_block and secret_val not in direct_block
        finally:
            rich_logger.handlers, rich_logger.propagate = prev_rich
            mem_logger.handlers, mem_logger.propagate = prev_mem
    runner.close()
