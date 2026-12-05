"""Multi-model switch on AgentRunner and CLI /model."""
from __future__ import annotations

import asyncio
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from deepagents.backends import StateBackend
from langchain_core.messages import AIMessage
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.document import Document
from prompt_toolkit.output import DummyOutput

from agent.cli.app import CliApplication
from agent.models.profile import ModelProfile
from agent.bootstrap.config import Settings
from agent.runtime.runner import AgentRunner
from agent.runtime.contracts import RunEvent
from agent.sessions.store import SessionStore
from tests.conftest import profiled_scripted, scripted_model


def _settings_two_models() -> Settings:
    return Settings(
        llm_profiles=(
            ModelProfile(id="alpha", model="model-a", api_key="ka", base_url="http://a/v1"),
            ModelProfile(id="beta", model="model-b", api_key="kb", base_url="http://b/v1"),
        ),
        llm_default="alpha",
    )


def _settings_grouped_models() -> Settings:
    return Settings.from_mapping({"llm": {
        "default": "token-plan/auto",
        "models": {
            "local": {"models": {"qwen-plus": {"model": "qwen3.5-plus"}}},
            "token-plan": {"api": "chat_completions", "models": {
                "auto": {"context_window": "1m"},
                "qwen3.8-max": {"context_window": "128k"},
            }},
        },
    }})


def test_switch_model_defers_rebuild_until_next_invoke() -> None:
    settings = _settings_two_models()
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        settings=settings,
        thread_id="model-thread",
    )
    assert runner.current_model() is not None
    assert runner.current_model().id == "alpha"
    graph_before = runner.prepared.graph
    thread = runner.thread_id
    profile = runner.request_model_change("be")
    assert profile.id == "beta"
    assert runner.thread_id == thread
    assert runner.prepared.graph is graph_before
    assert runner.current_model().model == "model-a"
    assert runner.pending_model().id == "beta"
    with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([AIMessage(content="ok")])):
        assert runner.invoke("hello").status == "completed"
    assert runner.prepared.graph is not graph_before
    assert runner.current_model().model == "model-b"
    assert runner.pending_model() is None


def test_switch_model_deferred_keeps_pending_approval_recoverable() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="", tool_calls=[{
            "id": "old-write", "name": "write",
            "args": {"file_path": "/workspace/old.txt", "content": "old"},
        }]), AIMessage(content="done")]),
        backend=StateBackend(), settings=_settings_two_models(),
    )
    assert runner.invoke("write").status == "waiting_confirmation"
    profile = runner.request_model_change("beta")
    assert profile.id == "beta"
    assert runner.current_model().id == "alpha"
    assert runner.pending_model().id == "beta"
    assert runner.current_interrupt().pending_tools[0]["toolCallId"] == "old-write"
    with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([AIMessage(content="done")])):
        resumed = runner.approve_tool("old-write")
    assert resumed.status == "completed"
    assert resumed.output == "done"
    assert runner.current_model().id == "beta"


def test_deferred_model_switch_waits_for_old_tool_then_uses_new_model() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="", tool_calls=[{
            "id": "write-old", "name": "write",
            "args": {"file_path": "/workspace/old.txt", "content": "old"},
        }])]),
        backend=StateBackend(), settings=_settings_two_models(),
    )
    waiting = runner.invoke("write")
    assert waiting.status == "waiting_confirmation"
    runner.request_model_change("beta")
    assert runner.current_model().id == "alpha"
    with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([AIMessage(content="new model")])):
        events = []
        result = runner.approve_tool("write-old", on_event=events.append)
    assert result.status == "completed"
    assert result.output == "new model"
    assert runner.current_model().id == "beta"
    assert [event.type for event in events].index("tool_completed") < [event.type for event in events].index("runtime_config_applied")


def test_pending_model_survives_restart_and_applies_on_next_invoke(tmp_path: Path) -> None:
    path = tmp_path / "sessions.sqlite3"
    store = SessionStore(path)
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]), backend=StateBackend(),
        settings=_settings_two_models(), session_store=store,
    )
    thread_id = runner.thread_id
    runner.request_model_change("beta")
    assert store.get(thread_id).pending_model_id == "beta"
    runner.close()
    store.close()

    restored_store = SessionStore(path)
    restored = AgentRunner(
        model=scripted_model([AIMessage(content="old")]), backend=StateBackend(),
        settings=_settings_two_models(), session_store=restored_store, thread_id=thread_id,
    )
    assert restored.pending_model().id == "beta"
    with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([AIMessage(content="new")])):
        result = restored.invoke("hello")
    assert result.output == "new"
    assert restored.current_model().id == "beta"
    assert restored_store.get(thread_id).pending_model_id is None
    restored.close()
    restored_store.close()


def test_pending_model_is_scoped_to_session(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions.sqlite3")
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]), backend=StateBackend(),
        settings=_settings_two_models(), session_store=store,
    )
    first = runner.thread_id
    runner.request_model_change("beta")
    second = runner.new_session().id
    assert runner.pending_model() is None
    runner.switch_session(first)
    assert runner.pending_model().id == "beta"
    runner.switch_session(second)
    assert runner.pending_model() is None
    runner.close()
    store.close()


def test_pending_model_failure_keeps_current_and_reports_error() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="old")]), backend=StateBackend(),
        settings=_settings_two_models(),
    )
    runner.request_model_change("beta")
    events = []
    with patch("agent.runtime.runner.build_chat_model", side_effect=RuntimeError("model unavailable")):
        result = runner.invoke("hello", on_event=events.append)
    assert result.output == "old"
    assert runner.current_model().id == "alpha"
    assert runner.pending_model() is None
    assert any(event.type == "runtime_config_failed" and "model unavailable" in event.content for event in events)


def test_internal_config_boundary_can_resume_after_interrupted_apply() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="", tool_calls=[{
            "id": "write-old", "name": "write",
            "args": {"file_path": "/workspace/old.txt", "content": "old"},
        }])]), backend=StateBackend(), settings=_settings_two_models(),
    )
    assert runner.invoke("write").status == "waiting_confirmation"
    runner.request_model_change("beta")
    with patch.object(runner, "_apply_pending_runtime_config", side_effect=RuntimeError("interrupted")):
        with pytest.raises(RuntimeError, match="interrupted"):
            runner.approve_tool("write-old")
    assert runner.current_interrupt().kind.value == "runtime_config_boundary"
    with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([AIMessage(content="recovered")])):
        assert runner.resume_runtime_config().output == "recovered"
    assert runner.current_model().id == "beta"


def test_switch_model_updates_deepagents_compaction_window() -> None:
    from deepagents.middleware.summarization import compute_summarization_defaults

    settings = Settings(
        llm_profiles=(
            ModelProfile(id="small", model="model-a", context_window=128_000),
            ModelProfile(id="large", model="model-b", context_window=1_000_000),
        ),
        llm_default="small",
    )
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(), settings=settings,
    )
    with patch("agent.runtime.runner.build_chat_model",
               side_effect=lambda profile, **_kw: profiled_scripted([AIMessage(content="unused")], profile)):
        for model_id, window in (("large", 1_000_000), ("small", 128_000)):
            runner.request_model_change(model_id)
            assert runner.invoke("go").status == "completed"
            assert runner.prepared.model.profile["max_input_tokens"] == window
            assert compute_summarization_defaults(runner.prepared.model)["trigger"] == ("fraction", 0.85)


def test_switch_model_keeps_in_memory_checkpoint() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="remembered")]),
        backend=StateBackend(), settings=_settings_two_models(),
    )
    assert runner.invoke("keep this").status == "completed"
    saver = runner.prepared.checkpointer
    runner.request_model_change("beta")
    assert runner.prepared.checkpointer is saver
    state = runner.prepared.graph.get_state(runner._thread_config())
    assert [message.content for message in state.values["messages"]][-2:] == ["keep this", "remembered"]
    with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([AIMessage(content="after")])):
        assert runner.invoke("again").status == "completed"
    assert runner.current_model().id == "beta"
    assert runner.prepared.checkpointer is saver
    state = runner.prepared.graph.get_state(runner._thread_config())
    assert [message.content for message in state.values["messages"]][:2] == ["keep this", "remembered"]


def test_switch_model_queues_while_busy() -> None:
    settings = _settings_two_models()
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        settings=settings,
        thread_id="busy-model",
    )
    with runner._operation_lock:
        profile = runner.request_model_change("beta")
    assert profile.id == "beta"
    assert runner.current_model().id == "alpha"
    assert runner.pending_model().id == "beta"


def test_cli_model_prefix_switch() -> None:
    settings = _settings_two_models()
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        settings=settings,
        thread_id="cli-model",
    )

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            app.state.apply(RunEvent(type="usage", result={"total_tokens": 50_000}))
            await app.model_selection.select_model("beta")
            assert app.dialogs.current.kind == "model_reasoning"
            assert app.runner.pending_model() is None
            assert app.dialogs.current.accept("") is True
            with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([AIMessage(content="new")])):
                app.interaction_flow._finish_interaction()
            assert app.runner.current_model().id == "beta"
            assert app.runner.pending_model() is None
            assert app.state.usage == {}
            assert app.state.status == "Model: model-b · default"
            app.show_status()
            assert "pending" not in app.state.status.lower()
            assert runner.invoke("hello", on_event=app.run_events._apply_event).output == "new"
            assert app.runner.current_model().id == "beta"
            assert app.state.usage == {}
            assert not any(getattr(block, "content", "").startswith(("Model:", "Model queued:"))
                           for block in app.state.blocks)

    asyncio.run(scenario())


def test_cli_idle_switch_preserves_pending_approval() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="", tool_calls=[{
            "id": "cli-write", "name": "write",
            "args": {"file_path": "/note.txt", "content": "once"},
        }])]), backend=StateBackend(), settings=_settings_two_models(),
    )
    try:
        assert runner.invoke("write").status == "waiting_confirmation"
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            with patch("agent.runtime.runner.build_chat_model") as build:
                app.model_selection._switch_model("beta")
                build.assert_not_called()
            assert runner.current_model().id == "alpha"
            assert runner.pending_model().id == "beta"
            assert runner.current_interrupt().pending_tools[0]["toolCallId"] == "cli-write"
            assert app.state.status == "Model queued: model-b · default · F2: pending approval"
            applied_notices = []
            def on_event(event):
                app.run_events._apply_event(event)
                if event.type == "runtime_config_applied":
                    applied_notices.append(app.state.status)
            with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([AIMessage(content="done")])):
                result = runner.approve_tool("cli-write", on_event=on_event)
            assert result.status == "completed"
            assert runner.current_model().id == "beta"
            assert applied_notices == ["Model: model-b · default"]
            assert not any(getattr(block, "content", "").startswith(("Model:", "Model queued:"))
                           for block in app.state.blocks)
    finally:
        runner.close()


def test_cli_idle_switch_failure_keeps_current_model() -> None:
    runner = AgentRunner(model=scripted_model([]), backend=StateBackend(), settings=_settings_two_models())
    try:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            with patch("agent.runtime.runner.build_chat_model", side_effect=RuntimeError("build failed")):
                app.model_selection._switch_model("beta")
            assert runner.current_model().id == "alpha"
            assert runner.pending_model() is None
            assert app.state.status == "Model switch failed"
            assert any("build failed" in getattr(block, "content", "") for block in app.state.blocks)
            assert not any(getattr(block, "content", "") == "Model: model-b · default" for block in app.state.blocks)
    finally:
        runner.close()


def test_model_argument_completion_lists_sources_and_model_ids() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(), settings=_settings_grouped_models(),
    )
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        complete = lambda value: list(app.slash_completer.get_completions(Document(value), None))
        assert [item.text for item in complete("/model token-")] == [
            "token-plan", "token-plan/auto", "token-plan/qwen3.8-max",
        ]
        selected = complete("/model token-plan/qwen")[0]
        assert selected.text == "token-plan/qwen3.8-max"
        assert selected.start_position == -len("token-plan/qwen")
        assert complete("/model token-plan/qwen extra") == []


def test_cli_model_picker_displays_only_actual_model_names() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        settings=_settings_two_models(),
        thread_id="cli-model-labels",
    )

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            await app.model_selection.select_model()
            assert app.dialogs.current is not None
            labels = [option["label"] for option in app.dialogs.current.current["options"]]
            assert labels == ["model-a · current", "model-b"]
            assert all("alpha" not in label and "beta" not in label for label in labels)

    asyncio.run(scenario())


def test_cli_model_picker_distinguishes_model_sources() -> None:
    settings = Settings(
        llm_profiles=(
            ModelProfile("local", "qwen3.6-flash", source="Local gateway"),
            ModelProfile("token-plan", "qwen3.6-flash", source="Token Plan"),
        ),
        llm_default="local",
    )
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(), settings=settings,
    )

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            await app.model_selection.select_model()
            assert app.dialogs.current is not None
            labels = [option["label"] for option in app.dialogs.current.current["options"]]
            assert labels == [
                "Local gateway · qwen3.6-flash · current",
                "Token Plan · qwen3.6-flash",
            ]

    asyncio.run(scenario())


def test_cli_grouped_model_picker_selects_source_then_model_and_goes_back() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(), settings=_settings_grouped_models(),
    )

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            await app.model_selection.select_model()
            assert app.dialogs.current is not None and app.dialogs.current.kind == "model_source"
            assert [item["value"] for item in app.dialogs.current.current["options"]] == ["local", "token-plan"]
            assert app.dialogs.current.option_index == 1
            assert app.dialogs.current.accept("") is True
            app.interaction_flow._finish_interaction()
            assert app.dialogs.current is not None and app.dialogs.current.kind == "model"
            assert [item["label"] for item in app.dialogs.current.current["options"]] == ["auto · current", "qwen3.8-max"]
            app.interaction_flow._finish_interaction(cancelled=True)
            assert app.dialogs.current is not None and app.dialogs.current.kind == "model_source"
            assert app.dialogs.current.accept("") is True
            app.interaction_flow._finish_interaction()
            assert app.dialogs.current is not None
            app.dialogs.current.option_index = 1
            assert app.dialogs.current.accept("") is True
            app.interaction_flow._finish_interaction()
            assert app.dialogs.current.kind == "model_reasoning"
            assert runner.pending_model() is None
            assert [item["value"] for item in app.dialogs.current.current["options"]] == ["default"]
            assert app.dialogs.current.accept("") is True
            app.interaction_flow._finish_interaction()
            assert app.dialogs.current is None
            assert runner.current_model().id == "token-plan/qwen3.8-max"
            assert runner.pending_model() is None
            assert runner.context_window() == 128_000

    asyncio.run(scenario())


def test_cli_model_source_arg_opens_group_and_full_id_switches() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(), settings=_settings_grouped_models(),
    )

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            await app.model_selection.select_model("local")
            assert app.dialogs.current is not None and app.dialogs.current.kind == "model"
            assert [item["label"] for item in app.dialogs.current.current["options"]] == ["qwen3.5-plus"]
            assert app.dialogs.current.current["options"][0]["description"] == ""
            app.interaction_flow._finish_interaction(cancelled=True)
            assert app.dialogs.current is not None and app.dialogs.current.kind == "model_source"
            app.interaction_flow._finish_interaction(cancelled=True)
            assert app.dialogs.current is None
            await app.model_selection.select_model("local/qwen-plus")
            assert app.dialogs.current.kind == "model_reasoning"
            assert runner.pending_model() is None
            assert app.dialogs.current.accept("") is True
            app.interaction_flow._finish_interaction()
            assert runner.current_model().id == "local/qwen-plus"
            assert runner.pending_model() is None

    asyncio.run(scenario())


def test_cli_model_queued_while_running() -> None:
    settings = _settings_two_models()
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        settings=settings,
        thread_id="cli-model-run",
    )

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            app.state.running = True
            await app.model_selection.select_model("beta")
            assert app.runner.current_model().id == "alpha"
            assert app.runner.pending_model() is None
            assert app.dialogs.current is None
            assert "Finish the current run" in app.state.status
            with patch("agent.runtime.runner.build_chat_model") as build:
                app.model_selection.cycle_model(delta=1)
                build.assert_not_called()
            assert app.runner.current_model().id == "alpha"
            assert app.runner.pending_model().id == "beta"
            assert app.state.status == "Model queued: model-b · default"

    asyncio.run(scenario())


def test_cli_ctrl_p_cycles_model() -> None:
    settings = _settings_two_models()
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        settings=settings,
        thread_id="cli-model-cycle",
    )
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        assert app.runner.current_model().id == "alpha"
        app.model_selection.cycle_model(delta=1)
        assert app.runner.current_model().id == "beta"
        assert app.runner.pending_model() is None
        app.model_selection.cycle_model(delta=1)
        assert app.runner.pending_model() is None
        assert app.runner.current_model().id == "alpha"
        app.model_selection.cycle_model(delta=-1)
        assert app.runner.current_model().id == "beta"
        assert app.runner.pending_model() is None


def _reasoning_settings() -> Settings:
    return Settings.from_mapping({"llm": {"default": "local/alpha", "models": {
        "local": {"reasoning_efforts": ["none", "low", "high"], "models": {
            "alpha": {}, "beta": {"reasoning_efforts": ["low", "max"]},
        }},
    }}})


def test_cli_three_steps_back_cancel_and_atomic_confirm() -> None:
    runner = AgentRunner(model=scripted_model([]), backend=StateBackend(), settings=_reasoning_settings())

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            await app.model_selection.select_model()
            assert app.dialogs.current.kind == "model_source"
            app.dialogs.current.accept("")
            app.interaction_flow._finish_interaction()
            app.dialogs.current.option_index = 1
            app.dialogs.current.accept("")
            app.interaction_flow._finish_interaction()
            assert app.dialogs.current.kind == "model_reasoning"
            assert runner.pending_model() is None
            app.interaction_flow._finish_interaction(cancelled=True)
            assert app.dialogs.current.kind == "model"
            assert app.dialogs.current.option_index == 1
            app.interaction_flow._finish_interaction(cancelled=True)
            assert app.dialogs.current.kind == "model_source"
            app.interaction_flow._finish_interaction(cancelled=True)
            assert app.dialogs.current is None
            assert runner.pending_model() is None
            await app.model_selection.select_model("local/beta")
            app.dialogs.current.option_index = next(
                i for i, item in enumerate(app.dialogs.current.current["options"]) if item["value"] == "max"
            )
            app.dialogs.current.accept("")
            app.interaction_flow._finish_interaction()
            assert runner.pending_model() is None
            assert runner.pending_reasoning_effort() is None
            assert runner.current_model().id == "local/beta"
            assert runner.reasoning_effort() == "max"
            await app.model_selection.select_model("local/beta")
            assert app.dialogs.current.current["options"][app.dialogs.current.option_index]["value"] == "max"
            app.interaction_flow._finish_interaction(cancelled=True)
            app.interaction_flow._finish_interaction(cancelled=True)
            app.interaction_flow._finish_interaction(cancelled=True)
            await app.model_selection.select_model("local/alpha")
    try:
        asyncio.run(scenario())
    finally:
        runner.close()


def test_same_model_effort_changes_default_and_failure_rollback() -> None:
    runner = AgentRunner(model=scripted_model([]), backend=StateBackend(), settings=_reasoning_settings())
    try:
        original = runner.prepared
        runner.request_model_change("local/alpha", reasoning_effort="low")
        assert runner.pending_model() is None
        assert runner._has_pending_runtime_config()
        assert runner.prepared is original
        with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([])) as build:
            runner._apply_pending_runtime_config()
        assert build.call_args.kwargs["reasoning_effort"] == "low"
        assert runner.reasoning_effort() == "low"
        runner.request_model_change("local/alpha", reasoning_effort="default")
        assert runner.pending_reasoning_effort() == "default"
        with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([])) as build:
            runner._apply_pending_runtime_config()
        assert build.call_args.kwargs["reasoning_effort"] is None
        assert runner.reasoning_effort() == "default"
        before = runner.prepared
        events = []
        runner.request_model_change("local/beta", reasoning_effort="max")
        with patch("agent.runtime.runner.build_chat_model", side_effect=RuntimeError("unavailable")):
            runner._apply_pending_runtime_config(events.append)
        assert runner.prepared is before
        assert runner.current_model().id == "local/alpha"
        assert runner.reasoning_effort() == "default"
        assert not runner._has_pending_runtime_config()
        assert events[0].type == "runtime_config_failed"
        with pytest.raises(ValueError, match="Unsupported reasoning effort"):
            runner.request_model_change("local/beta", reasoning_effort="none")
        assert not runner._has_pending_runtime_config()
    finally:
        runner.close()


@pytest.mark.parametrize('persist_on_first_message', [False, True])
@pytest.mark.parametrize('effort', ['default', 'low', 'max'])
def test_new_session_inherits_effective_model_and_effort(tmp_path, persist_on_first_message, effort):
    with closing(SessionStore(tmp_path / 'inherit.sqlite3')) as store:
        runner = AgentRunner(
            model=scripted_model([]), backend=StateBackend(), settings=_reasoning_settings(),
            session_store=store, persist_on_first_message=persist_on_first_message,
        )
        try:
            with patch('agent.runtime.runner.build_chat_model', return_value=scripted_model([AIMessage(content='done')])):
                runner.request_model_change('local/beta', reasoning_effort=effort)
                runner._apply_pending_runtime_config()
            previous = runner.thread_id
            model = runner._chat_model
            permission = runner.permission_mode()
            runner.request_model_change('local/alpha', reasoning_effort='high')
            with patch('agent.runtime.runner.build_chat_model') as build:
                info = runner.new_session()
                build.assert_not_called()
            assert info.model_id == runner.current_model().id == 'local/beta'
            assert info.reasoning_effort == runner.reasoning_effort() == effort
            assert runner._chat_model is model
            assert runner.permission_mode() is permission
            assert runner.pending_model() is None
            assert runner.pending_reasoning_effort() is None
            assert not runner.thread_has_content()
            if persist_on_first_message:
                assert info.id == previous == ""
                assert store.get(info.id) is None
            else:
                assert info.id != previous
            assert runner.invoke('new conversation').status == 'completed'
            saved = store.get(runner.thread_id)
            assert saved.model_id == 'local/beta' and saved.reasoning_effort == effort
        finally:
            runner.close()


def test_effort_persistence_new_session_same_model_restore_and_restart(tmp_path: Path) -> None:
    path = tmp_path / "efforts.sqlite3"
    store = SessionStore(path)
    runner = AgentRunner(model=scripted_model([]), backend=StateBackend(), settings=_reasoning_settings(), session_store=store)
    first = runner.thread_id
    with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([])) as build:
        runner.request_model_change("local/alpha", reasoning_effort="high")
        runner._apply_pending_runtime_config()
        assert store.get(first).reasoning_effort == "high"
        build.reset_mock()
        second = runner.new_session().id
        assert runner.reasoning_effort() == "high"
        assert store.get(second).reasoning_effort == "high"
        build.assert_not_called()
        runner.request_model_change("local/alpha", reasoning_effort="low")
        runner._apply_pending_runtime_config()
        runner.switch_session(first)
        assert runner.reasoning_effort() == "high"
        assert build.call_args.kwargs["reasoning_effort"] == "high"
        runner.switch_session(second)
        assert runner.reasoning_effort() == "low"
        runner.switch_session(first)
    runner.request_model_change("local/alpha", reasoning_effort="default")
    assert store.get(first).pending_reasoning_effort == "default"
    runner.close()
    store.close()

    store = SessionStore(path)
    with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([])):
        runner = AgentRunner(model=scripted_model([]), backend=StateBackend(), settings=_reasoning_settings(), session_store=store, thread_id=first)
        assert runner.reasoning_effort() == "high"
        assert runner.pending_reasoning_effort() == "default"
        runner._apply_pending_runtime_config()
        assert runner.reasoning_effort() == "default"
        assert store.get(first).pending_reasoning_effort is None
    runner.close()
    store.close()


def test_switching_models_does_not_remember_previous_effort() -> None:
    runner = AgentRunner(model=scripted_model([]), backend=StateBackend(), settings=_reasoning_settings())
    try:
        with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([])):
            runner.request_model_change("local/alpha", reasoning_effort="high")
            runner._apply_pending_runtime_config()
            runner.request_model_change("local/beta")
            runner._apply_pending_runtime_config()
            assert runner.reasoning_effort() == "default"
            runner.request_model_change("local/alpha")
            runner._apply_pending_runtime_config()
            assert runner.reasoning_effort() == "default"
    finally:
        runner.close()


def test_restore_invalid_saved_effort_and_pending_effort(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "invalid.sqlite3")
    info = store.create_session(model_id="local/beta")
    store.touch(info.id, reasoning_effort="none")
    store.set_pending_config(info.id, model_id=None, permission_mode=None, reasoning_effort="high")
    runner = AgentRunner(model=scripted_model([]), backend=StateBackend(), settings=_reasoning_settings(), session_store=store)
    try:
        runner.switch_session(info.id)
        assert runner.reasoning_effort() == "default"
        events = []
        with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([])):
            runner._apply_pending_runtime_config(events.append)
        assert runner.reasoning_effort() == "default"
        assert any(event.type == "runtime_config_failed" for event in events)
        assert store.get(info.id).reasoning_effort == "default"
    finally:
        runner.close()
        store.close()


def test_old_pending_model_without_effort_resets_to_default(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "old-pending.sqlite3")
    runner = AgentRunner(model=scripted_model([]), backend=StateBackend(), settings=_reasoning_settings(), session_store=store)
    try:
        with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([])):
            runner.request_model_change("local/alpha", reasoning_effort="high")
            runner._apply_pending_runtime_config()
        runner.configuration.pending_model_id = "local/beta"
        runner.configuration.pending_reasoning_effort = None
        with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([])) as build:
            runner._apply_pending_runtime_config()
        assert runner.current_model().id == "local/beta"
        assert runner.reasoning_effort() == "default"
        assert build.call_args.kwargs["reasoning_effort"] is None
    finally:
        runner.close()
        store.close()


def test_apply_pending_config_if_idle_does_not_borrow_a_held_lock() -> None:
    settings = _settings_two_models()
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        settings=settings,
        thread_id="idle-boundary",
    )
    try:
        with runner._operation_lock:
            runner.request_model_change("beta")
            assert runner.apply_pending_config_if_idle(lock_timeout=0.01) is False
            assert runner.current_model().id == "alpha"
        with patch("agent.runtime.runner.build_chat_model", return_value=scripted_model([])):
            assert runner.apply_pending_config_if_idle() is True
        assert runner.current_model().id == "beta"
        assert runner.pending_model() is None
    finally:
        runner.close()


def test_apply_pending_config_rejects_a_closed_runner_and_keeps_the_lock() -> None:
    settings = _settings_two_models()
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        settings=settings,
        thread_id="closed-boundary",
    )
    runner.request_model_change("beta")
    runner.close()
    with pytest.raises(RuntimeError, match="closed"):
        runner.apply_pending_config_if_idle()
    assert runner.pending_model().id == "beta"


def test_apply_pending_config_leaves_pending_changes_while_interrupted(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings_two_models()
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        settings=settings,
        thread_id="interrupt-boundary",
    )
    try:
        runner.request_model_change("beta")
        monkeypatch.setattr(runner, "current_interrupt", lambda: object())
        assert runner.apply_pending_config_if_idle() is False
        assert runner.pending_model().id == "beta"
        assert runner.current_model().id == "alpha"
        assert runner._operation_lock.acquire(blocking=False)
        runner._operation_lock.release()
    finally:
        runner.close()


def test_apply_pending_config_releases_the_lock_when_apply_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings_two_models()
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        settings=settings,
        thread_id="apply-error",
    )
    try:
        def explode(_handler: object = None) -> None:
            raise RuntimeError("apply failed")

        monkeypatch.setattr(runner, "_apply_pending_runtime_config", explode)
        with pytest.raises(RuntimeError, match="apply failed"):
            runner.apply_pending_config_if_idle()
        assert runner._operation_lock.acquire(blocking=False)
        runner._operation_lock.release()
    finally:
        runner.close()


def test_cli_package_does_not_acquire_the_runner_operation_lock() -> None:
    offenders = [
        str(path)
        for path in Path("agent/cli").rglob("*.py")
        if "_operation_lock" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []



@pytest.mark.parametrize('api', ['responses', 'chat_completions'])
@pytest.mark.parametrize('child_effort', ['default', None, 'high'])
def test_subagent_effort_stays_independent_after_main_model_switch(api, child_effort, tmp_path, monkeypatch):
    import agent.bootstrap.factory as factory
    from agent.subagents.configuration import SubAgentConfig
    from agent.models.client import build_chat_model
    from agent.models.stream_lifecycle import close_model_http_clients
    from agent.execution.backend import BackendSelection
    from agent.execution.types import ExecutionMode
    from tests.model_stream_server import ScriptedSSEServer, Turn
    def task_call(identity):
        return {'id': identity, 'name': 'start_task', 'args': {
            'description': identity}}
    turns = [Turn(tool_calls=[task_call('first')]), Turn(text='first child'), Turn(text='first parent'),
             Turn(tool_calls=[task_call('second')]), Turn(text='second child'), Turn(text='second parent')]
    with ScriptedSSEServer(api, turns) as server:
        profiles = tuple(ModelProfile(identity, f'{identity}-model', api=api, base_url=server.base_url,
                         reasoning_efforts=('low', 'high'), max_retries=0) for identity in ('alpha', 'beta'))
        cfg = Settings(config_dir=tmp_path, llm_profiles=profiles, llm_default='alpha',
                       subagents=SubAgentConfig(reasoning_effort=child_effort))
        first_model = build_chat_model(profiles[0], reasoning_effort='high')
        children = []
        def build_child(profile, **kwargs):
            model = build_chat_model(profile, **kwargs)
            children.append(model)
            return model
        monkeypatch.setattr(factory, 'build_chat_model', build_child)
        monkeypatch.setattr(factory, 'select_backend', lambda cfg: BackendSelection(StateBackend(), ExecutionMode.SANDBOXED))
        runner = AgentRunner(model=first_model, settings=cfg)
        runner.request_permission_change('allow')
        try:
            assert runner.invoke('first').output == 'first parent'
            runner.request_model_change('beta', reasoning_effort='low')
            assert runner.invoke('second').output == 'second parent'
            assert len(server.connections) == 6
            for index, identity in [(1, 'alpha'), (4, 'beta')]:
                body = server.connections[index].body
                assert body['model'] == f'{identity}-model'
                if child_effort == 'high':
                    assert (body['reasoning']['effort'] if api == 'responses' else body['reasoning_effort']) == 'high'
                elif api == 'responses':
                    assert 'effort' not in (body.get('reasoning') or {})
                else:
                    assert 'reasoning_effort' not in body
            first, second = server.connections[0].body, server.connections[3].body
            if api == 'responses':
                assert first['reasoning']['effort'] == 'high' and second['reasoning']['effort'] == 'low'
            else:
                assert first['reasoning_effort'] == 'high' and second['reasoning_effort'] == 'low'
            assert [model._deep_agent_model_id for model in children] == ['alpha', 'beta']
            assert all(model.http_client.is_closed and model.http_async_client.is_closed for model in children)
        finally:
            runner.close()
            close_model_http_clients(first_model)
            if runner.prepared.model is not first_model:
                close_model_http_clients(runner.prepared.model)
