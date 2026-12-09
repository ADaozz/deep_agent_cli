"""Permission mode ask/allow on AgentRunner and CLI /permission."""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import pytest
from deepagents.backends import StateBackend
from langchain_core.messages import AIMessage
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.document import Document
from prompt_toolkit.output import DummyOutput

from agent.cli.app import CliApplication
from agent.cli.interactions import InteractionController
from agent.execution.policy import SandboxConfig
from agent.bootstrap.factory import create_agent
from tests.example_tools import build_example_tools
from agent.execution.network import network_requested
from agent.execution.network import get_execute_network
from agent.tools.execute import build_execute_tool
from deepagents.backends.protocol import ExecuteResponse, SandboxBackendProtocol
from agent.mcp.contracts import host_interrupt_on
from agent.runtime.permissions import (
    ask_interrupt_on,
    AUTO_FALLBACK_REASON,
    PERMISSION_ALLOW_WARNING,
    PermissionMode,
    allow_mode_available,
    host_decision_rule,
    interrupt_on_for_mode,
    parse_permission_mode,
    permission_available,
    permission_completion_description,
    permission_mode_label,
    permission_mode_from_interrupt_on,
    permission_unavailable_reason,
)
from agent.tools.catalog import (
    FILE_MUTATION_TOOLS,
    FILESYSTEM_TOOL_NAMES,
    NATIVE_TOOL_NAMES,
    SIDE_EFFECT_TOOLS,
    SSH_TRANSFER_TOOLS,
    WEB_TOOLS,
)
from agent.bootstrap.factory import DEFAULT_FS_TOOLS
from agent.runtime.runner import AgentRunner
from agent.runtime.contracts import RunEvent
from agent.execution.backend import BackendSelection, select_backend
from agent.execution.types import ExecutionMode, SandboxUnavailableError
from tests.conftest import scripted_model


def test_parse_permission_modes() -> None:
    assert parse_permission_mode("ask") is PermissionMode.ASK
    assert parse_permission_mode("all-approve") is None
    assert parse_permission_mode("allow") is PermissionMode.ALLOW
    assert parse_permission_mode("yolo") is None
    assert parse_permission_mode("nope") is None


def test_interrupt_on_for_modes() -> None:
    ask = interrupt_on_for_mode(PermissionMode.ASK)
    assert ask is not None
    assert "send_email" not in ask
    assert ask["execute"] == {"allowed_decisions": ["approve", "reject"]}
    assert ask["web_search"] == {"allowed_decisions": ["approve", "reject"]}
    assert ask["web_fetch"] == {"allowed_decisions": ["approve", "reject"]}
    assert "when" not in ask["execute"]
    assert interrupt_on_for_mode(PermissionMode.ALLOW) == {}


def test_mcp_approval_rules_are_part_of_the_global_permission_mode() -> None:
    assert permission_mode_from_interrupt_on({"mcp_add": True}) is PermissionMode.ASK
    assert permission_mode_from_interrupt_on({"mcp__local__echo": True}) is PermissionMode.ASK
    assert permission_mode_from_interrupt_on({}) is PermissionMode.ALLOW


def test_allow_only_for_sandboxed() -> None:
    assert allow_mode_available(ExecutionMode.SANDBOXED)
    assert not allow_mode_available(ExecutionMode.CUSTOM)


def test_permission_availability_is_shared() -> None:
    assert permission_available(
        PermissionMode.ASK, execution_mode=ExecutionMode.CUSTOM, has_deepseek_key=False,
    )
    assert permission_unavailable_reason(
        PermissionMode.ALLOW, execution_mode=ExecutionMode.CUSTOM, has_deepseek_key=True,
    )
    assert permission_unavailable_reason(
        PermissionMode.AUTO, execution_mode=ExecutionMode.SANDBOXED, has_deepseek_key=False,
    ) == AUTO_FALLBACK_REASON
    assert permission_available(
        PermissionMode.AUTO, execution_mode=ExecutionMode.SANDBOXED, has_deepseek_key=True,
    )
    assert permission_completion_description("auto")
    assert permission_completion_description("unknown-mode") == "Permission mode"


def test_tool_catalog_drives_ask_interrupt_and_native_reserved() -> None:
    assert SIDE_EFFECT_TOOLS <= NATIVE_TOOL_NAMES
    assert FILE_MUTATION_TOOLS | WEB_TOOLS | SSH_TRANSFER_TOOLS | {"execute", "write_stdin"} == SIDE_EFFECT_TOOLS
    for name in SIDE_EFFECT_TOOLS:
        assert name in ask_interrupt_on()
    assert "read" in NATIVE_TOOL_NAMES
    assert "read" not in SIDE_EFFECT_TOOLS
    assert "request_human_input" in NATIVE_TOOL_NAMES
    assert "compact_conversation" in NATIVE_TOOL_NAMES
    assert DEFAULT_FS_TOOLS == list(FILESYSTEM_TOOL_NAMES)
    assert FILESYSTEM_TOOL_NAMES == ("ls", "read", "write", "edit", "delete")


def test_host_decision_rules_do_not_share_mutable_lists() -> None:
    left = host_decision_rule()
    right = host_decision_rule()
    assert left == right and left is not right
    assert left["allowed_decisions"] is not right["allowed_decisions"]
    left["allowed_decisions"].append("edit_without_approval")
    assert right["allowed_decisions"] == ["approve", "reject"]

    first = ask_interrupt_on()
    second = ask_interrupt_on()
    assert first == second and first is not second
    assert first["execute"]["allowed_decisions"] is not second["execute"]["allowed_decisions"]
    first["execute"]["allowed_decisions"].clear()
    assert ask_interrupt_on()["execute"]["allowed_decisions"] == ["approve", "reject"]
    assert interrupt_on_for_mode(PermissionMode.ASK) == ask_interrupt_on()

    mcp = host_interrupt_on(["mcp__demo__echo"])
    mcp["mcp_add"]["allowed_decisions"].append("extra")
    other = host_interrupt_on(["mcp__demo__echo"])
    assert other["mcp_add"]["allowed_decisions"] == ["approve", "reject"]
    assert other["mcp__demo__echo"]["allowed_decisions"] is not mcp["mcp__demo__echo"]["allowed_decisions"]


def test_network_requested_truthy() -> None:
    assert network_requested({"network": True})
    assert network_requested({"network": "true"})
    assert not network_requested({"network": False})
    assert not network_requested({})


def test_allow_mode_texts_call_out_open_network() -> None:
    assert "network" in PERMISSION_ALLOW_WARNING.lower()
    assert "network" in permission_mode_label(PermissionMode.ALLOW).lower()
    assert "network" not in permission_mode_label(PermissionMode.ASK).lower()


def test_execute_network_setting_is_scoped_to_one_call() -> None:
    seen: list[bool] = []

    class Backend:
        def execute(self, command: str, *, timeout: int | None = None, **_kwargs) -> ExecuteResponse:
            seen.append(get_execute_network())
            return ExecuteResponse(command, 0, False)

    execute = build_execute_tool(Backend())  # type: ignore[arg-type]
    assert execute.invoke({"command": "first", "network": True}) == "first"
    assert execute.invoke({"command": "second"}) == "second"
    assert seen == [True, False]
    assert not get_execute_network()


def test_execute_tool_network_by_default_applies_without_declaration() -> None:
    seen: list[bool] = []

    class Backend:
        def execute(self, command: str, *, timeout: int | None = None, **_kwargs) -> ExecuteResponse:
            seen.append(get_execute_network())
            return ExecuteResponse(command, 0, False)

    execute = build_execute_tool(Backend(), permission=PermissionMode.ALLOW)  # type: ignore[arg-type]
    assert execute.invoke({"command": "one"}) == "one"
    assert execute.invoke({"command": "two", "network": False}) == "two"
    assert seen == [True, True]
    assert not get_execute_network()


def test_runner_defaults_to_ask() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        thread_id="perm-default",
    )
    assert runner.permission_mode() is PermissionMode.ASK
    assert runner.prepared.interrupt_on == ask_interrupt_on()
    assert runner.prepared.execution_mode is ExecutionMode.CUSTOM


def test_custom_interrupt_mapping_is_applied() -> None:
    prepared = create_agent(
        model=scripted_model([
            AIMessage(content="", tool_calls=[{"id": "lookup-1", "name": "lookup_docs", "args": {"query": "x"}}]),
            AIMessage(content="done"),
        ]), backend=StateBackend(), extra_tools=build_example_tools(),
        interrupt_on={"lookup_docs": True},
    )
    runner = AgentRunner(prepared=prepared)
    assert prepared.interrupt_on == {**ask_interrupt_on(), "lookup_docs": True}
    waiting = runner.invoke("look up")
    assert waiting.status == "waiting_confirmation"
    assert waiting.pending_tool_calls[0]["name"] == "lookup_docs"


def test_custom_approval_survives_permission_round_trip() -> None:
    with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)):
        prepared = create_agent(
            model=scripted_model([AIMessage(content="a"), AIMessage(content="b")]),
            interrupt_on={"lookup_docs": True},
        )
        runner = AgentRunner(prepared=prepared)
        runner.request_permission_change("allow")
        assert runner.pending_permission_mode() is PermissionMode.ALLOW
        assert runner.prepared.interrupt_on == {**ask_interrupt_on(), "lookup_docs": True}
        assert runner.invoke("x").status == "completed"
        assert runner.prepared.interrupt_on == {}
        runner.request_permission_change("ask")
        assert runner.invoke("y").status == "completed"
        assert runner.prepared.interrupt_on == {**ask_interrupt_on(), "lookup_docs": True}


def test_deferred_allow_keeps_existing_approval_and_applies_before_next_model() -> None:
    messages = [
        AIMessage(content="", tool_calls=[{"id": "old-write", "name": "write",
                                          "args": {"file_path": "/workspace/old.txt", "content": "old"}}]),
        AIMessage(content="", tool_calls=[{"id": "new-write", "name": "write",
                                          "args": {"file_path": "/workspace/new.txt", "content": "new"}}]),
        AIMessage(content="done"),
    ]
    with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)):
        runner = AgentRunner(prepared=create_agent(model=scripted_model(messages)), thread_id="deferred-allow")
        waiting = runner.invoke("write")
        assert waiting.status == "waiting_confirmation"
        runner.request_permission_change("allow")
        assert runner.permission_mode() is PermissionMode.ASK
        assert runner.current_interrupt().pending_tools[0]["toolCallId"] == "old-write"
        events = []
        resumed = runner.approve_tool("old-write", on_event=events.append)
    assert resumed.status == "completed"
    assert resumed.output == "done"
    assert runner.permission_mode() is PermissionMode.ALLOW
    assert runner.pending_permission_mode() is None
    assert [event.type for event in events].count("runtime_config_applied") == 1
    assert [event.tool_call_id for event in events if event.type == "tool_completed"] == ["old-write", "new-write"]


def test_cli_allow_confirm_stays_when_approval_arrives() -> None:
    async def scenario() -> None:
        with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)):
            runner = AgentRunner(prepared=create_agent(model=scripted_model(_execute_messages("new-execute"))))
            with create_pipe_input() as pipe:
                app = CliApplication(runner, input=pipe, output=DummyOutput())
                await app.access_selection.select_permission("allow")
                confirm = app.dialogs.current
                assert confirm is not None and confirm.kind == "permission_confirm"
                waiting = runner.invoke("run")
                assert waiting.status == "waiting_confirmation"
                app.run_events._apply_event(RunEvent(type="interaction_requested", result=waiting))
                app.run_events._handle_result(waiting)
                assert app.dialogs.current is confirm
                assert app.dialogs.deferred is None
                assert app.state.status == "Type ALLOW to confirm · Esc cancel · approval pending · F2"
                assert any(
                    "This ALLOW prompt stays open" in getattr(block, "content", "")
                    for block in app.state.blocks
                )
                assert runner.permission_mode() is PermissionMode.ASK
                assert runner.pending_permission_mode() is None

                assert app.interaction_flow._reopen_pending_interaction_preserving_allow()
                assert app.dialogs.current is not None and app.dialogs.current.kind == "approval"
                assert app.dialogs.deferred is confirm
                app.interaction_flow._finish_interaction(cancelled=True)
                assert app.dialogs.current is confirm
                assert app.dialogs.deferred is None
                assert "approval pending" in app.state.status

                assert confirm.accept("ALLOW")
                app.interaction_flow._finish_interaction()
                assert runner.permission_mode() is PermissionMode.ASK
                assert runner.pending_permission_mode() is PermissionMode.ALLOW
                assert app.dialogs.current is not None and app.dialogs.current.kind == "approval"
                assert runner.current_interrupt().pending_tools[0]["toolCallId"] == "new-execute"

    asyncio.run(scenario())


def test_cli_allow_confirm_cancel_and_wrong_token_reopen_approval() -> None:
    async def scenario() -> None:
        with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)):
            runner = AgentRunner(prepared=create_agent(model=scripted_model(_execute_messages("cancel-execute"))))
            with create_pipe_input() as pipe:
                app = CliApplication(runner, input=pipe, output=DummyOutput())
                await app.access_selection.select_permission("allow")
                waiting = runner.invoke("run")
                app.run_events._handle_result(waiting)
                app.interaction_flow._finish_interaction(cancelled=True)
                assert runner.pending_permission_mode() is None
                assert any("ALLOW mode cancelled" in getattr(block, "content", "") for block in app.state.blocks)
                assert app.dialogs.current is not None and app.dialogs.current.kind == "approval"
                assert runner.current_interrupt().pending_tools[0]["toolCallId"] == "cancel-execute"

            runner = AgentRunner(prepared=create_agent(model=scripted_model(_execute_messages("wrong-execute"))))
            with create_pipe_input() as pipe:
                app = CliApplication(runner, input=pipe, output=DummyOutput())
                await app.access_selection.select_permission("allow")
                confirm = app.dialogs.current
                assert confirm is not None
                waiting = runner.invoke("run")
                app.run_events._handle_result(waiting)
                assert confirm.accept("yes")
                app.interaction_flow._finish_interaction()
                assert runner.permission_mode() is PermissionMode.ASK
                assert runner.pending_permission_mode() is None
                assert any("ALLOW not enabled" in getattr(block, "content", "") for block in app.state.blocks)
                assert app.dialogs.current is not None and app.dialogs.current.kind == "approval"

    asyncio.run(scenario())


def test_cli_allow_queue_prompt_preserves_old_approval() -> None:
    async def scenario() -> None:
        with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)):
            runner = AgentRunner(prepared=create_agent(model=scripted_model(_execute_messages("old-execute"))))
            waiting = runner.invoke("run")
            with create_pipe_input() as pipe:
                app = CliApplication(runner, input=pipe, output=DummyOutput())
                app.run_events._handle_result(waiting)
                app.interaction_flow._finish_interaction(cancelled=True)
                await app.access_selection.select_permission("allow")
                assert app.dialogs.current is not None and app.dialogs.current.kind == "permission_confirm"
                assert app.dialogs.current.accept("ALLOW")
                app.interaction_flow._finish_interaction()
                assert runner.permission_mode() is PermissionMode.ASK
                assert runner.pending_permission_mode() is PermissionMode.ALLOW
                assert runner.current_interrupt().pending_tools[0]["toolCallId"] == "old-execute"
                assert any("Existing approval remains under ask; press F2" in getattr(block, "content", "")
                           for block in app.state.blocks)

    asyncio.run(scenario())


def test_permission_argument_completion_follows_available_modes() -> None:
    runner = AgentRunner(model=scripted_model([AIMessage(content="unused")]), backend=StateBackend())
    with create_pipe_input() as pipe:
        app = CliApplication(runner, input=pipe, output=DummyOutput())
        complete = lambda value: list(app.slash_completer.get_completions(Document(value), None))
        assert [item.text for item in complete("/permission ")] == ["ask"]
        assert complete("/permission al") == []
    with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)):
        sandboxed = AgentRunner(prepared=create_agent(model=scripted_model([AIMessage(content="unused")])))
        with create_pipe_input() as pipe:
            app = CliApplication(sandboxed, input=pipe, output=DummyOutput())
            values = list(app.slash_completer.get_completions(Document("/permission al"), None))
            assert [item.text for item in values] == ["allow"]
            assert values[0].start_position == -2


def test_set_permission_mode_queues_while_busy() -> None:
    with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)):
        runner = AgentRunner(prepared=create_agent(model=scripted_model([AIMessage(content="unused")])))
    with runner._operation_lock:
        mode = runner.request_permission_change(PermissionMode.ALLOW)
    assert mode is PermissionMode.ALLOW
    assert runner.permission_mode() is PermissionMode.ASK
    assert runner.pending_permission_mode() is PermissionMode.ALLOW


def test_set_permission_mode_deferred_keeps_pending_approval_recoverable() -> None:
    messages = _execute_messages("old-legacy")
    with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)):
        runner = AgentRunner(prepared=create_agent(model=scripted_model(messages)), thread_id="legacy-allow")
    assert runner.invoke("run").status == "waiting_confirmation"
    runner.request_permission_change("allow")
    assert runner.permission_mode() is PermissionMode.ASK
    assert runner.pending_permission_mode() is PermissionMode.ALLOW
    assert runner.current_interrupt().pending_tools[0]["toolCallId"] == "old-legacy"
    with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)):
        resumed = runner.approve_tool("old-legacy")
    assert resumed.status == "completed"
    assert resumed.output == "done"
    assert runner.permission_mode() is PermissionMode.ALLOW
    assert runner.pending_permission_mode() is None


def _execute_messages(call_id: str, *, network: bool = False, final: str = "done") -> list[AIMessage]:
    args: dict = {"command": "printf net" if network else "printf ok"}
    if network:
        args["network"] = True
    return [
        AIMessage(content="", tool_calls=[{
            "id": call_id,
            "name": "execute",
            "args": args,
        }]),
        AIMessage(content=final),
    ]


def _custom_runner(tmp_path: Path, messages: list, *, thread_id: str) -> AgentRunner:
    from tests.host_command import HostCommandBackend

    config = SandboxConfig(workspace=tmp_path, bwrap_path="/missing/bwrap")
    return AgentRunner(
        model=scripted_model(messages),
        backend=HostCommandBackend(tmp_path),
        sandbox_config=config,
        thread_id=thread_id,
    )


def test_missing_bwrap_does_not_fall_back(tmp_path: Path) -> None:
    config = SandboxConfig(workspace=tmp_path, bwrap_path="/missing/bwrap")
    with pytest.raises(SandboxUnavailableError, match="Sandboxing is required"):
        select_backend(config)


def _sandboxed_runner(tmp_path: Path, messages: list, *, thread_id: str) -> AgentRunner:
    config = SandboxConfig(workspace=tmp_path)
    try:
        selected = select_backend(config)
    except SandboxUnavailableError as exc:
        import os
        if os.environ.get("REQUIRE_BWRAP_TEST"):
            pytest.fail(str(exc))
        pytest.skip(f"UNSUPPORTED SANDBOX ENVIRONMENT [{exc.kind}]: {exc}")
    if selected.mode is not ExecutionMode.SANDBOXED:
        pytest.fail("Expected sandbox isolation; no fallback is permitted in this test")
    runner = AgentRunner(
        model=scripted_model(messages),
        sandbox_config=config,
        thread_id=thread_id,
    )
    assert runner.prepared.execution_mode is ExecutionMode.SANDBOXED
    return runner


@pytest.mark.sandbox
def test_sandboxed_ask_execute_without_network_interrupts(tmp_path: Path) -> None:
    runner = _sandboxed_runner(tmp_path, _execute_messages("ex-sb-ask"), thread_id="sb-ask-off")
    waiting = runner.invoke("run")
    assert waiting.status == "waiting_confirmation"
    assert waiting.pending_tool_calls[0]["name"] == "execute"
    assert not network_requested(waiting.pending_tool_calls[0].get("args") or {})
    resumed = runner.approve_tool("ex-sb-ask")
    assert resumed.status == "completed"


@pytest.mark.sandbox
def test_sandboxed_ask_execute_with_network_interrupts(tmp_path: Path) -> None:
    runner = _sandboxed_runner(
        tmp_path, _execute_messages("ex-sb-net", network=True, final="online"), thread_id="sb-ask-net",
    )
    waiting = runner.invoke("need net")
    assert waiting.status == "waiting_confirmation"
    call = waiting.pending_tool_calls[0]
    assert call["name"] == "execute"
    assert network_requested(call.get("args") or {})
    ui = InteractionController.approval([call])
    assert "Network access: internet, localhost and LAN" in ui.question
    resumed = runner.approve_tool("ex-sb-net")
    assert resumed.status == "completed"
    assert resumed.output == "online"


@pytest.mark.sandbox
def test_sandboxed_allow_execute_without_network_runs(tmp_path: Path) -> None:
    runner = _sandboxed_runner(tmp_path, _execute_messages("ex-sb-allow"), thread_id="sb-allow-off")
    runner.request_permission_change(PermissionMode.ALLOW)
    result = runner.invoke("run")
    assert result.status == "completed"


@pytest.mark.sandbox
def test_sandboxed_allow_execute_with_network_runs(tmp_path: Path) -> None:
    runner = _sandboxed_runner(
        tmp_path, _execute_messages("ex-sb-allow-net", network=True, final="online"), thread_id="sb-allow-net",
    )
    runner.request_permission_change(PermissionMode.ALLOW)
    result = runner.invoke("need net")
    assert result.status == "completed"
    assert result.output == "online"


class _RecordingSandboxBackend(StateBackend, SandboxBackendProtocol):
    def __init__(self) -> None:
        super().__init__()
        self.network_calls: list[bool] = []

    @property
    def id(self) -> str:
        return "recording-sandbox"

    def execute(self, command: str, *, timeout: int | None = None, **_kwargs) -> ExecuteResponse:
        self.network_calls.append(get_execute_network())
        return ExecuteResponse(command, 0, False)


def test_allow_mode_opens_network_without_per_call_declaration() -> None:
    backend = _RecordingSandboxBackend()
    messages = [*_execute_messages("ex-allow-open"), *_execute_messages("ex-ask-closed")]
    with patch(
        "agent.bootstrap.factory.select_backend",
        return_value=BackendSelection(backend, ExecutionMode.SANDBOXED),
    ):
        prepared = create_agent(model=scripted_model(messages))
        runner = AgentRunner(prepared=prepared, thread_id="perm-net-default")
        runner.request_permission_change("allow")
        assert runner.invoke("run").status == "completed"
        assert backend.network_calls == [True]

        runner.request_permission_change("ask")
        waiting = runner.invoke("run again")
        assert waiting.status == "waiting_confirmation"
        assert not network_requested(waiting.pending_tool_calls[0].get("args") or {})
        resumed = runner.approve_tool("ex-ask-closed")
        assert resumed.status == "completed"
        assert backend.network_calls == [True, False]


def test_custom_ask_execute_without_network_interrupts(tmp_path: Path) -> None:
    runner = _custom_runner(tmp_path, _execute_messages("ex-cu-ask"), thread_id="cu-ask-off")
    assert runner.prepared.execution_mode is ExecutionMode.CUSTOM
    waiting = runner.invoke("run")
    assert waiting.status == "waiting_confirmation"
    assert waiting.pending_tool_calls[0]["name"] == "execute"
    resumed = runner.approve_tool("ex-cu-ask")
    assert resumed.status == "completed"


def test_custom_rejects_allow_by_default(tmp_path: Path) -> None:
    runner = _custom_runner(tmp_path, [AIMessage(content="ok")], thread_id="cu-allow")
    assert runner.prepared.execution_mode is ExecutionMode.CUSTOM
    with pytest.raises(ValueError, match="SANDBOXED"):
        runner.request_permission_change(PermissionMode.ALLOW)
    assert runner.permission_mode() is PermissionMode.ASK


def test_custom_backend_rejects_allow_before_graph_is_exposed() -> None:
    with pytest.raises(ValueError, match="SANDBOXED"):
        create_agent(model=scripted_model([AIMessage(content="ok")]),
                     backend=StateBackend(), interrupt_on={}, skills=[])


def test_custom_approval_cannot_disable_builtin_approval() -> None:
    with pytest.raises(ValueError, match="write"):
        create_agent(model=scripted_model([AIMessage(content="ok")]),
                     backend=StateBackend(), interrupt_on={"write": False})


def test_approval_ui_mentions_declared_network() -> None:
    interaction = InteractionController.approval([{
        "name": "execute",
        "args": {"command": "curl example.com", "network": True},
    }])
    assert "Network access: internet, localhost and LAN" in interaction.question
    assert len(interaction.fields[0]["options"]) == 2
    labels = {opt["label"] for opt in interaction.fields[0]["options"]}
    assert labels == {"Reject", "Run"}
    values = {opt["value"] for opt in interaction.fields[0]["options"]}
    assert values == {"approve", "reject"}


def test_cli_permission_ask_direct() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        thread_id="cli-perm-ask",
    )

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            await app.access_selection.select_permission("ask")
            assert app.runner.permission_mode() is PermissionMode.ASK
            assert any("ask" in getattr(block, "content", "") for block in app.state.blocks)

    asyncio.run(scenario())


def test_cli_permission_allow_rejected_when_not_sandboxed() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        thread_id="cli-perm-custom",
    )

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            await app.access_selection.select_permission("allow")
            assert app.runner.permission_mode() is PermissionMode.ASK
            assert app.dialogs.current is None
            assert any("SANDBOXED" in getattr(block, "content", "") for block in app.state.blocks)

    asyncio.run(scenario())


def test_cli_permission_selector_locked_when_not_sandboxed() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="ok")]),
        backend=StateBackend(),
        thread_id="cli-perm-locked",
    )

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            await app.access_selection.select_permission("")
            assert app.dialogs.current is None
            assert any("locked to ask" in getattr(block, "content", "") for block in app.state.blocks)

    asyncio.run(scenario())


@pytest.mark.sandbox
def test_cli_permission_allow_requires_typed_confirm(tmp_path: Path) -> None:
    runner = _sandboxed_runner(tmp_path, [AIMessage(content="ok")], thread_id="cli-perm-allow")

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            await app.access_selection.select_permission("allow")
            assert app.runner.permission_mode() is PermissionMode.ASK
            assert app.dialogs.current is not None
            assert app.dialogs.current.kind == "permission_confirm"
            assert "HIGH RISK" in app.dialogs.current.question
            assert "network" in app.dialogs.current.question.lower()
            assert app.dialogs.current.accept("ALLOW")
            app.interaction_flow._finish_interaction()
            assert app.runner.permission_mode() is PermissionMode.ALLOW
            assert app.runner.pending_permission_mode() is None
            assert app.dialogs.current is None
            assert "sandbox/permission:restricted/allow" in "".join(text for _, text in app._footer_text())
            app.show_status()
            assert "pending" not in getattr(app.state.blocks[-1], "content", "").lower()
            await app.access_selection.select_permission("ask")
            assert runner.permission_mode() is PermissionMode.ASK
            assert runner.pending_permission_mode() is None
            assert "sandbox/permission:restricted/ask" in "".join(text for _, text in app._footer_text())
            await app.access_selection.select_permission("allow")
            assert app.dialogs.current.accept("ALLOW")
            app.interaction_flow._finish_interaction()

    asyncio.run(scenario())
    resumed = runner.invoke("continue")
    assert resumed.status == "completed"
    assert runner.permission_mode() is PermissionMode.ALLOW
    assert runner.pending_permission_mode() is None


@pytest.mark.sandbox
def test_cli_permission_allow_reject_wrong_token(tmp_path: Path) -> None:
    runner = _sandboxed_runner(tmp_path, [AIMessage(content="ok")], thread_id="cli-perm-wrong")

    async def scenario() -> None:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            await app.access_selection.select_permission("allow")
            assert app.dialogs.current is not None
            assert app.dialogs.current.accept("yes")
            app.interaction_flow._finish_interaction()
            assert app.runner.permission_mode() is PermissionMode.ASK
            assert any("ALLOW not enabled" in getattr(block, "content", "") for block in app.state.blocks)

    asyncio.run(scenario())


@pytest.mark.parametrize("network,label", [
    (None, "off (default)"),
    (False, "off"),
    (True, "internet, localhost and LAN"),
])
def test_approval_execute_network_summary(network, label) -> None:
    args = {"command": "python -m pytest tests/ -q", "api_key": "must-not-render"}
    if network is not None:
        args["network"] = network
    ui = InteractionController.approval([{"name": "execute", "args": args}])
    assert f"Network access: {label}" in ui.question
    assert "Command:\npython -m pytest tests/ -q" in ui.question
    assert "Execution scope:" in ui.question
    assert "must-not-render" not in ui.question
    assert "declared capabilities" not in ui.question
    assert ui.accept() and ui.values["approved"] == "reject"


def test_approval_multiple_tools_truncation_and_redaction() -> None:
    from agent.redaction import SecretRef

    ui = InteractionController.approval(
        [
            {"toolCallId": "a", "name": "execute", "args": {"command": "echo " + "x" * 1000}},
            {
                "toolCallId": "b",
                "name": "execute",
                "args": {"command": "curl -H 'Authorization: Bearer private-value' site"},
            },
            {"toolCallId": "c", "name": "write", "args": {"content": "private-file-content"}},
        ],
        secrets=(SecretRef("SECRET", "private-value"),),
    )
    assert ui.tool_call_ids == ["a", "b", "c"]
    assert "echo " + "x" * 1000 in ui.question
    assert "truncated" not in ui.question
    assert "private-value" not in ui.question
    assert "$SECRET" in ui.question
    assert "private-file-content" not in ui.question
    assert "Write file: <not supplied>" in ui.question
    assert ui.option_index == 0


@pytest.mark.parametrize("busy", ["running", "locked"])
def test_cli_permission_change_defers_while_busy(busy) -> None:
    with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)):
        runner = AgentRunner(prepared=create_agent(model=scripted_model([AIMessage(content="unused")])))
        try:
            with create_pipe_input() as pipe:
                app = CliApplication(runner, input=pipe, output=DummyOutput())
                app.state.running = busy == "running"
                if busy == "locked":
                    runner._operation_lock.acquire()
                try:
                    app.access_selection._request_permission_mode(PermissionMode.ALLOW)
                finally:
                    if busy == "locked":
                        runner._operation_lock.release()
                assert runner.permission_mode() is PermissionMode.ASK
                assert runner.pending_permission_mode() is PermissionMode.ALLOW
                assert "queued" in app.state.status
        finally:
            runner.close()


def test_cli_idle_permission_failure_keeps_original(monkeypatch) -> None:
    with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)):
        runner = AgentRunner(prepared=create_agent(model=scripted_model([AIMessage(content="unused")])))
        try:
            original = runner.prepared
            def fail(**kwargs):
                raise RuntimeError("rebuild failed")
            monkeypatch.setattr(runner, "_rebuild_prepared", fail)
            with create_pipe_input() as pipe:
                app = CliApplication(runner, input=pipe, output=DummyOutput())
                app.access_selection._request_permission_mode(PermissionMode.ALLOW)
                assert runner.permission_mode() is PermissionMode.ASK
                assert runner.prepared is original
                assert runner.pending_permission_mode() is None
                assert "failed" in app.state.status
                assert any("rebuild failed" in getattr(b, "content", "") for b in app.state.blocks)
        finally:
            runner.close()


@pytest.mark.sandbox
@pytest.mark.parametrize("mode", [PermissionMode.ASK, PermissionMode.ALLOW])
def test_cli_idle_permission_survives_restart(tmp_path, mode) -> None:
    from agent.sessions.store import SessionStore
    store = SessionStore(tmp_path / "sessions.sqlite3")
    runner = AgentRunner(model=scripted_model([AIMessage(content="unused")]),
                         sandbox_config=SandboxConfig(workspace=tmp_path), session_store=store)
    thread_id = runner.thread_id
    try:
        with create_pipe_input() as pipe:
            app = CliApplication(runner, input=pipe, output=DummyOutput())
            app.access_selection._request_permission_mode(PermissionMode.ALLOW)
            app.access_selection._request_permission_mode(mode)
        assert store.get(thread_id).permission_mode == mode.value
        assert store.get(thread_id).pending_permission_mode is None
    finally:
        runner.close()
    restored = AgentRunner(model=scripted_model([AIMessage(content="unused")]),
                           sandbox_config=SandboxConfig(workspace=tmp_path), session_store=store,
                           thread_id=thread_id)
    try:
        assert restored.permission_mode() is mode
        assert restored.pending_permission_mode() is None
    finally:
        restored.close()
        store.close()


@pytest.mark.parametrize("tool,prefix", [
    ("write", "Write file"),
    ("edit", "Edit file"),
    ("delete", "Delete file"),
])
@pytest.mark.parametrize("key", ["file_path", "path"])
def test_approval_file_tool_shows_only_target(tool, prefix, key) -> None:
    args = {key: "/workspace/report.md", "content": "private contents",
            "old_string": "private old text", "new_string": "private new text"}
    ui = InteractionController.approval([{"toolCallId": "file-1", "name": tool, "args": args}])
    if key == "file_path":
        assert f"{prefix}: /workspace/report.md" in ui.question
    else:
        assert f"{prefix}: <not supplied>" in ui.question
        assert "/workspace/report.md" not in ui.question
    assert "private" not in ui.question
    assert ui.tool_call_ids == ["file-1"]
    assert ui.option_index == 0
    assert ui.accept() and ui.values["approved"] == "reject"


def test_approval_file_targets_bound_and_redact_summary() -> None:
    from agent.redaction import SecretRef

    ui = InteractionController.approval(
        [
            {"name": "write", "args": {"file_path": "/workspace/" + "x" * 400}},
            {"name": "edit", "args": {"file_path": "/workspace/line\n\x1b[31m.txt"}},
            {"name": "delete", "args": {"file_path": "/workspace/token=private-value"}},
            {"name": "delete", "args": {}},
        ],
        secrets=(SecretRef("SECRET", "private-value"),),
    )
    assert "/workspace/" + "x" * 400 in ui.question
    assert "truncated" not in ui.question
    assert "\x1b" not in ui.question
    assert r"Edit file: /workspace/line\n.txt" in ui.question
    assert "private-value" not in ui.question
    assert "$SECRET" in ui.question
    assert "Delete file: <not supplied>" in ui.question
