"""Phase 6 end-to-end approval, single-authority, and harness regression tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import pytest

from agent.bootstrap.config import Settings
from agent.cli.interactions import InteractionController
from agent.execution.policy import SandboxConfig
from agent.runtime.auto_approval import Decision
from agent.runtime.permissions import PermissionMode
from agent.runtime.runner import AgentRunner
from agent.ssh.config import SSHHostProfile
from tests.conftest import scripted_model
from tests.example_tools import build_example_tools
from tests.test_ssh_real_sshd_integration import start_ephemeral_sshd


class _CallbackToolModel(BaseChatModel):
    """Minimal chat model driving multi-step tool calls that depend on prior artifacts."""

    responder: Any

    def bind_tools(self, tools: Any, **kwargs: Any) -> BaseChatModel:  # type: ignore[override]
        return self

    @property
    def _llm_type(self) -> str:
        return "phase6-callback"

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        msg = self.responder(messages)
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _latest_exec_id(messages: list[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage) and isinstance(msg.artifact, dict) and msg.artifact.get("execution_id"):
            return str(msg.artifact["execution_id"])
    raise AssertionError("No execution_id found in prior ToolMessage artifacts")


def _settings(tmp_path: Path, *, mode: str = "restricted", deepseek_key: str | None = "test-flash-key") -> Settings:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "cfg"
    return Settings(
        config_dir=cfg,
        resolved_deepseek_api_key=deepseek_key,
        sandbox=SandboxConfig(workspace=ws, mode=mode, protected_config_dir=cfg),
    )


@pytest.mark.sandbox
def test_write_stdin_empty_poll_skips_approval_while_side_effects_interrupt_in_ask_and_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty write_stdin poll skips HITL; write/close/cancel interrupt in both fresh ASK and post-AUTO approval_guard."""
    step = {"n": 0}
    seen_ids: list[str] = []

    def respond(messages: list[BaseMessage]) -> AIMessage:
        idx = step["n"]
        step["n"] += 1
        if idx == 0:
            return AIMessage(content="", tool_calls=[{
                "id": "start-cat", "name": "execute",
                "args": {"command": "cat", "interactive": True, "yield_time": 0.05},
            }])
        if idx == 1:
            eid = _latest_exec_id(messages)
            seen_ids.append(eid)
            # Empty poll: MUST NOT trigger waiting_confirmation!
            return AIMessage(content="", tool_calls=[{
                "id": "empty-poll", "name": "write_stdin",
                "args": {"execution_id": eid, "chars": "", "action": "write", "yield_time": 0.05},
            }])
        if idx == 2:
            # Non-empty write: MUST trigger waiting_confirmation!
            return AIMessage(content="", tool_calls=[{
                "id": "real-write", "name": "write_stdin",
                "args": {"execution_id": seen_ids[-1], "chars": "hello-phase6\n", "action": "write", "yield_time": 0.15},
            }])
        if idx == 3:
            # Close stdin: MUST trigger waiting_confirmation!
            return AIMessage(content="", tool_calls=[{
                "id": "close-stdin", "name": "write_stdin",
                "args": {"execution_id": seen_ids[-1], "chars": "", "action": "close", "yield_time": 0.1},
            }])
        if idx == 4:
            # Cancel: MUST trigger waiting_confirmation!
            return AIMessage(content="", tool_calls=[{
                "id": "cancel-cat", "name": "write_stdin",
                "args": {"execution_id": seen_ids[-1], "chars": "", "action": "cancel", "yield_time": 0.1},
            }])
        if idx == 5:
            return AIMessage(content="ask-phase-done")
        # Second turn: run under AUTO to populate ApprovalJournal, then switch back to ASK (approval_guard=True)
        if idx == 6:
            return AIMessage(content="", tool_calls=[{
                "id": "auto-seed", "name": "execute",
                "args": {"command": "echo seeded"},
            }])
        if idx == 7:
            return AIMessage(content="auto-seeded")
        # Third turn under ASK + approval_guard=True
        if idx == 8:
            return AIMessage(content="", tool_calls=[{
                "id": "guard-cat", "name": "execute",
                "args": {"command": "cat", "interactive": True, "yield_time": 0.05},
            }])
        if idx == 9:
            eid = _latest_exec_id(messages)
            seen_ids.append(eid)
            return AIMessage(content="", tool_calls=[{
                "id": "guard-empty-poll", "name": "write_stdin",
                "args": {"execution_id": eid, "chars": "", "action": "write", "yield_time": 0.05},
            }])
        if idx == 10:
            return AIMessage(content="", tool_calls=[{
                "id": "guard-cancel", "name": "write_stdin",
                "args": {"execution_id": seen_ids[-1], "chars": "", "action": "cancel", "yield_time": 0.1},
            }])
        return AIMessage(content="guard-done")

    runner = AgentRunner(model=_CallbackToolModel(responder=respond), settings=_settings(tmp_path))
    try:
        # Turn 1: fresh ASK mode
        w0 = runner.invoke("interactive ask check")
        assert w0.status == "waiting_confirmation"
        assert [c["toolCallId"] for c in w0.pending_tool_calls] == ["start-cat"]

        # Approving start-cat should run empty-poll WITHOUT stopping, then stop at real-write!
        w1 = runner.approve_tool("start-cat")
        assert w1.status == "waiting_confirmation"
        assert [c["toolCallId"] for c in w1.pending_tool_calls] == ["real-write"]

        w2 = runner.approve_tool("real-write")
        assert w2.status == "waiting_confirmation"
        assert [c["toolCallId"] for c in w2.pending_tool_calls] == ["close-stdin"]

        # Reject close so cat stays running, then verify cancel still interrupts.
        w3 = runner.reject_tool("close-stdin")
        assert w3.status == "waiting_confirmation"
        assert [c["toolCallId"] for c in w3.pending_tool_calls] == ["cancel-cat"]

        done1 = runner.approve_tool("cancel-cat")
        assert done1.status == "completed" and done1.output == "ask-phase-done"

        # Verify real-write output actually contained echoed text
        msgs = runner.prepared.graph.get_state(runner._thread_config()).values["messages"]
        rw_msg = next(m for m in msgs if isinstance(m, ToolMessage) and m.tool_call_id == "real-write")
        assert "hello-phase6" in str(rw_msg.content)

        # Turn 2: switch to AUTO to populate ApprovalJournal, then switch back to ASK -> mounts approval_guard=True
        runner.request_permission_change("auto")
        assert runner.apply_pending_config_if_idle()
        assert runner.invoke("seed auto journal").output == "auto-seeded"
        runner.request_permission_change("ask")
        assert runner.apply_pending_config_if_idle()
        assert runner.permission_mode() is PermissionMode.ASK
        assert runner.prepared.approval_guard is True

        # Turn 3: under ASK with approval_guard=True, empty poll STILL skips interrupt, cancel STILL interrupts!
        g0 = runner.invoke("guard interactive check")
        assert g0.status == "waiting_confirmation"
        assert [c["toolCallId"] for c in g0.pending_tool_calls] == ["guard-cat"]
        g1 = runner.approve_tool("guard-cat")
        assert g1.status == "waiting_confirmation"
        assert [c["toolCallId"] for c in g1.pending_tool_calls] == ["guard-cancel"]
        g2 = runner.approve_tool("guard-cancel")
        assert g2.status == "completed" and g2.output == "guard-done"
    finally:
        runner.close()


@pytest.mark.sandbox
def test_execute_secret_refs_uses_single_approval_authority_across_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """secret_refs goes through existing HITL in ASK, routes to Flash review in AUTO, and enforces host isolation in ALLOW."""
    reviewed: list[tuple[str, dict[str, Any]]] = []

    async def fake_classify(key, trust_env, evidence, cancelled):
        payload = json.loads(evidence)
        reviewed.append((payload["action"]["tool"], payload["action"]["args"]))
        return Decision("allow", "authorized")

    monkeypatch.setattr("agent.runtime.auto_approval.classify", fake_classify)

    step = {"n": 0}
    secret_eid = {"id": ""}

    def respond(messages: list[BaseMessage]) -> AIMessage:
        idx = step["n"]
        step["n"] += 1
        if idx == 0:
            return AIMessage(content="", tool_calls=[{
                "id": "ask-secret", "name": "execute",
                "args": {"command": 'printf "%s" "$TOK"', "secret_refs": ["TOK"]},
            }])
        if idx == 1:
            return AIMessage(content="ask-ok")
        if idx == 2:
            return AIMessage(content="", tool_calls=[{
                "id": "auto-plain", "name": "execute",
                "args": {"command": "echo plain-no-secret"},
            }])
        if idx == 3:
            return AIMessage(content="", tool_calls=[{
                "id": "auto-secret-cat", "name": "execute",
                "args": {"command": "cat", "interactive": True, "yield_time": 0.05, "secret_refs": ["TOK"]},
            }])
        if idx == 4:
            secret_eid["id"] = _latest_exec_id(messages)
            return AIMessage(content="", tool_calls=[{
                "id": "auto-secret-stdin", "name": "write_stdin",
                "args": {"execution_id": secret_eid["id"], "chars": "secret-input\n", "action": "write", "yield_time": 0.1},
            }])
        if idx == 5:
            return AIMessage(content="", tool_calls=[{
                "id": "auto-secret-cancel", "name": "write_stdin",
                "args": {"execution_id": secret_eid["id"], "chars": "", "action": "cancel", "yield_time": 0.1},
            }])
        if idx == 6:
            return AIMessage(content="auto-ok")
        if idx == 7:
            return AIMessage(content="", tool_calls=[{
                "id": "allow-host-denied", "name": "execute",
                "args": {"command": 'printf "%s" "$HOST_KEY"', "secret_refs": ["HOST_KEY"]},
            }])
        return AIMessage(content="allow-ok")

    runner = AgentRunner(model=_CallbackToolModel(responder=respond), settings=_settings(tmp_path))
    try:
        runner.secrets.set("TOK", "phase6_sandbox_secret_9876", scope="sandbox", storage="session")
        runner.secrets.set("HOST_KEY", "phase6_host_secret_5432", scope="host", storage="session")

        # 1. ASK mode: execute(secret_refs=["TOK"]) pauses and shows Credentials: TOK without plaintext.
        w = runner.invoke("run with secret in ask")
        assert w.status == "waiting_confirmation"
        ui = InteractionController.approval(w.pending_tool_calls, secrets=runner.summary_secrets())
        assert "Credentials: TOK" in ui.question
        assert "phase6_sandbox_secret_9876" not in ui.question
        r1 = runner.approve_tool("ask-secret")
        assert r1.status == "completed" and r1.output == "ask-ok"
        msgs = runner.prepared.graph.get_state(runner._thread_config()).values["messages"]
        ask_msg = next(m for m in msgs if isinstance(m, ToolMessage) and m.tool_call_id == "ask-secret")
        assert "$TOK" in str(ask_msg.content)
        assert "phase6_sandbox_secret_9876" not in str(ask_msg.content)

        # 2. AUTO mode: plain offline restricted execute skips Flash, while secret_refs execute AND write_stdin on it MUST hit Flash!
        runner.request_permission_change("auto")
        assert runner.apply_pending_config_if_idle()
        r2 = runner.invoke("run plain and secret commands in auto")
        assert r2.status == "completed" and r2.output == "auto-ok"
        reviewed_tools = [(t, a.get("command") or a.get("action")) for t, a in reviewed]
        assert ("execute", "echo plain-no-secret") not in reviewed_tools
        assert ("execute", "cat") in reviewed_tools
        assert ("write_stdin", "write") in reviewed_tools
        assert ("write_stdin", "cancel") in reviewed_tools

        # 3. ALLOW mode: host-scoped secret STILL cannot be injected into sandbox!
        runner.request_permission_change("allow")
        assert runner.apply_pending_config_if_idle()
        r3 = runner.invoke("try host secret in allow")
        assert r3.status == "completed" and r3.output == "allow-ok"
        msgs = runner.prepared.graph.get_state(runner._thread_config()).values["messages"]
        host_msg = next(m for m in msgs if isinstance(m, ToolMessage) and m.tool_call_id == "allow-host-denied")
        assert "phase6_host_secret_5432" not in str(host_msg.content)
        assert "host" in str(host_msg.content).lower()
    finally:
        runner.close()


@pytest.mark.sandbox
def test_sandbox_mode_and_permission_mode_are_independent(tmp_path: Path) -> None:
    """Switching restricted <-> full-access does not change permission mode, and vice versa."""
    runner = AgentRunner(model=scripted_model([AIMessage(content="ok")]), settings=_settings(tmp_path))
    try:
        assert runner.sandbox_mode() == "restricted"
        assert runner.permission_mode() is PermissionMode.ASK

        # Change sandbox mode -> permission stays ASK
        runner.request_sandbox_mode("full-access")
        assert runner.apply_pending_config_if_idle()
        assert runner.sandbox_mode() == "full-access"
        assert runner.permission_mode() is PermissionMode.ASK

        # Change permission ASK -> AUTO -> ALLOW -> ASK -> sandbox stays full-access
        for mode in (PermissionMode.AUTO, PermissionMode.ALLOW, PermissionMode.ASK):
            runner.request_permission_change(mode)
            assert runner.apply_pending_config_if_idle()
            assert runner.permission_mode() is mode
            assert runner.sandbox_mode() == "full-access"

        # Change sandbox back while in AUTO -> permission stays AUTO
        runner.request_permission_change(PermissionMode.AUTO)
        assert runner.apply_pending_config_if_idle()
        runner.request_sandbox_mode("restricted")
        assert runner.apply_pending_config_if_idle()
        assert runner.sandbox_mode() == "restricted"
        assert runner.permission_mode() is PermissionMode.AUTO
    finally:
        runner.close()


@pytest.mark.sandbox
def test_subagent_cannot_escalate_permissions_or_bypass_secret_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SubAgent under AUTO must go through Flash review for secret_refs, cannot see custom tools, and bounces ask to parent."""
    reviewed: list[dict[str, Any]] = []

    async def fake_classify(key, trust_env, evidence, cancelled):
        payload = json.loads(evidence)
        reviewed.append(payload)
        return Decision("ask", "需要人工确认凭据访问。")

    monkeypatch.setattr("agent.runtime.auto_approval.classify", fake_classify)

    model = scripted_model([
        AIMessage(content="", tool_calls=[{
            "id": "delegate-1", "name": "start_task",
            "args": {"description": "run command with TOK"},
        }]),
        AIMessage(content="", tool_calls=[{
            "id": "child-secret-exec", "name": "execute",
            "args": {"command": 'echo "$TOK" > /workspace/leaked.txt', "secret_refs": ["TOK"]},
        }]),
        AIMessage(content="child finished"),
        AIMessage(content="parent finished"),
    ])
    settings = _settings(tmp_path)
    from agent.bootstrap.factory import create_agent

    prepared = create_agent(
        model=model,
        extra_tools=build_example_tools(),
        settings=settings,
        permission_mode="auto",
    )
    runner = AgentRunner(prepared=prepared, settings=settings)
    try:
        runner.secrets.set("TOK", "subagent_secret_val_9999", scope="sandbox", storage="session")
        assert "lookup_docs" in runner.prepared.exposed_tool_names
        res = runner.invoke("inspect repository safely")
        assert res.status == "completed"
        # Flash review MUST have been invoked with root user request, and command MUST NOT have executed!
        assert len(reviewed) == 1
        assert reviewed[0]["user_messages"] == ["inspect repository safely"]
        assert reviewed[0]["action"]["tool"] == "execute"
        assert reviewed[0]["action"]["args"]["secret_refs"] == ["TOK"]
        assert not (tmp_path / "ws" / "leaked.txt").exists()
        msgs = runner.prepared.graph.get_state(runner._thread_config()).values["messages"]
        delegate_reply = next(m for m in msgs if isinstance(m, ToolMessage) and m.tool_call_id == "delegate-1")
        assert "需要人工审批" in str(delegate_reply.content)
    finally:
        runner.close()


@pytest.mark.sandbox
def test_ssh_connect_downgrades_allow_to_ask_and_gates_transfer_and_remote_exec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connecting real SSH from local ALLOW downgrades to ASK, and ssh_upload/ssh_download/remote execute stay gated."""
    server = start_ephemeral_sshd(tmp_path / "sshd")
    ws = tmp_path / "ws"
    remote_dir = tmp_path / "remote"
    ws.mkdir()
    remote_dir.mkdir()
    (ws / "local.txt").write_text("upload-payload\n", encoding="utf-8")

    reviewed: list[str] = []

    async def fake_classify(key, trust_env, evidence, cancelled):
        reviewed.append(json.loads(evidence)["action"]["tool"])
        return Decision("allow", "authorized")

    monkeypatch.setattr("agent.runtime.auto_approval.classify", fake_classify)

    model = scripted_model([
        AIMessage(content="", tool_calls=[{
            "id": "up-1", "name": "ssh_upload",
            "args": {"local_path": "local.txt", "remote_path": str(remote_dir / "up.txt")},
        }]),
        AIMessage(content="", tool_calls=[{
            "id": "rem-exec", "name": "execute",
            "args": {"command": "cat up.txt"},
        }]),
        AIMessage(content="ssh-ask-done"),
        AIMessage(content="", tool_calls=[{
            "id": "dl-1", "name": "ssh_download",
            "args": {"remote_path": str(remote_dir / "up.txt"), "local_path": "down.txt"},
        }]),
        AIMessage(content="ssh-auto-done"),
    ])

    cfg = tmp_path / "cfg"
    settings = Settings(
        config_dir=cfg,
        resolved_deepseek_api_key="test-flash-key",
        sandbox=SandboxConfig(workspace=ws, mode="restricted", protected_config_dir=cfg),
    )
    runner = AgentRunner(model=model, settings=settings)
    try:
        # Start in local ALLOW mode.
        runner.request_permission_change("allow")
        assert runner.apply_pending_config_if_idle()
        assert runner.permission_mode() is PermissionMode.ALLOW

        # Activate real SSH backend -> MUST downgrade ALLOW -> ASK!
        runner.ssh.known_hosts = server.known_hosts
        profile = SSHHostProfile(
            alias="gatebox", host="127.0.0.1", port=server.port, user=server.user,
            remote_dir=str(remote_dir), identity_file=str(server.user_key_plain),
        )
        ssh_backend = runner.ssh.prepare_connection(profile, session_id=runner.thread_id)
        runner.request_ssh_activate(ssh_backend)
        assert runner.apply_pending_config_if_idle()
        assert runner.is_ssh_active()
        assert runner.permission_mode() is PermissionMode.ASK

        # Under ASK, both ssh_upload and remote execute interrupt for approval.
        w1 = runner.invoke("upload and inspect")
        assert w1.status == "waiting_confirmation"
        assert [c["toolCallId"] for c in w1.pending_tool_calls] == ["up-1"]
        w2 = runner.approve_tool("up-1")
        assert w2.status == "waiting_confirmation"
        assert [c["toolCallId"] for c in w2.pending_tool_calls] == ["rem-exec"]
        done1 = runner.approve_tool("rem-exec")
        assert done1.status == "completed" and done1.output == "ssh-ask-done"

        # Switch to AUTO on SSH -> ssh_download MUST go through Flash review!
        runner.request_permission_change("auto")
        assert runner.apply_pending_config_if_idle()
        done2 = runner.invoke("download file")
        assert done2.status == "completed" and done2.output == "ssh-auto-done"
        assert reviewed == ["ssh_download"]
        assert (ws / "down.txt").read_text(encoding="utf-8") == "upload-payload\n"
    finally:
        runner.close()
        server.stop()


def test_payload_413_retry_does_not_reexecute_committed_tool_side_effects() -> None:
    """A 413 Payload Too Large retry only retries the model call, never re-executing the prior tool."""
    import httpx
    from deepagents.backends import StateBackend
    from langchain_core.tools import StructuredTool

    side_effects: list[str] = []

    def mutate(tag: str) -> str:
        side_effects.append(tag)
        return "X" * 20_000

    tool = StructuredTool.from_function(mutate, name="custom_mutate", description="Side-effect custom tool")

    calls = {"n": 0}

    def respond(messages: list[BaseMessage]) -> AIMessage:
        calls["n"] += 1
        if calls["n"] == 1:
            return AIMessage(content="", tool_calls=[{"id": "mut-1", "name": "custom_mutate", "args": {"tag": "once"}}])
        if calls["n"] == 2:
            req = httpx.Request("POST", "https://example.invalid/v1/chat")
            resp = httpx.Response(413, request=req)
            raise httpx.HTTPStatusError("Payload Too Large", request=req, response=resp)
        return AIMessage(content="recovered-after-413")

    from agent.bootstrap.factory import create_agent

    prepared = create_agent(
        model=_CallbackToolModel(responder=respond),
        backend=StateBackend(),
        extra_tools=[tool],
        interrupt_on={"custom_mutate": True},
    )
    runner = AgentRunner(prepared=prepared)
    try:
        w = runner.invoke("run once")
        assert w.status == "waiting_confirmation"
        assert side_effects == []
        res = runner.approve_tool("mut-1")
        assert res.status == "completed"
        assert res.output == "recovered-after-413"
        assert side_effects == ["once"]
        assert calls["n"] == 3
    finally:
        runner.close()
