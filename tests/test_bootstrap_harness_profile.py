"""Graph assembly uses the CLI harness independently of the model registry."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import deepagents.graph as sdk_graph
import pytest
from deepagents import GeneralPurposeSubagentProfile, HarnessProfile, register_harness_profile
from deepagents.backends import StateBackend
from deepagents.profiles.harness import harness_profiles
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import tool

from agent.bootstrap.factory import create_agent
from agent.execution.backend import BackendSelection
from agent.execution.types import ExecutionMode
from agent.runtime.control import RunController
from tests.conftest import ScriptedToolModel


class RecordingModel(ScriptedToolModel):
    model_name: str
    prompts: list[str]

    bound_tool_names: tuple[str, ...] = ()

    def bind_tools(self, tools, **kwargs):
        self.bound_tool_names = tuple(t.name for t in tools)
        return self

    def _generate(self, messages, **kwargs):
        self.prompts.extend(message.text for message in messages if isinstance(message, SystemMessage))
        return super()._generate(messages, **kwargs)


def make_model(identifier):
    return RecordingModel(model_name=identifier, messages=iter([AIMessage(content="done")]), prompts=[])


@pytest.mark.parametrize("node", ["main", "sync", "background"])
def test_registered_profile_cannot_change_graph_or_model_request(monkeypatch, node):
    @tool
    def upstream_tool() -> str:
        """Return a marker."""
        return "marker"

    class UpstreamMiddleware(AgentMiddleware):
        tools = [upstream_tool]

    # Keep this registration private to the test.
    harness_profiles._ensure_harness_profiles_loaded()
    monkeypatch.setattr(harness_profiles, "_HARNESS_PROFILES", harness_profiles._HARNESS_PROFILES.copy())
    register_harness_profile("openai:gpt-5.3-codex", HarnessProfile(
        system_prompt_suffix="UPSTREAM PROMPT write_todos",
        tool_description_overrides={"read": "UPSTREAM DESCRIPTION"},
        extra_middleware=(UpstreamMiddleware(),),
        excluded_tools=frozenset({"read"}),
    ))

    stacks = []
    assemble = sdk_graph.create_agent

    def capture_stack(*args, **kwargs):
        stacks.append([m.name for m in kwargs["middleware"]])
        return assemble(*args, **kwargs)

    monkeypatch.setattr(sdk_graph, "create_agent", capture_stack)
    model = make_model("gpt-5.3-codex")
    controller = RunController()
    controller.background_leaf = node == "background"
    backend = StateBackend()
    agent = create_agent(model=model, backend=backend, run_controller=controller,
                         backend_selection=BackendSelection(backend, ExecutionMode.SANDBOXED),
                         role="main" if node == "main" else "subagent")
    tools = agent.graph.nodes["tools"].bound.tools_by_name
    assert {"upstream_tool", "write_todos", "task"}.isdisjoint(tools)
    assert "read" in tools and tools["read"].description != "UPSTREAM DESCRIPTION"
    assert "todos" not in agent.graph.channels
    assert len(stacks) == 1
    assert {"UpstreamMiddleware", "TodoListMiddleware"}.isdisjoint(stacks[0])
    agent.graph.invoke({"messages": [("user", "hello")]}, {"configurable": {"thread_id": "probe"}})
    assert "read" in model.bound_tool_names
    assert {"upstream_tool", "write_todos", "task"}.isdisjoint(model.bound_tool_names)
    assert model.prompts
    prompt = "\n".join(model.prompts)
    assert "You are a coding agent" in prompt
    assert all(marker not in prompt for marker in ("UPSTREAM PROMPT", "write_todos", "Plan Hygiene", "Codex-Specific Behavior"))


def test_concurrent_first_builds_use_one_profile_and_permission_policy(monkeypatch):
    original = harness_profiles._harness_profile_for_model
    monkeypatch.setattr(sdk_graph, "_harness_profile_for_model", original)
    identifiers = ["gpt-5.3-codex", "anthropic:claude-opus-4-7",
                   "nvidia:nvidia/nemotron-3-ultra-550b-a55b", "ordinary"]
    barrier = Barrier(len(identifiers))

    def build(identifier):
        model = make_model(identifier)
        barrier.wait(timeout=10)
        prepared = create_agent(model=model, backend=StateBackend())
        resolver = sdk_graph._harness_profile_for_model
        return (resolver, resolver(model, None), set(prepared.model_tool_names),
                prepared.interrupt_on, prepared.permission_mode)

    with ThreadPoolExecutor(max_workers=len(identifiers)) as pool:
        results = list(pool.map(build, identifiers))
    assert all(result == results[0] for result in results)
    resolver, profile, names, approvals, _ = results[0]
    assert resolver is not original
    assert profile == HarnessProfile(
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        excluded_middleware=frozenset({"SummarizationMiddleware"}),
    )
    assert "write" in names and "write" in approvals
    assert {"write_todos", "task"}.isdisjoint(names)
    create_agent(model=make_model("ordinary"), backend=StateBackend())
    assert sdk_graph._harness_profile_for_model is resolver


@pytest.mark.parametrize("change", ["removed", "replaced", "version"])
def test_incompatible_graph_resolver_fails_before_assembly(monkeypatch, change):
    if change == "removed":
        monkeypatch.delattr(sdk_graph, "_harness_profile_for_model")
    elif change == "replaced":
        monkeypatch.setattr(sdk_graph, "_harness_profile_for_model", lambda model: HarnessProfile())
    else:
        monkeypatch.setattr(sdk_graph, "_harness_profile_for_model", harness_profiles._harness_profile_for_model)
        monkeypatch.setattr("agent.bootstrap.factory.version", lambda _: "0.8.0")
    with pytest.raises(RuntimeError, match="Incompatible DeepAgents .*harness resolver"):
        create_agent(model=make_model("ordinary"), backend=StateBackend())
