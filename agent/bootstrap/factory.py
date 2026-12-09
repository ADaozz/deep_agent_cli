from __future__ import annotations

from dataclasses import dataclass, field, replace
from importlib.metadata import version
from inspect import signature
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from deepagents import GeneralPurposeSubagentProfile, HarnessProfile, create_deep_agent
from deepagents._models import get_model_identifier
from deepagents.backends.protocol import BackendProtocol, SandboxBackendProtocol
import deepagents.graph as deepagents_graph
from deepagents.middleware.skills import SKILLS_SYSTEM_PROMPT, SkillsMiddleware
from deepagents.profiles.harness import harness_profiles
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver

from agent.bootstrap.config import Settings
from agent.context.manager import ContextManager
from agent.execution.backend import BackendSelection, sandbox_pool_of, select_backend
from agent.execution.environment import EnvironmentContextMiddleware
from agent.execution.policy import SandboxConfig
from agent.execution.pool import SandboxPool
from agent.execution.ports import interactive_backend
from agent.execution.types import SKILLS_ROOT, ExecutionMode
from agent.middleware.context_management import (
    ContextManagementMiddleware,
    WorkspaceSummarizationToolMiddleware,
)
from agent.middleware.model_hooks import (
    AttachmentMaterializationMiddleware,
    CurrentTimeMiddleware,
    PauseGateMiddleware,
    RecoveryContextMiddleware,
    RuntimeConfigGateMiddleware,
    ToolArgHintMiddleware,
    ToolCancelMiddleware,
    UsageIdentityMiddleware,
    WriteOperationMiddleware,
)
from agent.middleware.steering import SteeringMiddleware
from agent.middleware.workspace_filesystem import (
    EditBatchCoordinator,
    EditBatchExecuteMiddleware,
    EditBatchPlanMiddleware,
    WorkspaceFilesystemMiddleware,
)
from agent.models.client import ProtocolChatOpenAI, build_chat_model
from agent.prompts import read_prompt, resolve_agents_md
from agent.redaction import known_secret_refs
from agent.runtime.control import RunController
from agent.runtime.permissions import (
    AUTO_FALLBACK_REASON,
    PermissionMode,
    allow_mode_unavailable_reason,
    interrupt_on_for_mode,
    permission_mode_from_interrupt_on,
    permission_unavailable_reason,
)
from agent.tools.catalog import (
    FILE_MUTATION_TOOLS,
    FILESYSTEM_TOOL_NAMES,
    ROOT_TASK_TOOLS,
    SYNC_TASK_TOOLS,
    NodeKind,
    apply_runtime_limits,
    node_tools,
)
from agent.tools.execute import build_execute_tool, build_write_stdin_tool
from agent.tools.human_input import build_human_input_tools
from agent.tools.ssh_transfer import build_ssh_transfer_tools
from agent.tools.web import build_web_fetch_tool, build_web_search_tool

DEFAULT_FS_TOOLS = list(FILESYSTEM_TOOL_NAMES)
_PROMPT_DIR = Path(__file__).parent / "prompts"
_HARNESS_PROFILE = HarnessProfile(
    general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
    excluded_middleware=frozenset({"SummarizationMiddleware"}),
)
_PROFILE_LOCK = Lock()


def _resolve_summary_model(
    model: BaseChatModel,
    cfg: Settings,
    *,
    thread_id: str | None,
) -> tuple[BaseChatModel, tuple[BaseChatModel, ...]]:
    """Build an optional dedicated compaction model, or reuse `model` with zero extra HTTP pools."""
    comp = cfg.compaction
    active_effort = getattr(model, "_deep_agent_reasoning_effort", None)
    desired_effort = active_effort if comp.reasoning_effort is None else (
        None if comp.reasoning_effort == "default" else comp.reasoning_effort
    )
    if comp.model is not None:
        profile = cfg.get_profile(comp.model)
        if comp.reasoning_effort is None and desired_effort is not None and desired_effort not in profile.reasoning_efforts:
            desired_effort = None
        summary_model = build_chat_model(
            profile,
            streaming=False,
            trust_env=cfg.trust_env,
            timeout=cfg.request_timeout,
            http_proxy_mode=cfg.http_proxy_mode,
            reasoning_effort=desired_effort,
            session_id=thread_id,
            max_output_tokens=comp.max_summary_tokens,
        )
        return summary_model, (summary_model,)
    if comp.reasoning_effort is not None and desired_effort != active_effort and isinstance(model, ProtocolChatOpenAI):
        model_id = getattr(model, "_deep_agent_model_id", cfg.llm_default)
        try:
            profile = cfg.get_profile(model_id)
        except KeyError:
            return model, ()
        if desired_effort is None or desired_effort in profile.reasoning_efforts:
            summary_model = build_chat_model(
                profile,
                streaming=False,
                trust_env=cfg.trust_env,
                timeout=cfg.request_timeout,
                http_proxy_mode=cfg.http_proxy_mode,
                reasoning_effort=desired_effort,
                session_id=thread_id,
                max_output_tokens=comp.max_summary_tokens,
            )
            return summary_model, (summary_model,)
    return model, ()


class HiddenToolsMiddleware(AgentMiddleware):
    def __init__(self, hidden: tuple[str, ...]) -> None:
        self.hidden = frozenset(hidden)

    def _filter(self, request: Any) -> Any:
        return request.override(tools=[
            t for t in request.tools
            if (t.get("name") or t.get("function", {}).get("name") if isinstance(t, dict) else t.name) not in self.hidden
        ])

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return handler(self._filter(request))

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return await handler(self._filter(request))


@dataclass(frozen=True)
class AgentSpec:
    instructions: str | None = None
    tools: tuple[BaseTool, ...] = ()
    skills: tuple[str, ...] | None = None
    backend: BackendProtocol | None = None
    sandbox: SandboxConfig | None = None
    deepseek_api_key: str | None = field(default=None, repr=False)
    hidden_tools: tuple[str, ...] = ()
    trust_env: bool = False
    role: str = "main"
    depth: int = 0
    settings: Settings | None = field(default=None, repr=False)


@dataclass
class PreparedAgent:
    graph: Any
    backend: BackendProtocol
    model: BaseChatModel | None = None
    spec: AgentSpec = field(default_factory=AgentSpec)
    interrupt_on: dict[str, Any] = field(default_factory=dict)
    permission_mode: PermissionMode | None = None
    system_prompt: str = ""
    exposed_tool_names: list[str] = field(default_factory=list)
    filesystem_tools: list[str] = field(default_factory=list)
    execution_mode: ExecutionMode = ExecutionMode.CUSTOM
    security_warning: str = ""
    checkpointer: Any = None
    run_controller: RunController | None = None
    pause_condition: Callable[[], bool] = field(default=lambda: False)
    context_manager: ContextManager | None = None
    compact_middleware: WorkspaceSummarizationToolMiddleware | None = None
    owned_extra_models: tuple[BaseChatModel, ...] = ()
    backend_selection: BackendSelection | None = None
    sandbox_pool: SandboxPool | None = None
    skill_sources: tuple[str, ...] = ()
    model_tool_names: tuple[str, ...] = ()
    subagent_manager: Any = None
    owns_model_clients: bool = False
    approval_guard: bool = False


def _global_config_dir(spec: AgentSpec) -> Path | None:
    if spec.sandbox is not None and spec.sandbox.protected_config_dir is not None:
        return spec.sandbox.protected_config_dir
    if spec.settings is not None and spec.settings.config_dir is not None:
        return spec.settings.config_dir
    return None


def compose_system_prompt(spec: AgentSpec, workspace: Path) -> str:
    sections = [read_prompt(_PROMPT_DIR / "system.md")]
    if spec.role == "subagent":
        sections.append(read_prompt(_PROMPT_DIR / "subagent.md"))
    if spec.instructions and spec.instructions.strip():
        sections.append(f"## User instructions\n{spec.instructions.strip()}")
    if (resolved := resolve_agents_md(workspace, config_dir=_global_config_dir(spec))) is not None:
        source, _path, content = resolved
        if source == "local":
            sections.append(f"## Project instructions\n{content}")
        else:
            sections.append(f"## Global instructions\n{content.strip()}")
    return "\n\n".join(sections)


def build_agent(
    spec: AgentSpec, model: BaseChatModel, permission: PermissionMode, checkpointer: Any | None,
    run_controller: RunController, should_pause: Callable[[], bool],
    interrupt_on_override: dict[str, Any] | None = None, backend_selection: BackendSelection | None = None,
    mcp: Any | None = None, settings: Settings | None = None, approval_journal=None, thread_id: str | None = None,
) -> PreparedAgent:
    _install_harness_profile()
    sandbox_cfg = replace(spec.sandbox or SandboxConfig(), trust_env=spec.trust_env)
    if spec.backend is None:
        selected = backend_selection or select_backend(sandbox_cfg)
        fs_backend, execution_mode, security_warning = selected.backend, selected.mode, selected.warning
    else:
        fs_backend = spec.backend
        selected = backend_selection if backend_selection is not None and backend_selection.backend is fs_backend else None
        execution_mode = selected.mode if selected is not None else ExecutionMode.CUSTOM
        security_warning = selected.warning if selected is not None else ""
    if permission is PermissionMode.AUTO and permission_unavailable_reason(PermissionMode.AUTO, execution_mode=execution_mode, has_deepseek_key=bool(spec.deepseek_api_key)) is not None:
        permission, security_warning = PermissionMode.ASK, AUTO_FALLBACK_REASON
    if permission is PermissionMode.ALLOW and execution_mode not in {ExecutionMode.SANDBOXED, ExecutionMode.REMOTE_SSH}:
        raise ValueError(allow_mode_unavailable_reason(execution_mode))
    sandbox_pool = sandbox_pool_of(fs_backend)
    prompt, cfg = compose_system_prompt(spec, sandbox_cfg.workspace), settings or spec.settings or Settings()
    kind = _node_kind(spec, run_controller, cfg)
    allowed = apply_runtime_limits(node_tools(kind), subagents_enabled=cfg.subagents.enabled, can_launch=permission is not PermissionMode.ASK, hidden=spec.hidden_tools)
    tools: list[Any] = [*(build_human_input_tools() if "request_human_input" in allowed else ()), *(t for t in spec.tools if t.name not in spec.hidden_tools)]
    if spec.deepseek_api_key:
        if "web_search" in allowed:
            tools.append(build_web_search_tool(spec.deepseek_api_key, trust_env=spec.trust_env))
        if "web_fetch" in allowed:
            tools.append(build_web_fetch_tool(spec.deepseek_api_key, trust_env=spec.trust_env))
    hitl = dict(interrupt_on_override) if interrupt_on_override is not None else (interrupt_on_for_mode(permission) or {})
    filesystem_tools = list(DEFAULT_FS_TOOLS)
    if isinstance(fs_backend, SandboxBackendProtocol) and "execute" in allowed:
        tools.append(build_execute_tool(fs_backend, permission=permission, execution_mode=execution_mode))
        if interactive_backend(fs_backend) is not None and "write_stdin" in allowed:
            tools.append(build_write_stdin_tool(fs_backend))
    if execution_mode is ExecutionMode.REMOTE_SSH:
        tools.extend(t for t in build_ssh_transfer_tools(fs_backend) if t.name in allowed)
    skill_sources = list(spec.skills) if spec.skills is not None else (_default_skill_sources(fs_backend) if spec.backend is None else None)
    saver = checkpointer if checkpointer is not None else InMemorySaver()
    summary_model, owned_extra_models = _resolve_summary_model(model, cfg, thread_id=thread_id)
    summary_call_kwargs = (
        {"max_tokens": cfg.compaction.max_summary_tokens}
        if summary_model is model and isinstance(model, ProtocolChatOpenAI)
        else None
    )
    context_manager = ContextManager(
        model=model,
        backend=fs_backend,
        config=cfg.compaction,
        summary_model=summary_model,
        task_state_provider=getattr(run_controller, "task_state_provider", None),
        live_overlay_provider=getattr(run_controller, "live_overlay_provider", None),
        summary_call_kwargs=summary_call_kwargs,
    )
    context_middleware = ContextManagementMiddleware(context_manager)
    compact_middleware = WorkspaceSummarizationToolMiddleware(context_manager)

    mcp_revision, mcp_tools, include_mcp = None, [], False
    if mcp is not None and kind == "root":
        from agent.mcp.contracts import host_interrupt_on
        from agent.mcp.manager import MCPMiddleware, MCP_HOST_PROMPT

        mcp_revision, mcp_tools = mcp.snapshot()
        include_mcp = bool(mcp.snapshot_includes_mcp(mcp_revision))
        if include_mcp:
            if permission is not PermissionMode.ALLOW:
                hitl.update(host_interrupt_on(t.name for t in mcp_tools))
            prompt = f"{prompt}\n\n{MCP_HOST_PROMPT}"

    from agent.runtime.auto_approval import ApprovalJournal, AutoApprovalMiddleware

    auto_middleware: list[Any] = []
    approval_guard = permission is PermissionMode.ASK and bool(thread_id) and ApprovalJournal.has_thread(saver, thread_id)
    if permission is PermissionMode.AUTO or approval_guard:
        if approval_journal is None:
            approval_journal = getattr(saver, "_auto_approval_journal", None) or ApprovalJournal(saver)
            saver._auto_approval_journal = approval_journal
        ask_only = permission is PermissionMode.ASK
        auto_middleware.append(AutoApprovalMiddleware(
            spec=spec, backend=fs_backend, controller=run_controller, journal=approval_journal,
            trusted=mcp.snapshot_trusted_tools(mcp_revision) if include_mcp and not ask_only else (),
            gated=hitl if ask_only else {**(interrupt_on_for_mode(PermissionMode.ASK) or {}), **hitl}, ask_only=ask_only,
        ))

    manager = None
    if task_names := allowed & (ROOT_TASK_TOOLS | SYNC_TASK_TOOLS):
        from agent.subagents.log_store import SubAgentLogStore
        from agent.subagents.manager import SubAgentManager
        from agent.subagents.runtime import SubAgentRuntime
        from agent.tools.subagent_tasks import build_subagent_tools

        manager = getattr(run_controller, "subagent_manager", None)
        if manager is None:
            manager = SubAgentManager(run_controller, max_concurrent=cfg.subagents.max_concurrent, max_total=cfg.subagents.max_total)
            run_controller.subagent_manager = manager
        manager.set_limits(max_concurrent=cfg.subagents.max_concurrent, max_total=cfg.subagents.max_total)
        if manager.log_store is None:
            root = (cfg.config_dir or Path.home() / ".deep-agent") / "subagents"
            base_refs = known_secret_refs(cfg, spec.deepseek_api_key)
            provider = getattr(run_controller, "secret_refs_provider", None)
            manager.log_store = SubAgentLogStore(root, (lambda _b=base_refs, _p=provider: (*_b, *_p())) if callable(provider) else base_refs)

        def _prepare_child(controller: RunController) -> PreparedAgent:
            if execution_mode not in {ExecutionMode.SANDBOXED, ExecutionMode.REMOTE_SSH} or permission is PermissionMode.ASK:
                raise ValueError("Subagents require a verified SANDBOXED or REMOTE_SSH backend and auto or allow permission")
            effort = None if cfg.subagents.reasoning_effort in (None, "default") else cfg.subagents.reasoning_effort
            if cfg.subagents.model is not None or isinstance(model, ProtocolChatOpenAI):
                prof = cfg.get_profile(cfg.subagents.model or getattr(model, "_deep_agent_model_id", cfg.llm_default))
                child_model = build_chat_model(prof, streaming=True, trust_env=cfg.trust_env, timeout=cfg.request_timeout, http_proxy_mode=cfg.http_proxy_mode, reasoning_effort=effort, session_id=controller.session_id or None)
            else:
                if effort is not None:
                    raise ValueError("A custom BaseChatModel requires subagents.model to override reasoning_effort")
                child_model = model
            child_spec = replace(spec, role="subagent", depth=spec.depth + 1, tools=(), backend=fs_backend, skills=tuple(skill_sources or ()), hidden_tools=spec.hidden_tools)
            controller.subagent_manager = manager
            if callable(prov := getattr(run_controller, "secret_refs_provider", None)):
                controller.secret_refs_provider = prov
            try:
                child = build_agent(child_spec, child_model, permission, None, controller, lambda: False, backend_selection=selected, settings=cfg, approval_journal=approval_journal)
            except BaseException:
                if child_model is not model:
                    from agent.models.stream_lifecycle import close_model_http_clients

                    close_model_http_clients(child_model)
                raise
            child.owns_model_clients = child_model is not model
            return child

        rt = SubAgentRuntime(manager, manager.log_store, _prepare_child, cfg.subagents.model or str(get_model_identifier(model) or type(model).__name__), cfg.subagents.reasoning_effort or "default", child_depth=spec.depth + 1, owner_controller=run_controller)
        tools.extend(build_subagent_tools(rt, manager, manager.log_store, names=task_names, allow_background=kind == "root" and bool(cfg.subagents.background)))

    tools = [t for t in tools if t.name not in spec.hidden_tools]
    auto_guard = auto_middleware[0] if auto_middleware else None
    edit_coord = EditBatchCoordinator(is_eligible=(auto_guard.is_call_approved_for_batch if auto_guard else None), is_cancelled=lambda: run_controller.cancel_requested)
    if auto_guard is not None:
        auto_guard.set_edit_coordinator(edit_coord)
    ws_mw = WorkspaceFilesystemMiddleware(backend=fs_backend, tools=filesystem_tools, edit_coordinator=edit_coord)
    try:
        graph = create_deep_agent(
            model=model, tools=tools, system_prompt=prompt,
            middleware=[
                EditBatchPlanMiddleware(edit_coord), *auto_middleware,
                RuntimeConfigGateMiddleware(run_controller.has_pending_config),
                PauseGateMiddleware(lambda: run_controller.pause_requested or should_pause()),
                RecoveryContextMiddleware(), EnvironmentContextMiddleware(), CurrentTimeMiddleware(cfg.ui_timezone),
                UsageIdentityMiddleware(), SteeringMiddleware(run_controller),
                ToolCancelMiddleware(run_controller, is_committed=edit_coord.has_committed),
                EditBatchExecuteMiddleware(ws_mw), ToolArgHintMiddleware(), WriteOperationMiddleware(fs_backend),
                AttachmentMaterializationMiddleware(), ws_mw,
                *([SkillsMiddleware(backend=fs_backend, sources=skill_sources, system_prompt=SKILLS_SYSTEM_PROMPT.replace("read_file", "read"))] if skill_sources else []),
                *([MCPMiddleware(mcp, mcp_tools)] if include_mcp else []),
                *([HiddenToolsMiddleware(spec.hidden_tools)] if spec.hidden_tools else []),
                context_middleware, compact_middleware,
            ],
            skills=skill_sources, backend=fs_backend, interrupt_on=None if auto_middleware else hitl or None,
            checkpointer=saver, name="deep-agent-template",
        )
        prepared = PreparedAgent(
            graph=graph, backend=fs_backend, model=model, spec=spec, permission_mode=permission, interrupt_on=hitl,
            system_prompt=prompt,
            model_tool_names=tuple(n for n in graph.nodes["tools"].bound.tools_by_name if n not in spec.hidden_tools),
            exposed_tool_names=[t.name for t in tools if t.name != "request_human_input"],
            filesystem_tools=[n for n in filesystem_tools if n not in spec.hidden_tools],
            execution_mode=execution_mode, security_warning=security_warning, checkpointer=saver,
            run_controller=run_controller, pause_condition=should_pause, context_manager=context_manager,
            compact_middleware=compact_middleware, owned_extra_models=owned_extra_models,
            backend_selection=selected, sandbox_pool=sandbox_pool, skill_sources=tuple(skill_sources or ()),
            subagent_manager=manager, approval_guard=approval_guard,
        )
        if mcp is not None and mcp_revision is not None:
            mcp.commit(mcp_revision)
        return prepared
    except BaseException:
        if owned_extra_models:
            from agent.models.stream_lifecycle import close_model_http_clients

            for extra_model in owned_extra_models:
                close_model_http_clients(extra_model)
        if mcp is not None and mcp_revision is not None:
            mcp.discard(mcp_revision)
        raise


def create_agent(
    *, model: BaseChatModel | None = None, checkpointer: Any | None = None, should_pause: Callable[[], bool] | None = None,
    instructions: str | None = None, extra_tools: list[BaseTool] | None = None, interrupt_on: dict[str, Any] | None = None,
    skills: list[str] | None = None, settings: Settings | None = None, backend: BackendProtocol | None = None,
    sandbox_config: SandboxConfig | None = None, run_controller: RunController | None = None, mcp: Any | None = None,
    role: str = "main", permission_mode: PermissionMode | str | None = None,
    backend_selection: BackendSelection | None = None, thread_id: str | None = None,
) -> PreparedAgent:
    cfg = settings or Settings()
    if role not in {"main", "subagent"}:
        raise ValueError("Unknown agent role")
    spec = AgentSpec(
        role=role, settings=cfg, trust_env=cfg.trust_env,
        instructions=instructions if instructions is not None else cfg.agent_instructions,
        tools=tuple(extra_tools or ()), hidden_tools=cfg.hidden_tools,
        skills=tuple(skills) if skills is not None else None, backend=backend,
        sandbox=sandbox_config or cfg.sandbox, deepseek_api_key=cfg.resolved_deepseek_api_key,
    )
    if role == "subagent":
        interrupt_on = {}
    permission = permission_mode_from_interrupt_on(interrupt_on) if interrupt_on is not None else PermissionMode.ASK
    if permission_mode is not None:
        permission = PermissionMode(permission_mode)
        if interrupt_on is not None and role != "subagent":
            raise ValueError("Specify permission_mode or interrupt_on")
    eff_interrupt = interrupt_on
    if interrupt_on:
        defaults = interrupt_on_for_mode(PermissionMode.ASK) or {}
        for name, rule in defaults.items():
            if name in interrupt_on and interrupt_on[name] != rule:
                raise ValueError(f"Cannot override the default approval rule for {name}")
        eff_interrupt = {**defaults, **interrupt_on}
    default_model = model or build_chat_model(cfg.active_profile, streaming=True, trust_env=cfg.trust_env, timeout=cfg.request_timeout, http_proxy_mode=cfg.http_proxy_mode, session_id=thread_id)
    return build_agent(
        spec, default_model, permission, checkpointer, run_controller or RunController(), should_pause or (lambda: False),
        interrupt_on_override=eff_interrupt, mcp=mcp if role == "main" else None, backend_selection=backend_selection, thread_id=thread_id,
    )


def _default_skill_sources(backend: BackendProtocol) -> list[str] | None:
    return [f"{SKILLS_ROOT}/"] if getattr(backend, "skills_dir", None) is not None else None


def _project_harness_profile(model: BaseChatModel, spec: str | None) -> HarnessProfile:
    return _HARNESS_PROFILE


def _install_harness_profile() -> None:
    with _PROFILE_LOCK:
        resolver = getattr(deepagents_graph, "_harness_profile_for_model", None)
        if resolver is _project_harness_profile:
            return
        installed = version("deepagents")
        if installed != "0.7.35" or resolver is None or resolver is not getattr(harness_profiles, "_harness_profile_for_model", None) or tuple(signature(resolver).parameters) != ("model", "spec"):
            raise RuntimeError(f"Incompatible DeepAgents {installed} harness resolver. Expected DeepAgents 0.7.35 graph._harness_profile_for_model(model, spec).")
        deepagents_graph._harness_profile_for_model = _project_harness_profile


def _node_kind(spec: AgentSpec, controller: RunController, cfg: Settings) -> NodeKind:
    if getattr(controller, "background_leaf", False):
        return "async"
    if spec.role != "main" and not cfg.subagents.may_create_subagent(spec.depth):
        return "max_depth"
    return "root" if spec.role == "main" else "sync"
