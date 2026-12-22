from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
import tempfile
from threading import Lock
import time
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

from deepagents.backends.protocol import BackendProtocol
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.types import Command

from agent.bootstrap.config import Settings
from agent.bootstrap.factory import AgentSpec, PreparedAgent, build_agent
from agent.context.contracts import CompactionReason, ContextBudget, StructuredTaskState
from agent.context.ledger import collect_task_state, render_live_overlay
from agent.context.manager import SUMMARIZATION_EVENT_KEY, SUMMARIZATION_SESSION_ID_KEY
from agent.context.projection import apply_event_to_messages
from agent.core.io_atomic import private_runtime_dir
from agent.execution.backend import BackendSelection, sandbox_pool_of
from agent.execution.environment import (
    EnvironmentCache,
    EnvironmentSnapshot,
    bubblewrap_backend,
    probe_sandbox,
    render_environment_context,
    reset_environment_cache,
    set_environment_cache,
)
from agent.execution.filesystem import WorkspaceCompositeBackend
from agent.execution.ownership import reset_root_session_id, set_root_session_id
from agent.execution.policy import SandboxConfig, SandboxMode
from agent.execution.pool import SandboxPool
from agent.middleware.model_hooks import (
    reset_attachment_store,
    reset_recovery_context,
    set_attachment_store,
    set_recovery_context,
)
from agent.models.client import build_chat_model
from agent.models.messages import DeltaHandler, StreamDeltaCallback, merge_stream_callbacks, message_text
from agent.models.profile import InputKind, ModelProfile
from agent.models.stream_lifecycle import reset_stream_owner, set_stream_owner
from agent.redaction import SecretRef
from agent.runtime.cancellation import reset_output_emitter, set_output_emitter
from agent.runtime.configuration import RuntimeConfiguration
from agent.runtime.contracts import (
    CompactResult,
    InterruptKind,
    InterruptState,
    RunEvent,
    RunEventHandler,
    RunResult,
    TurnTiming,
    observation_scope,
)
from agent.runtime.control import RunController
from agent.runtime.events import (
    _emit,
    _last_message_id,
    _tool_decisions,
    _usage_from_messages,
    cancelled_result,
    final_answer_committed,
    interrupt_kind_from_state,
    update_tool_events,
)
from agent.runtime.graph_execution import GraphExecution
from agent.runtime.permissions import (
    PermissionMode,
    allow_mode_available,
    allow_mode_unavailable_reason,
    interrupt_on_for_mode,
    parse_permission_mode,
    permission_available,
    permission_mode_from_interrupt_on,
)
from agent.runtime.reconciler import (
    ExecutionsPort,
    SecretsPort,
    TasksPort,
    apply_pending_runtime_config,
    apply_restore_plan,
    apply_sandbox_mode,
    ensure_runtime_ready,
    load_and_commit_switch,
    rebuild_prepared,
)
from agent.secrets.store import (
    ManagedStorage,
    SecretScope,
    SecretStore,
    SecretSubmission,
    validate_secret_name,
    validate_secret_scope,
)
from agent.sessions.attachments import AttachmentStore
from agent.sessions.contracts import RecoveryContext, SessionInfo, StopReason
from agent.sessions.images import (
    ATTACHMENT_META_KEY,
    MAX_IMAGES_PER_MESSAGE,
    AttachmentCleanupResult,
    ImageAttachment,
    ImageAttachmentRef,
    refs_to_dicts,
)
from agent.sessions.lifecycle import SessionRuntime
from agent.sessions.locks import SessionLockBusyError
from agent.sessions.reader import read_snapshot
from agent.sessions.snapshots import SessionSnapshot, SessionSwitchResult
from agent.sessions.store import SessionStore, workspace_state_path
from agent.sessions.summary import SummaryEligibility, redact_summary_input
from agent.ssh.backend import SSHExecutionBackend
from agent.ssh.manager import SSHManager
from agent.subagents.notifications import NOTIFICATION_KEY, notification_message
from agent.tools.human_input import validate_human_input_values

CLOSE_DRAIN_SECONDS = 30.0
MODEL_STREAM_CLOSE_SECONDS = 5.0
MODEL_STREAM_UNCLOSED = "Cancelled, but the model request did not confirm it stopped"


def _exclusive_operation(method: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(method)
    def guarded(self: AgentRunner, *args: Any, **kwargs: Any) -> Any:
        if self._closed:
            raise RuntimeError("Runner is closed")
        if not self._operation_lock.acquire(blocking=False):
            raise RuntimeError("Runner already has an active operation")
        if self._closed:
            self._operation_lock.release()
            raise RuntimeError("Runner is closed")
        reservation = self.control.reserved_generation
        try:
            return method(self, *args, **kwargs)
        finally:
            if reservation is not None:
                self.control.release_reservation(reservation)
            self._operation_lock.release()

    return guarded


def _user_turn_text(graph_input: Any) -> str:
    if not isinstance(graph_input, dict):
        return ""
    texts = [
        text for msg in (graph_input.get("messages") or ())
        if isinstance(msg, HumanMessage)
        and NOTIFICATION_KEY not in (getattr(msg, "additional_kwargs", None) or {})
        and (text := message_text(msg).strip())
    ]
    return "\n\n".join(texts)


class AgentRunner:
    def __init__(
        self, *, prepared: PreparedAgent | None = None, model: BaseChatModel | None = None,
        checkpointer: Any | None = None, backend: BackendProtocol | None = None,
        sandbox_config: SandboxConfig | None = None, thread_id: str | None = None,
        on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None,
        session_store: SessionStore | None = None, enable_sessions: bool = False,
        persist_on_first_message: bool = False, workspace: Path | None = None,
        settings: Settings | None = None, model_id: str | None = None,
        mcp_manager: Any | None = None, secret_store: SecretStore | None = None,
    ) -> None:
        if prepared is not None and (backend is not None or sandbox_config is not None):
            raise ValueError("prepared already defines the backend and sandbox configuration")
        self.control = prepared.run_controller if prepared is not None and prepared.run_controller is not None else RunController()
        self.control.set_event_handler(self._on_control_event)
        self.on_delta, self.on_event, self._event_handler = on_delta, on_event, None
        self._seen_tool_calls: set[str] = set()
        self._subagent_tool_ids: set[str] = set()
        self.settings, self._summary_eligibility = settings, SummaryEligibility()
        self._sandbox_config = sandbox_config or (settings.sandbox if settings else None)
        self._busy, self._operation_lock = False, Lock()
        self.configuration = RuntimeConfiguration()
        configured_mode: SandboxMode = self._sandbox_config.mode if self._sandbox_config is not None else "restricted"
        self._configured_sandbox_mode = configured_mode
        self.configuration.sandbox_mode = configured_mode
        self._context_usage_invalidated, self._resume_context = False, None
        self._environment = EnvironmentCache()
        self.control.environment_cache = self._environment
        self._closed = self._close_completed = False
        self.mcp, self._runtime = mcp_manager, None
        secrets_dir = (
            (settings.config_dir if settings is not None else None)
            or (self._sandbox_config.protected_config_dir if self._sandbox_config is not None else None)
            or (prepared.spec.settings.config_dir if prepared is not None and prepared.spec.settings is not None else None)
        )
        self.secret_store = secret_store if secret_store is not None else SecretStore(secrets_dir)
        self.secrets, self.executions, self.tasks = SecretsPort(self), ExecutionsPort(self), TasksPort(self)
        self._committed_secret_interactions: dict[str, dict[str, str]] = {}
        self.control.secret_refs_provider = self.summary_secrets
        self.control.task_state_provider = self._collect_task_state
        self.control.live_overlay_provider = self._render_live_overlay
        if self.mcp is not None and callable(bind_mcp := getattr(self.mcp, "set_secret_store", None)):
            bind_mcp(self.secret_store)
        self.session_store = session_store
        if self.session_store is None and enable_sessions:
            self.session_store = SessionStore.for_workspace(workspace or (self._sandbox_config.workspace if self._sandbox_config else Path.cwd()))
        self._attachment_tempdir: tempfile.TemporaryDirectory[str] | None = None
        if self.session_store is not None:
            self.attachment_store = self.session_store.attachment_store
        else:
            self._attachment_tempdir = tempfile.TemporaryDirectory(prefix="deep-agent-attachments-")
            self.attachment_store = AttachmentStore(Path(self._attachment_tempdir.name))
        saver = checkpointer
        if saver is not None and self.session_store is not None and saver is not self.session_store.checkpointer:
            raise ValueError("checkpointer must be the session store checkpointer")
        saver = saver or (self.session_store.checkpointer if self.session_store is not None else (prepared.checkpointer if prepared is not None else None))

        cfg = settings or Settings()
        profile = cfg.get_profile(model_id) if model_id else cfg.active_profile
        self.configuration.current_model_id = profile.id
        self._owns_chat_model = model is None and prepared is None
        initial_model = model or (
            prepared.model if prepared is not None else build_chat_model(
                profile, attachment_store=self.attachment_store, trust_env=cfg.trust_env,
                http_proxy_mode=cfg.http_proxy_mode, timeout=cfg.request_timeout, session_id=thread_id,
            )
        )
        object.__setattr__(initial_model, "_deep_agent_model_id", self.configuration.current_model_id)
        self._spec = prepared.spec if prepared is not None else AgentSpec(
            settings=cfg, trust_env=cfg.trust_env, instructions=cfg.agent_instructions,
            hidden_tools=cfg.hidden_tools, backend=backend,
            sandbox=self._sandbox_config or cfg.sandbox, deepseek_api_key=cfg.resolved_deepseek_api_key,
        )
        self._pause_condition = prepared.pause_condition if prepared is not None else (lambda: False)
        self._custom_interrupt_on = None
        if prepared is not None and prepared.interrupt_on and prepared.permission_mode is not PermissionMode.AUTO:
            from agent.mcp.contracts import is_managed_mcp_name

            native = {n: r for n, r in prepared.interrupt_on.items() if not is_managed_mcp_name(n)}
            if native and native != (interrupt_on_for_mode(PermissionMode.ASK) or {}):
                self._custom_interrupt_on = native
        if prepared is not None:
            inferred = prepared.permission_mode or permission_mode_from_interrupt_on(prepared.interrupt_on)
            if inferred is PermissionMode.ALLOW and not allow_mode_available(prepared.execution_mode):
                raise ValueError(allow_mode_unavailable_reason(prepared.execution_mode))
            self.configuration.permission_mode = inferred
        reuse_prepared = (
            prepared is not None and saver is prepared.checkpointer and initial_model is prepared.model
            and mcp_manager is None and (settings is None or prepared.spec.settings == settings)
        )
        override = (self._custom_interrupt_on if self.configuration.permission_mode is PermissionMode.ASK else None) if mcp_manager is not None else (prepared.interrupt_on if prepared is not None else None)
        self.prepared = prepared if reuse_prepared else build_agent(
            self._spec, initial_model, self.configuration.permission_mode, saver,
            self.control, self._pause_condition, interrupt_on_override=override,
            backend_selection=prepared.backend_selection if prepared is not None else None,
            mcp=mcp_manager, settings=settings,
        )
        if reuse_prepared and self.prepared.context_manager is not None:
            self.prepared.context_manager.task_state_provider = self._collect_task_state
            self.prepared.context_manager.live_overlay_provider = self._render_live_overlay
        self._local_backend_selection, self._local_spec_backend = self.prepared.backend_selection, self._spec.backend
        local_ws = workspace or (self._sandbox_config.workspace if self._sandbox_config else Path.cwd())
        protected_local: list[Path] = [*(self._sandbox_config.protected_files if self._sandbox_config else ())]
        if self._sandbox_config is not None and self._sandbox_config.protected_config_dir is not None:
            protected_local.append(self._sandbox_config.protected_config_dir)
            protected_local.append(private_runtime_dir(self._sandbox_config.protected_config_dir))
        if secrets_dir is not None:
            protected_local.append(secrets_dir)
        protected_local.append(private_runtime_dir(secrets_dir))
        self.ssh = SSHManager(config_dir=secrets_dir, secret_store=self.secret_store, local_workspace=local_ws, protected_local_paths=protected_local)
        self._bind_backend_secrets()
        self._checkpointer, self._chat_model = self.prepared.checkpointer, initial_model

        self._runtime = SessionRuntime(
            session_store=self.session_store, checkpointer=self._checkpointer,
            settings=self.settings.model_catalog if self.settings is not None else None,
            persist_on_first_message=persist_on_first_message,
        )
        self._runtime.acquire_initial(thread_id, model_id=self.configuration.current_model_id, permission_mode=self.configuration.permission_mode.value)
        if self.session_store is not None and (saved := self.session_store.get(self.thread_id)) is not None:
            plan = self._runtime.restore_plan(saved, execution_mode=self.prepared.execution_mode, auto_available=self.auto_available())
            try:
                apply_restore_plan(self, plan)
            except Exception:
                self._runtime.release()
                raise
            for notice in plan.notices:
                _emit(self.on_event, RunEvent(type="runtime_config_failed", content=notice))
            self.configuration.pending_reasoning_effort = saved.pending_reasoning_effort
            self.configuration.pending_model_id = saved.pending_model_id
            self.configuration.pending_permission_mode = parse_permission_mode(saved.pending_permission_mode or "")
        try:
            ensure_runtime_ready(self, self.thread_id)
        except Exception:
            self._runtime.release()
            raise
        self.control.set_pending_config_check(self._has_pending_runtime_config)
        self.state_path = self.session_store.path if self.session_store is not None else workspace_state_path(workspace or Path.cwd())

    @property
    def thread_id(self) -> str:
        assert self._runtime is not None and self._runtime.thread_id is not None
        return self._runtime.thread_id

    def _require_active_session(self) -> None:
        assert self._runtime is not None
        if self._runtime.is_blank_draft and self._runtime.pending_switch is None:
            return
        if self._runtime.lease is None:
            raise RuntimeError("This runner owns no session; start or switch to one first")
        if self._runtime.lease.thread_id != self.thread_id:
            raise RuntimeError("The session lease does not cover the active thread")
        if self._runtime.pending_switch is not None:
            raise RuntimeError("A session switch is in progress")

    def _require_open_session(self) -> None:
        if self._closed:
            raise RuntimeError("Runner is closed")
        self._require_active_session()

    def list_models(self) -> list[ModelProfile]:
        return list(self.settings.list_profiles()) if self.settings is not None else []

    def current_model(self) -> ModelProfile | None:
        if self.settings is None:
            return None
        try:
            return self.settings.get_profile(self.configuration.current_model_id)
        except KeyError:
            return self.settings.active_profile

    def pending_model(self) -> ModelProfile | None:
        with self.configuration.lock:
            model_id = self.configuration.pending_model_id
        if model_id is None or self.settings is None:
            return None
        try:
            return self.settings.get_profile(model_id)
        except KeyError:
            return None

    def pending_permission_mode(self) -> PermissionMode | None:
        with self.configuration.lock:
            return self.configuration.pending_permission_mode

    def sandbox_mode(self) -> SandboxMode:
        return self.configuration.sandbox_mode

    def pending_sandbox_mode(self) -> SandboxMode | None:
        with self.configuration.lock:
            return self.configuration.pending_sandbox_mode

    def request_sandbox_mode(self, mode: str) -> SandboxMode:
        self._require_open_session()
        return self.configuration.request_sandbox(mode)

    def active_ssh_backend(self) -> SSHExecutionBackend | None:
        return self.prepared.backend if isinstance(self.prepared.backend, SSHExecutionBackend) else None

    def is_ssh_active(self) -> bool:
        return self.active_ssh_backend() is not None

    def ssh_status(self) -> dict[str, Any]:
        if (b := self.active_ssh_backend()) is None:
            return {"active": False, "connected": False}
        p = b.profile
        return {
            "active": True, "connected": not b.disconnected, "alias": p.alias, "target": p.display_target(),
            "remote_dir": b.workspace_root, "scope": b.scope, "forwards": b.connection.list_forwards(),
            "disconnect_reason": b.disconnect_reason, "os_name": b.remote_info.get("os_name", "unknown"),
            "user": b.remote_info.get("user", p.user or "unknown"),
        }

    def pending_ssh_action(self) -> tuple[str, Any] | None:
        with self.configuration.lock:
            return self.configuration.pending_ssh_action

    @staticmethod
    def _discard_pending_ssh_action(action: tuple[str, Any] | None, *, keep: SSHExecutionBackend | None = None) -> None:
        if action is not None and action[0] == "activate" and isinstance(action[1], SSHExecutionBackend) and action[1] is not keep:
            try:
                action[1].close(stop_services=False)
            except Exception:  # noqa: BLE001
                pass

    def request_ssh_activate(self, backend: SSHExecutionBackend) -> None:
        try:
            self._require_open_session()
        except BaseException:
            backend.close(stop_services=False)
            raise
        with self.configuration.lock:
            superseded = self.configuration.pending_ssh_action
            self.configuration.pending_ssh_action = ("activate", backend)
        self._discard_pending_ssh_action(superseded, keep=backend)

    def request_ssh_deactivate(self, *, stop_services: bool = False) -> None:
        self._require_open_session()
        with self.configuration.lock:
            superseded = self.configuration.pending_ssh_action
            self.configuration.pending_ssh_action = ("deactivate", bool(stop_services))
        self._discard_pending_ssh_action(superseded)

    def _has_pending_runtime_config(self) -> bool:
        return self.configuration.has_pending() or (self.mcp is not None and self.mcp.toolset_dirty())

    def _save_pending_config(self) -> None:
        if self.session_store is not None:
            cfg = self.configuration
            self.session_store.set_pending_config(
                self.thread_id, model_id=cfg.pending_model_id, reasoning_effort=cfg.pending_reasoning_effort,
                permission_mode=cfg.pending_permission_mode.value if cfg.pending_permission_mode else None,
            )

    def reasoning_effort(self) -> str:
        return self.configuration.reasoning_effort

    def pending_reasoning_effort(self) -> str | None:
        with self.configuration.lock:
            return self.configuration.pending_reasoning_effort

    def request_model_change(self, id_or_prefix: str, *, reasoning_effort: str | None = None) -> ModelProfile:
        self._require_open_session()
        if self.settings is None:
            raise RuntimeError("Model switching requires Settings with llm.models")
        profile = self.settings.get_profile(id_or_prefix)
        with self.configuration.lock:
            self.configuration.request_model(profile, reasoning_effort)
            self._save_pending_config()
        return profile

    def auto_available(self) -> bool:
        return permission_available(PermissionMode.AUTO, execution_mode=self.prepared.execution_mode, has_deepseek_key=bool(self._spec.deepseek_api_key))

    def request_permission_change(self, mode: PermissionMode | str) -> PermissionMode:
        self._require_open_session()
        parsed = parse_permission_mode(mode) if isinstance(mode, str) else mode
        with self.configuration.lock:
            if parsed == PermissionMode.AUTO and not self.auto_available():
                mode = PermissionMode.ASK
            mode = self.configuration.request_permission(mode, self.prepared.execution_mode)
            self._save_pending_config()
        return mode

    def apply_pending_config_if_idle(self, handler: RunEventHandler | None = None, *, lock_timeout: float = 0) -> bool:
        if self._closed:
            raise RuntimeError("Runner is closed")
        if not self._operation_lock.acquire(timeout=lock_timeout):
            return False
        try:
            if self._closed:
                raise RuntimeError("Runner is closed")
            if self.current_interrupt() is not None:
                return False
            with self.configuration.lock:
                has_env = self.configuration.pending_sandbox_mode is not None or self.configuration.pending_ssh_action is not None
            if has_env and self.tasks.background_count:
                return False
            self._apply_pending_runtime_config(handler)
            return True
        finally:
            self._operation_lock.release()

    def _apply_pending_runtime_config(self, handler: RunEventHandler | None = None) -> None:
        apply_pending_runtime_config(self, handler)

    def _apply_sandbox_mode(self, mode: SandboxMode) -> None:
        apply_sandbox_mode(self, mode)

    def supports_input(self, kind: InputKind) -> bool:
        p = self.current_model()
        return kind == "text" if p is None else p.supports_input(kind)

    def supports_next_input(self, kind: InputKind) -> bool:
        p = self.pending_model() or self.current_model()
        return kind == "text" if p is None else p.supports_input(kind)

    def context_window(self) -> int:
        p = self.current_model()
        return 0 if p is None else p.context_window

    def model_metrics_history(self) -> list[dict[str, Any]]:
        return self.session_store.model_metrics_history(self.thread_id) if self.session_store is not None else []

    def _collect_task_state(self, raw_messages: Sequence[Any]) -> StructuredTaskState:
        tid = self._runtime.thread_id if self._runtime is not None else ""
        active_execs = self.executions.list_active(tid) if tid else []
        mgr = self.tasks._manager()
        subagent_tasks = mgr.tasks_for(tid) if (mgr is not None and tid) else []
        journal = getattr(self._checkpointer, "_auto_approval_journal", None)
        approvals = journal.thread_summary(tid) if (journal is not None and tid) else ""
        pending_str = ""
        try:
            intr = self.current_interrupt()
            if intr is not None:
                tools = ", ".join(str(c.get("name") or "") for c in intr.pending_tools if c.get("name"))
                pending_str = f"{intr.kind.value}" + (f" ({tools})" if tools else "")
        except Exception:  # noqa: BLE001
            pending_str = ""
        modes = (
            f"execution={self.prepared.execution_mode.value}, "
            f"sandbox={self.configuration.sandbox_mode}, "
            f"permission={self.configuration.permission_mode.value}"
        )
        workspace = None if self.is_ssh_active() else (
            self._sandbox_config.workspace if self._sandbox_config is not None else None
        )
        return collect_task_state(
            raw_messages,
            workspace=workspace,
            probe_git=workspace is not None,
            active_executions=active_execs,
            subagent_tasks=subagent_tasks,
            approvals_summary=approvals,
            pending_interaction=pending_str,
            runtime_modes=modes,
        )

    def _render_live_overlay(self) -> str:
        tid = self._runtime.thread_id if self._runtime is not None else ""
        active_execs = self.executions.list_active(tid) if tid else []
        mgr = self.tasks._manager()
        subagent_tasks = [
            t for t in (mgr.tasks_for(tid) if (mgr is not None and tid) else ())
            if t.get("status") == "running"
        ]
        return render_live_overlay(active_executions=active_execs, subagent_tasks=subagent_tasks)

    def context_budget(self) -> ContextBudget:
        """Compute unified request-level context budget for the next outgoing model call."""
        window = self.context_window()
        if not window and self.prepared.model is not None and isinstance(prof := self.prepared.model.profile, dict) and isinstance(prof.get("max_input_tokens"), int):
            window = prof["max_input_tokens"]
        try:
            state = self.prepared.graph.get_state(self._thread_config())
            values = state.values or {}
            raw = list(values.get("messages", []) or [])
            event = values.get(SUMMARIZATION_EVENT_KEY)
            if (cm := self.prepared.context_manager) is not None:
                budget = cm.compute_budget(
                    raw,
                    event=event,
                    model_id=self.configuration.current_model_id,
                    system_message=self.prepared.system_prompt or None,
                )
                if self._context_usage_invalidated and budget.last_input_tokens is not None:
                    return replace(budget, last_input_tokens=None, last_output_tokens=None, cached_input_tokens=None, usage_valid=False)
                return budget
        except Exception:  # noqa: BLE001
            pass
        return ContextBudget(
            last_input_tokens=None,
            estimated_input_tokens=0,
            cached_input_tokens=None,
            effective_context_limit=window,
            reserved_output_tokens=0,
            available_input_tokens=window if window > 0 else None,
        )

    def latest_usage(self) -> dict[str, int]:
        try:
            state = self.prepared.graph.get_state(self._thread_config())
            if self._context_usage_invalidated:
                return {}
            values = state.values or {}
            messages = list(values.get("messages", []) or [])
            event = values.get(SUMMARIZATION_EVENT_KEY)
            if event is not None:
                # Validate projection cleanly so corrupt event payloads degrade to unknown usage.
                apply_event_to_messages(messages, event)
            return _usage_from_messages(messages, model_id=self.configuration.current_model_id, event=event)
        except Exception:  # noqa: BLE001
            return {}

    @_exclusive_operation
    def compact_context(
        self,
        *,
        reason: CompactionReason = "manual",
        instructions: str | None = None,
        force: bool = True,
    ) -> CompactResult:
        self._require_active_session()
        self._require_empty_input_queue()
        if (cm := self.prepared.context_manager) is None:
            raise RuntimeError("Context manager is unavailable")
        config = self._thread_config()
        state = self.prepared.graph.get_state(config)
        if getattr(state, "next", ()) or self.current_interrupt() is not None:
            raise RuntimeError("Finish the pending interaction before compacting")
        values = state.values or {}
        raw_messages = list(values.get("messages", []) or [])
        prev_event = values.get(SUMMARIZATION_EVENT_KEY)
        prev_sid = values.get(SUMMARIZATION_SESSION_ID_KEY)
        window = self.context_window() or cm.context_window
        budget_before = cm.compute_budget(
            raw_messages,
            event=prev_event,
            model_id=self.configuration.current_model_id,
            system_message=self.prepared.system_prompt or None,
        )
        used = budget_before.last_input_tokens if budget_before.last_input_tokens is not None else budget_before.estimated_input_tokens

        self._busy = True
        self.control.begin_run()
        _emit(self.on_event, RunEvent(type="compaction_started"))
        try:
            outcome = cm.compact(
                raw_messages=raw_messages,
                previous_event=prev_event,
                session_id=prev_sid,
                reason=reason,
                instructions=instructions,
                force=force,
                task_state=self._collect_task_state(raw_messages),
                state_files=values.get("files"),
                system_message=self.prepared.system_prompt or None,
            )
            if outcome.status != "compacted" or outcome.event is None:
                return CompactResult(
                    status=outcome.status,
                    used_tokens=budget_before.last_input_tokens,
                    window_tokens=window,
                    message=outcome.message,
                    before_tokens=outcome.before_tokens,
                    after_tokens=outcome.after_tokens,
                    budget=budget_before,
                )
            update: dict[str, Any] = {
                SUMMARIZATION_EVENT_KEY: outcome.event,
            }
            if outcome.session_id is not None:
                update[SUMMARIZATION_SESSION_ID_KEY] = outcome.session_id
            if outcome.files_update:
                update["files"] = outcome.files_update
            self.prepared.graph.update_state(config, update)
            if self.prepared.graph.get_state(config).next:
                raise RuntimeError("Compaction left the agent with a pending graph step")
            self._context_usage_invalidated = True
            if self.session_store is not None:
                self.session_store.touch(self.thread_id, last_run_status=StopReason.STOP)
            post_budget = self.context_budget()
            return CompactResult(
                status="compacted",
                used_tokens=used,
                window_tokens=window,
                message=outcome.message,
                before_tokens=outcome.before_tokens,
                after_tokens=outcome.after_tokens,
                summarized_count=outcome.summarized_count,
                file_path=outcome.file_path,
                budget=post_budget,
            )
        finally:
            _emit(self.on_event, RunEvent(type="compaction_finished"))
            self._busy = False
            self.control.end_run()

    def permission_mode(self) -> PermissionMode:
        return self.configuration.permission_mode

    def _build_chat_model(self, *args: Any, **kwargs: Any) -> BaseChatModel:
        return build_chat_model(*args, **kwargs)

    def _rebuild_prepared(
        self, *, model: BaseChatModel | None = None, permission_mode: PermissionMode | None = None,
        thread_id: str | None = ..., backend_selection: BackendSelection | None = ...,  # type: ignore[assignment]
        owns_model: bool | None = None,
    ) -> None:
        rebuild_prepared(
            self, model=model, permission_mode=permission_mode,
            thread_id=thread_id, backend_selection=backend_selection, owns_model=owns_model,
        )

    def _bind_backend_secrets(self) -> None:
        if callable(bind := getattr(self.prepared.backend, "set_secret_provider", None)):
            bind(
                lambda sid, refs: self.secret_store.resolve_sandbox_secrets(refs, session_id=sid),
                self.summary_secrets,
                (self.secret_store.acquire_redaction_hold, self.secret_store.release_redaction_hold),
            )

    @property
    def sandbox_pool(self) -> SandboxPool | None:
        return self.executions.pool

    def _end_sandbox_session(self, reason: str) -> bool:
        confirmed = True
        pool = self.executions.pool
        if pool is not None:
            if not pool.shutdown(reason):
                confirmed = False
        if self._local_backend_selection is not None and (lp := sandbox_pool_of(self._local_backend_selection.backend)) is not None and lp is not pool:
            if not lp.shutdown(reason):
                confirmed = False
        return confirmed

    def _close_mcp(self) -> None:
        if (m := getattr(self, "mcp", None)) is not None:
            m.close()

    def request_pause(self) -> None:
        self.control.request_pause()

    def request_cancel(self) -> None:
        self.control.cancel()
        self.tasks.cancel_all()

    def reserve_run(self) -> int:
        return self.control.reserve_run()

    def release_run_reservation(self, reservation: int) -> None:
        self.control.release_reservation(reservation)

    def steer(self, text: str) -> None:
        self._require_open_session()
        self.control.steer(text)

    def follow_up(self, text: str) -> None:
        self._require_open_session()
        self.control.follow_up(text)

    def take_unapplied_messages(self) -> list[str]:
        return [item.text for item in self.control.take_unapplied()]

    def summary_secrets(self) -> tuple[SecretRef, ...]:
        return self.secrets.summary_refs()

    def list_sessions(self, *, limit: int = 50) -> list[SessionInfo]:
        assert self._runtime is not None
        return self._runtime.list_sessions(limit=limit)

    def thread_has_content(self, thread_id: str | None = None) -> bool:
        if not (tid := thread_id or self.thread_id):
            return False
        if self.session_store is not None:
            assert self._runtime is not None
            return self._runtime.thread_has_checkpoint(tid)
        try:
            state = self.prepared.graph.get_state({"configurable": {"thread_id": tid}})
        except Exception:  # noqa: BLE001
            return False
        return any(bool(getattr(m, "content", None) or getattr(m, "tool_calls", None)) for m in ((state.values or {}).get("messages", []) or ()))

    def load_session(self, session_id: str) -> SessionSnapshot | None:
        assert self._runtime is not None
        info = self._runtime.resolve(session_id)
        return None if info is None else read_snapshot(self.prepared.graph, info, self.session_store)

    @_exclusive_operation
    def switch_session(self, session_id: str) -> SessionSnapshot:
        result = self._begin_session_switch(session_id, detach_on_busy=False)
        if result.status == "busy":
            raise SessionLockBusyError(f"Session {result.target_id} is already open in another window")
        assert result.snapshot is not None
        return result.snapshot

    @_exclusive_operation
    def begin_session_switch(self, session_id: str) -> SessionSwitchResult:
        return self._begin_session_switch(session_id, detach_on_busy=True)

    @_exclusive_operation
    def complete_session_switch(self, session_id: str, *, cancelled: Callable[[], bool] | None = None) -> SessionSnapshot | None:
        assert self._runtime is not None
        if self._runtime.pending_switch != session_id or self._runtime.lease is not None:
            return None
        if (lease := self._runtime.wait_acquire(session_id, cancelled=cancelled)) is None:
            return None
        if self._closed or self._runtime.pending_switch != session_id or self._runtime.lease is not None or (cancelled and cancelled()):
            lease.release()
            return None
        if (info := self._runtime.get(session_id)) is None:
            self._runtime.clear_pending()
            lease.release()
            raise KeyError(f"Unknown session: {session_id}")
        return load_and_commit_switch(self, info, lease)

    def _begin_session_switch(self, session_id: str, *, detach_on_busy: bool) -> SessionSwitchResult:
        assert self._runtime is not None
        if (info := self._runtime.resolve(session_id)) is None:
            raise KeyError(f"Unknown session: {session_id}")
        if info.id != self.thread_id:
            self._require_empty_input_queue()
            self.tasks.drop()
        self._runtime.clear_pending()
        owned = self._runtime.owns(info.id)
        lease = None if owned else self._runtime.try_acquire(info.id)
        if lease is None and not owned:
            if detach_on_busy:
                self._runtime.detach_for_wait(info.id)
            return SessionSwitchResult(status="busy", target_id=info.id)
        return SessionSwitchResult(status="switched", target_id=info.id, snapshot=load_and_commit_switch(self, info, lease))

    def _restore_configured_sandbox_mode(self) -> None:
        self.configuration.pending_sandbox_mode = None
        if self.configuration.sandbox_mode == self._configured_sandbox_mode:
            return
        if isinstance(self.prepared.backend, WorkspaceCompositeBackend):
            self.prepared.backend.apply_sandbox_mode(self._configured_sandbox_mode)
        self.configuration.sandbox_mode = self._configured_sandbox_mode

    @_exclusive_operation
    def new_session(self, *, title: str = "") -> SessionInfo:
        assert self._runtime is not None
        self._require_empty_input_queue()
        self.tasks.drop()
        self._resume_context = None
        self.control.clear_pause()
        self.control.set_defer_steering(False)
        self._runtime.clear_pending()
        with self.configuration.lock:
            cfg = self.configuration
            cfg.pending_reasoning_effort = cfg.pending_model_id = cfg.pending_permission_mode = cfg.pending_sandbox_mode = None
            pending_ssh, cfg.pending_ssh_action = cfg.pending_ssh_action, None
        self._discard_pending_ssh_action(pending_ssh)
        self._context_usage_invalidated = False
        info = self._runtime.create_new(
            title=title, model_id=self.configuration.current_model_id,
            permission_mode=self.configuration.permission_mode.value, reasoning_effort=self.configuration.reasoning_effort,
        )
        self._environment.invalidate(info.id)
        ensure_runtime_ready(self, info.id)
        return info

    def close(self) -> None:
        assert self._runtime is not None
        if self._closed and self._close_completed:
            return
        self._closed = True
        self._runtime.abort_wait()
        if self._busy:
            self.request_cancel()
        self.tasks.drop(wait=MODEL_STREAM_CLOSE_SECONDS)
        if drained := self._operation_lock.acquire(timeout=CLOSE_DRAIN_SECONDS):
            self._operation_lock.release()
        sandbox_closed = self._end_sandbox_session("agent session closed")
        if not drained:
            raise RuntimeError("Runner close timed out with a run still active; the session lease is kept until the run drains and close is retried")
        if not self.control.wait_model_streams_closed(MODEL_STREAM_CLOSE_SECONDS):
            raise RuntimeError("Runner close could not confirm the model request stopped; the session lease is kept until it closes and close is retried")
        if not sandbox_closed:
            raise RuntimeError("Runner close could not confirm sandbox termination; the session lease is kept until sandbox cleanup succeeds and close is retried")
        if (mgr := self.tasks._manager()) is not None:
            mgr.reap_closed()
        self._close_mcp()
        if extra := getattr(self.prepared, "owned_extra_models", ()):
            from agent.models.stream_lifecycle import close_model_http_clients

            for extra_model in extra:
                close_model_http_clients(extra_model)
            self.prepared.owned_extra_models = ()
        if self._owns_chat_model and self._chat_model is not None:
            from agent.models.stream_lifecycle import close_model_http_clients

            close_model_http_clients(self._chat_model)
            self._owns_chat_model = False
        with self.configuration.lock:
            pending_ssh, self.configuration.pending_ssh_action = self.configuration.pending_ssh_action, None
        self._discard_pending_ssh_action(pending_ssh)
        self.ssh.disconnect(stop_services=False)
        self.secret_store.clear_all_sessions()
        self.secret_store.prune_retired(force=True)
        self._committed_secret_interactions.clear()
        self._close_completed = True
        self._runtime.close()
        if self._attachment_tempdir is not None:
            self._attachment_tempdir.cleanup()
            self._attachment_tempdir = None

    def _require_empty_input_queue(self) -> None:
        if self.control.pending_steering_count() or self.control.pending_follow_up_count():
            raise RuntimeError("Unapplied input belongs to the current session; reclaim it before switching")

    @_exclusive_operation
    def deliver_notifications(self, *, on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None) -> RunResult | None:
        self._require_active_session()
        if self.current_interrupt() is not None or not (notices := self.control.pop_notifications()):
            return None
        try:
            self._apply_pending_runtime_config(on_event)
            if self._resume_context is not None:
                self._resume_context.armed = True
            if self.session_store is not None:
                self.session_store.touch(self.thread_id, last_run_status=StopReason.PENDING)
        except Exception:
            for item in notices:
                self.control.notify(item)
            raise
        return self._stream({"messages": [notification_message(i) for i in notices]}, on_delta=on_delta, on_event=on_event)

    def _validate_images(self, items: Sequence[Any]) -> None:
        if not items:
            return
        if not self.supports_next_input("image"):
            raise ValueError("The current model does not declare image input support")
        if len(items) > MAX_IMAGES_PER_MESSAGE:
            raise ValueError(f"A message can contain at most {MAX_IMAGES_PER_MESSAGE} images")
        if not self._can_materialize_attachments():
            raise RuntimeError("The current custom model does not implement Deep-Agent image attachment resolution")

    @_exclusive_operation
    def invoke(
        self, text: str, *, images: Sequence[ImageAttachment] = (),
        on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None,
    ) -> RunResult:
        self._validate_images(images)
        refs = tuple(self.attachment_store.put(img) for img in images)
        return self._invoke_with_attachment_refs(text, image_refs=refs, on_delta=on_delta, on_event=on_event)

    @_exclusive_operation
    def invoke_with_attachment_refs(
        self, text: str, *, image_refs: Sequence[ImageAttachmentRef] = (),
        on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None,
    ) -> RunResult:
        return self._invoke_with_attachment_refs(text, image_refs=image_refs, on_delta=on_delta, on_event=on_event)

    def _invoke_with_attachment_refs(
        self, text: str, *, image_refs: Sequence[ImageAttachmentRef] = (),
        on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None,
    ) -> RunResult:
        self._require_active_session()
        cur_int = self.current_interrupt()
        if cur_int is not None and cur_int.kind is InterruptKind.RUNTIME_CONFIG_BOUNDARY:
            raise RuntimeError("Pending runtime config recovery must resume before new input")
        if cur_int is None:
            self._apply_pending_runtime_config(on_event)
        refs = tuple(image_refs)
        self._validate_images(refs)
        additional = {ATTACHMENT_META_KEY: refs_to_dicts(refs)} if refs else {}
        if self._resume_context is not None:
            self._resume_context.armed = True
        if self.session_store is not None:
            self._runtime.persist_for_message(
                model_id=self.configuration.current_model_id, permission_mode=self.configuration.permission_mode.value,
                reasoning_effort=self.configuration.reasoning_effort,
            )
            ensure_runtime_ready(self, self.thread_id)
            summary = None
            if self.settings is not None and isinstance(self._chat_model, ChatOpenAI) and self._summary_eligibility.needs_inspection(self.thread_id):
                info = self.session_store.get(self.thread_id)
                summary = self._summary_eligibility.begin(
                    self.thread_id, redact_summary_input(text, self.summary_secrets())[:2000],
                    self.configuration.current_model_id, has_content=self.thread_has_content(), has_summary=bool(info and info.summary),
                )
            title = text.strip().splitlines()[0][:80] if text.strip() else None
            self.session_store.touch(self.thread_id, title=title, last_run_status=StopReason.PENDING)
            if summary is not None:
                _emit(on_event or self.on_event, RunEvent(type="session_summary_requested", result=summary))
        return self._stream({"messages": [HumanMessage(content=text, additional_kwargs=additional)]}, on_delta=on_delta, on_event=on_event)

    def _can_materialize_attachments(self) -> bool:
        return isinstance(self._chat_model, ChatOpenAI) or bool(getattr(self._chat_model, "materializes_attachment_refs", False))

    def store_image(self, image: ImageAttachment) -> ImageAttachmentRef:
        if not self.supports_next_input("image"):
            raise ValueError("The current model does not declare image input support")
        return self.attachment_store.put(image)

    @_exclusive_operation
    def cleanup_attachments(self, *, protected: Sequence[ImageAttachmentRef] = ()) -> AttachmentCleanupResult:
        if self.session_store is None:
            return self.attachment_store.cleanup(set(), protected_storage_keys=(r.storage_key for r in protected))
        return self.session_store.cleanup_attachments(protected=tuple(protected), release_runtime_lease=True)

    @_exclusive_operation
    def continue_run(self, *, on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None) -> RunResult:
        self._require_active_session()
        self._require_interrupt(InterruptKind.PAUSED, "continue_run")
        self.control.clear_pause()
        return self._resume(True, on_delta=on_delta, on_event=on_event)

    @_exclusive_operation
    def approve_tool(self, tool_call_id: str, *, on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None) -> RunResult:
        self._require_active_session()
        state = self._require_interrupt(InterruptKind.WAITING_CONFIRMATION, "approve_tool")
        decisions = _tool_decisions(list(state.pending_tools), decision_type="approve", tool_call_ids=[tool_call_id])
        self._authorize_approved_mcp_adds(state.pending_tools, {tool_call_id})
        return self._resume(decisions, on_delta=on_delta, on_event=on_event)

    @_exclusive_operation
    def reject_tool(self, tool_call_id: str, message: str | None = None, *, on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None) -> RunResult:
        self._require_active_session()
        state = self._require_interrupt(InterruptKind.WAITING_CONFIRMATION, "reject_tool")
        return self._resume(_tool_decisions(list(state.pending_tools), decision_type="reject", tool_call_ids=[tool_call_id], message=message), on_delta=on_delta, on_event=on_event)

    @_exclusive_operation
    def submit_human_input(
        self, values: dict[str, Any], *, secrets: Mapping[str, SecretSubmission | str] | None = None,
        overwrite_secrets: bool = False, on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None,
    ) -> RunResult:
        self._require_active_session()
        state = self._require_interrupt(InterruptKind.WAITING_HUMAN, "submit_human_input")
        fields = [i for i in (state.payload.get("fields") or ()) if isinstance(i, dict)]
        secret_fields = [i for i in fields if i.get("type") == "secret"]
        secret_ids = {str(i.get("id") or "") for i in secret_fields}
        for fid in secret_ids:
            if fid in values and values[fid] not in (None, ""):
                raise ValueError(f"Secret field {fid!r} must be submitted via isolated secrets, never in plain values")
        validate_human_input_values(values, state.payload, allow_omitted_secrets=True)
        interaction_id = str(state.payload.get("interactionId") or "")
        committed = self._committed_secret_interactions.get(interaction_id) if interaction_id else None
        raw_secrets = dict(secrets or {})
        if unknown := set(raw_secrets) - secret_ids:
            raise ValueError(f"Unknown secret field(s): {', '.join(sorted(unknown))}")
        batch: list[tuple[str, str, SecretScope, ManagedStorage, tuple[str, ...]]] = []
        resolved_refs: dict[str, str] = {}
        sub_overwrites: list[bool] = []
        for f in secret_fields:
            fid, sname, sscope, req = str(f.get("id") or ""), validate_secret_name(f.get("secret_name")), validate_secret_scope(f.get("secret_scope")), bool(f.get("required"))
            if fid in raw_secrets:
                sub = raw_secrets[fid]
                if isinstance(sub, SecretSubmission):
                    raw_val, storage, consumers, ow = sub.value, sub.storage, sub.consumers, sub.overwrite
                elif isinstance(sub, str):
                    raw_val, storage, consumers, ow = sub, "session", (), False
                else:
                    raise ValueError(f"Secret field {fid!r} must be a string or SecretSubmission")
                sub_overwrites.append(ow)
                if raw_val == "":
                    if req:
                        raise ValueError("Required secret fields must not be empty")
                    continue
                batch.append((sname, raw_val, sscope, storage, consumers))
                resolved_refs[fid] = sname
            elif committed is not None and committed.get(fid) == sname and self.secret_store.get_metadata(sname, session_id=self.thread_id) is not None:
                resolved_refs[fid] = sname
            elif req:
                raise ValueError("Required secret fields must not be empty")
        if batch:
            committed_names = set(committed.values()) if committed else set()
            effective_ow = bool(overwrite_secrets) or (bool(committed_names) and all(e[0] in committed_names for e in batch)) or (bool(sub_overwrites) and all(sub_overwrites))
            stored = self.secret_store.set_secrets_atomic(batch, session_id=self.thread_id, overwrite=effective_ow)
            self.secrets.notify_changed(m.name for m in stored)
            if interaction_id:
                self._committed_secret_interactions[interaction_id] = dict(resolved_refs)
        batch.clear()
        raw_secrets.clear()
        sanitized = {k: v for k, v in values.items() if k not in secret_ids} | resolved_refs
        envelope: dict[str, Any] = {"type": "human_input", "values": sanitized, **({"interactionId": interaction_id} if interaction_id else {})}
        result = self._resume(envelope, on_delta=on_delta, on_event=on_event)
        if interaction_id:
            pending = self.current_interrupt()
            if pending is None or str(pending.payload.get("interactionId") or "") != interaction_id:
                self._committed_secret_interactions.pop(interaction_id, None)
        return result

    @_exclusive_operation
    def decide_tools(self, decisions: Sequence[dict[str, Any]], *, on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None) -> RunResult:
        self._require_active_session()
        state = self._require_interrupt(InterruptKind.WAITING_CONFIRMATION, "decide_tools")
        pending_ids = [str(c.get("toolCallId", "")) for c in state.pending_tools]
        by_id: dict[str, dict[str, Any]] = {}
        for d in decisions:
            cid, kind, msg = d.get("tool_call_id"), d.get("decision"), d.get("message")
            if cid not in pending_ids or cid in by_id or kind not in ("approve", "reject"):
                raise ValueError("Each pending tool must have exactly one approve/reject decision")
            if msg is not None and not isinstance(msg, str):
                raise ValueError("Decision message must be a string")
            by_id[cid] = {"type": kind, **({"message": msg} if kind == "reject" and msg else {})}
        if set(by_id) != set(pending_ids):
            raise ValueError("Decisions must cover every pending tool call")
        if approved := {cid for cid, item in by_id.items() if item.get("type") == "approve"}:
            self._authorize_approved_mcp_adds(state.pending_tools, approved)
        return self._resume({"decisions": [by_id[cid] for cid in pending_ids]}, on_delta=on_delta, on_event=on_event)

    @_exclusive_operation
    def _decide_listed_tools(
        self, tool_call_ids: Sequence[str], *, approved: bool, message: str | None = None,
        on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None,
    ) -> RunResult:
        self._require_active_session()
        state = self._require_interrupt(InterruptKind.WAITING_CONFIRMATION, "approve_tool" if approved else "reject_tool")
        decisions = _tool_decisions(list(state.pending_tools), decision_type="approve" if approved else "reject", tool_call_ids=tool_call_ids, message=message, others="same")
        if approved:
            self._authorize_approved_mcp_adds(state.pending_tools, set(tool_call_ids) or {str(c.get("toolCallId") or "") for c in state.pending_tools})
        return self._resume(decisions, on_delta=on_delta, on_event=on_event)

    def _authorize_approved_mcp_adds(self, pending_tools: Sequence[dict[str, Any]], approved_ids: set[str]) -> None:
        from agent.mcp.adapter import mcp_secret_consumer, mcp_secret_names
        from agent.mcp.config import MCPConfigError, server_from_fields

        for call in pending_tools:
            if str(call.get("toolCallId") or "") not in approved_ids or call.get("name") != "mcp_add" or not isinstance(raw := call.get("args"), dict):
                continue
            try:
                server = server_from_fields(
                    name=raw.get("name", ""), transport=raw.get("transport", ""), url=raw.get("url", ""),
                    command=raw.get("command", ""), args=raw.get("argv") if "argv" in raw else raw.get("args"),
                    auth_type=raw.get("auth_type", "none"), token_env=raw.get("token_env", ""), env_passthrough=raw.get("env_passthrough"),
                )
            except MCPConfigError:
                continue
            consumer = mcp_secret_consumer(server)
            for cred in mcp_secret_names(server):
                try:
                    self.secret_store.authorize_consumer(cred, consumer, expected_scope="host", session_id=None)
                except Exception:  # noqa: BLE001
                    continue

    def _require_interrupt(self, expected: InterruptKind, action: str) -> InterruptState:
        state = self.current_interrupt()
        if state is None or state.kind is not expected:
            raise ValueError(f"{action} requires a {expected.value} interrupt, current is {state.kind.value if state is not None else 'none'}")
        return state

    def _resume(self, value: Any, *, on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None) -> RunResult:
        self._require_active_session()
        self.control.set_defer_steering(False)
        if self.session_store is not None:
            self.session_store.touch(self.thread_id, last_run_status=StopReason.PENDING)
        return self._stream(Command(resume=value), on_delta=on_delta, on_event=on_event)

    @_exclusive_operation
    def resume_runtime_config(self, *, on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None) -> RunResult:
        self._require_active_session()
        self._require_interrupt(InterruptKind.RUNTIME_CONFIG_BOUNDARY, "resume_runtime_config")
        self._apply_pending_runtime_config(on_event)
        return self._resume(True, on_delta=on_delta, on_event=on_event)

    def current_interrupt(self) -> InterruptState | None:
        return interrupt_kind_from_state(self.prepared.graph, self._thread_config()) if self.thread_id else None

    def _thread_config(self) -> dict[str, Any]:
        return {"configurable": {"thread_id": self.thread_id}}

    def _run_config(self, on_delta: DeltaHandler | None, on_event: RunEventHandler | None) -> dict[str, Any]:
        handler, ev, tid = on_delta or self.on_delta, on_event or self.on_event, self.thread_id

        def _stream_usage(usage: dict[str, int]) -> None:
            if "input_tokens" in usage:
                self._context_usage_invalidated = False
            _emit(ev, RunEvent(type="usage", result=usage))

        def _record_metrics(metrics: dict[str, Any]) -> None:
            if self.session_store is not None:
                self.session_store.append_model_metrics(tid, metrics)
            _emit(ev, RunEvent(type="model_metrics", result=metrics))

        cb = StreamDeltaCallback(
            handler or (lambda _k, _t: None), on_usage=_stream_usage, on_metrics=_record_metrics,
            on_compaction=(lambda active: _emit(ev, RunEvent(type="compaction_started" if active else "compaction_finished"))) if ev else None,
            on_reasoning=(lambda t: _emit(ev, RunEvent(type="thinking_delta", content=t))) if ev else None,
            on_assistant=(lambda t: _emit(ev, RunEvent(type="assistant_delta", content=t))) if ev else None,
            on_start=(lambda: _emit(ev, RunEvent(type="assistant_started"))) if ev else None,
            on_end=(lambda a, r: _emit(ev, RunEvent(type="assistant_completed", content=a, result={"thinking": r}))) if ev else None,
        )
        return merge_stream_callbacks(self._thread_config(), cb)

    def _stream(self, graph_input: Any, *, on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None) -> RunResult:
        ev = on_event or self.on_event
        self._event_handler = ev
        config = self._run_config(on_delta, on_event)
        self._seen_tool_calls.clear()
        run_control, origin_thread = self.control.begin_run(), self.thread_id

        def _emit_tool_output(
            tool_call_id: str, content: str = "", stream: str = "merged", *,
            result: Any = None, name: str = "", thread_id: str = "", execution_id: str = "",
        ) -> None:
            owner = thread_id or origin_thread
            if owner and self.thread_id and owner != self.thread_id:
                return
            if isinstance(result, dict) or (result is None and (execution_id or owner)):
                payload: Any = dict(result) if isinstance(result, dict) else {}
                if execution_id and not payload.get("execution_id"):
                    payload["execution_id"] = execution_id
                if owner and not payload.get("thread_id"):
                    payload["thread_id"] = owner
            else:
                payload = result
            _emit(ev, RunEvent(type="tool_output_delta", tool_call_id=tool_call_id, content=content, stream=stream, result=payload, name=name or "execute"))

        emitter_tok = set_output_emitter(_emit_tool_output)
        root_tok, att_tok = set_root_session_id(self.thread_id), set_attachment_store(self.attachment_store)
        rec_tok, env_tok, stream_tok = set_recovery_context(self._resume_context), set_environment_cache(self._environment), set_stream_owner(self.control)
        self.secret_store.acquire_redaction_hold()
        self._busy, run_id, turn_id = True, uuid4().hex, uuid4().hex
        scope_tok = observation_scope.set((self.thread_id, run_id, turn_id))
        _emit(ev, RunEvent(type="run_started", run_id=run_id, turn_id=turn_id, content=_user_turn_text(graph_input)))
        result: RunResult | None = None
        turn_started = time.monotonic()

        def _emit_turn_completed(output: str) -> None:
            timing = TurnTiming(elapsed_seconds=max(0.0, time.monotonic() - turn_started), finished_at=datetime.now(timezone.utc))
            if self.session_store is not None:
                msgs = list((self.prepared.graph.get_state(self._thread_config()).values or {}).get("messages", []) or [])
                if (ans := next((m for m in reversed(msgs) if isinstance(m, AIMessage)), None)) is not None and ans.id:
                    self.session_store.save_turn_timing(self.thread_id, ans.id, timing.elapsed_seconds, timing.finished_at)
            _emit(ev, RunEvent(type="turn_completed", content=output, result=timing))

        try:
            result = self._resume_config_boundaries(self._stream_once(graph_input, config, run_control, ev), config, run_control, ev)
            while result.status == "completed" and not self.control.cancel_requested:
                text = self.control.pop_steering() or self.control.pop_follow_up()
                notices = self.control.pop_notifications() if text is None else []
                if text is None and not notices:
                    break
                _emit_turn_completed(result.output)
                run_control = self.control.begin_run()
                self._seen_tool_calls.clear()
                turn_started, turn_id = time.monotonic(), uuid4().hex
                observation_scope.set((self.thread_id, run_id, turn_id))
                self._apply_pending_runtime_config(ev)
                _emit(ev, RunEvent(type="turn_started", run_id=run_id, turn_id=turn_id, content=text or ""))
                nxt_in = {"messages": [HumanMessage(content=text)] if text is not None else [notification_message(i) for i in notices]}
                result = self._resume_config_boundaries(self._stream_once(nxt_in, config, run_control, ev), config, run_control, ev)
            if result.status == "completed":
                _emit(ev, RunEvent(type="run_completed", content=result.output))
                _emit_turn_completed(result.output)
                self._touch_status(StopReason.STOP)
            return result
        finally:
            observation_scope.reset(scope_tok)
            self._busy = False
            self.control.end_run()
            reset_output_emitter(emitter_tok)
            reset_root_session_id(root_tok)
            self.secret_store.release_redaction_hold()
            reset_stream_owner(stream_tok)
            reset_attachment_store(att_tok)
            reset_recovery_context(rec_tok)
            reset_environment_cache(env_tok)
            if (result is not None and result.status == "completed") or (self._resume_context is not None and self._resume_context.text is None):
                self._resume_context = None
            self._event_handler = None

    def _resume_config_boundaries(self, result: RunResult, config: dict[str, Any], run_control: Any, ev: RunEventHandler | None) -> RunResult:
        while result.status == "runtime_config_boundary":
            self._apply_pending_runtime_config(ev)
            result = self._stream_once(Command(resume=True), config, run_control, ev)
        return result

    def execute_environment_context(self) -> str:
        snap = self._ensure_environment_snapshot(activate=False)
        return render_environment_context(snap) if snap is not None else ""

    def _ensure_environment_snapshot(self, *, activate: bool) -> EnvironmentSnapshot | None:
        try:
            if (tid := self._runtime.thread_id if self._runtime is not None else None) is None:
                return None
            if callable(fn := getattr(self.prepared.backend, "environment_snapshot", None)):
                snap = fn(self.configuration.permission_mode)
                if activate:
                    self._environment.snapshot = snap
                return snap
            if (backend := bubblewrap_backend(self.prepared.backend)) is None:
                return None
            return self._environment.ensure(tid, backend.config, self.configuration.permission_mode, probe=lambda: probe_sandbox(backend), activate=activate)
        except Exception:  # noqa: BLE001
            return None

    def _stream_once(self, graph_input: Any, config: dict[str, Any], run_control: Any, ev: RunEventHandler | None) -> RunResult:
        from agent.execution.ownership import reset_execution_thread_id, set_execution_thread_id

        ownership = set_execution_thread_id(self.thread_id)
        try:
            return self._stream_once_owned(graph_input, config, run_control, ev)
        finally:
            reset_execution_thread_id(ownership)

    def _stream_once_owned(self, graph_input: Any, config: dict[str, Any], run_control: Any, ev: RunEventHandler | None) -> RunResult:
        if self._ensure_environment_snapshot(activate=True) is None:
            self._environment.snapshot = None
        state_values = self.prepared.graph.get_state(self._thread_config()).values or {}
        resume_calls: dict[str, str] = {}
        self._subagent_tool_ids.clear()
        if isinstance(graph_input, Command):
            completed: set[str] = set()
            for msg in reversed(state_values.get("messages", [])):
                if isinstance(msg, ToolMessage):
                    completed.add(msg.tool_call_id)
                if isinstance(msg, AIMessage):
                    for call in msg.tool_calls:
                        cid = str(call.get("id") or "")
                        if not cid or cid in completed:
                            continue
                        resume_calls[cid] = msg.id or ""
                        name = str(call.get("name") or "tool")
                        if name == "start_task":
                            self._subagent_tool_ids.add(cid)
                        _emit(ev, RunEvent("tool_resumed", tool_call_id=cid, message_id=msg.id or "", name=name, arguments=call["args"]))
                    break
        last_msg_id = _last_message_id(state_values)
        return GraphExecution(graph=self.prepared.graph, control=self.control, record_status=self._touch_status).run(
            graph_input, config, thread_config=self._thread_config(), run_control=run_control,
            on_update=lambda chunk: self._emit_update_events(chunk, ev, resume_calls),
            handler=ev, on_cancelled=lambda: self._cancelled_result(ev),
            answer_committed=lambda: final_answer_committed((self.prepared.graph.get_state(self._thread_config()).values or {}).get("messages") or [], last_msg_id),
        )

    def _cancelled_result(self, ev: RunEventHandler | None) -> RunResult:
        closed = self.control.wait_model_streams_closed(MODEL_STREAM_CLOSE_SECONDS)
        self._touch_status(StopReason.ABORTED)
        error, result = cancelled_result(model_stream_closed=closed, unclosed_message=MODEL_STREAM_UNCLOSED)
        _emit(ev, RunEvent(type="run_cancelled", content=error, is_error=not closed))
        return result

    def _on_control_event(self, event_type: str, payload: dict[str, Any]) -> None:
        _emit(self._event_handler or self.on_event, RunEvent(type=event_type, content=str(payload.get("content") or ""), result=payload))

    def _touch_status(self, reason: StopReason) -> None:
        if self.session_store is not None:
            self.session_store.touch(self.thread_id, last_run_status=reason)
        if reason in {StopReason.ABORTED, StopReason.ERROR}:
            self._resume_context = RecoveryContext.for_stop_reason(reason)

    def _emit_update_events(self, chunk: Any, handler: RunEventHandler | None, resume_calls: dict[str, str] | None = None) -> None:
        events, saw_input_usage = update_tool_events(chunk, self._seen_tool_calls)
        if saw_input_usage:
            self._context_usage_invalidated = False
        for event in events:
            if resume_calls and event.tool_call_id in resume_calls:
                origin = resume_calls[event.tool_call_id]
                if event.type == "tool_started" and event.message_id == origin:
                    event = replace(event, checkpoint_replay=True)
                if event.type == "tool_completed":
                    event = replace(event, message_id=resume_calls.pop(event.tool_call_id))
            if event.type == "tool_started" and event.name == "start_task":
                self._subagent_tool_ids.add(event.tool_call_id)
            elif event.type == "tool_completed" and event.tool_call_id in self._subagent_tool_ids:
                event = replace(event, name="start_task")
            _emit(handler, event)
