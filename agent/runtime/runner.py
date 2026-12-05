from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import replace
from functools import wraps
from pathlib import Path
import tempfile
import time
from threading import Lock
from typing import Any, Callable, Iterable, Mapping, Sequence
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.types import Command
from deepagents.backends.protocol import BackendProtocol

from agent.sessions.reader import read_snapshot
from agent.sessions.summary import SummaryEligibility, redact_summary_input
from agent.sessions.snapshots import SessionSnapshot, SessionSwitchResult
from agent.runtime.cancellation import set_output_emitter
from agent.sessions.attachments import AttachmentStore
from agent.sessions.images import (
    ATTACHMENT_META_KEY,
    MAX_IMAGES_PER_MESSAGE,
    AttachmentCleanupResult,
    ImageAttachment,
    ImageAttachmentRef,
    refs_to_dicts,
)
from agent.bootstrap.config import Settings
from agent.execution.policy import SandboxConfig, SandboxMode
from agent.redaction import SecretRef, known_secret_refs
from agent.secrets.store import (
    ManagedStorage,
    SecretExistsError,
    SecretMetadata,
    SecretScope,
    SecretStore,
    SecretSubmission,
    validate_secret_name,
    validate_secret_scope,
)
from agent.models.profile import InputKind, ModelProfile
from agent.runtime.control import RunController
from agent.runtime.configuration import RuntimeConfiguration
from agent.runtime.graph_execution import GraphExecution
from agent.execution.environment import (
    EnvironmentCache,
    EnvironmentSnapshot,
    bubblewrap_backend,
    probe_sandbox,
    render_environment_context,
    reset_environment_cache,
    set_environment_cache,
)
from agent.bootstrap.factory import AgentSpec, PreparedAgent, build_agent
from agent.execution.backend import BackendSelection, sandbox_pool_of
from agent.execution.filesystem import WorkspaceCompositeBackend
from agent.execution.ownership import reset_root_session_id, set_root_session_id
from agent.execution.pool import SandboxPool
from agent.execution.types import ExecutionMode
from agent.ssh.backend import SSHExecutionBackend
from agent.ssh.manager import SSHManager
from agent.models.client import build_chat_model
from agent.models.stream_lifecycle import reset_stream_owner, set_stream_owner
from agent.middleware.attachments import reset_attachment_store, set_attachment_store
from agent.middleware.recovery import reset_recovery_context, set_recovery_context
from agent.sessions.recovery import RecoveryContext
from agent.runtime.events import (
    _emit,
    _last_message_id,
    _tool_decisions,
    _usage_from_messages,
    cancelled_result,
    classify_interrupt,
    final_answer_committed,
    update_tool_events,
    interrupt_kind_from_state,
    is_valid_hitl_interrupt as is_valid_hitl_interrupt,
)
from agent.runtime.contracts import (
    observation_scope,
    CompactResult,
    InterruptKind,
    InterruptState,
    RunEvent,
    RunEventHandler,
    RunResult,
    TurnTiming,
)
from agent.runtime.permissions import (
    AUTO_FALLBACK_REASON,
    PermissionMode,
    allow_mode_available,
    allow_mode_unavailable_reason,
    interrupt_on_for_mode,
    parse_permission_mode,
    permission_available,
    permission_mode_from_interrupt_on,
)
from agent.sessions.store import SessionStore, workspace_state_path
from agent.subagents.notifications import NOTIFICATION_KEY, notification_message
from agent.sessions.contracts import SessionInfo, StopReason
from agent.sessions.locks import SessionLockBusyError
from agent.sessions.lifecycle import RestorePlan, SessionLeaseLike, SessionRuntime
from agent.models.messages import DeltaHandler, StreamDeltaCallback, merge_stream_callbacks, message_text
from agent.tools.human_interaction import validate_human_input_values

# Stream the compiled graph and resume with Command.
# Interrupt classification and terminal RunResult / RunEvent construction live in run_events.
# Token-level reasoning/assistant deltas use LangChain callbacks (ChatOpenAI streaming=True).


# Maximum time close() waits for an active operation to drain. Timing out never
# releases the session lease early: close() raises, keeps the lease, and can be
# retried once the run finally drained.
CLOSE_DRAIN_SECONDS = 30.0
# How long a cancelled run waits for its model HTTP request to confirm it has
# closed before reporting the cleanup as unconfirmed.
MODEL_STREAM_CLOSE_SECONDS = 5.0
MODEL_STREAM_UNCLOSED = "Cancelled, but the model request did not confirm it stopped"


def _exclusive_operation(method: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(method)
    def guarded(self: AgentRunner, *args: Any, **kwargs: Any) -> Any:
        if self._closed:
            raise RuntimeError("Runner is closed")
        if not self._operation_lock.acquire(blocking=False):
            raise RuntimeError("Runner already has an active operation")
        # Re-check _closed after acquiring lock to eliminate close() TOCTOU race.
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
    """User text that starts this run. Host notifications are not a query."""
    if not isinstance(graph_input, dict):
        return ""
    texts = []
    for message in graph_input.get("messages") or []:
        if not isinstance(message, HumanMessage):
            continue
        if NOTIFICATION_KEY in (getattr(message, "additional_kwargs", None) or {}):
            continue
        text = message_text(message).strip()
        if text:
            texts.append(text)
    return "\n\n".join(texts)


class AgentRunner:
    def __init__(
        self,
        *,
        prepared: PreparedAgent | None = None,
        model: BaseChatModel | None = None,
        checkpointer: Any | None = None,
        backend: BackendProtocol | None = None,
        sandbox_config: SandboxConfig | None = None,
        thread_id: str | None = None,
        on_delta: DeltaHandler | None = None,
        on_event: RunEventHandler | None = None,
        session_store: SessionStore | None = None,
        enable_sessions: bool = False,
        persist_on_first_message: bool = False,
        workspace: Path | None = None,
        settings: Settings | None = None,
        model_id: str | None = None,
        mcp_manager: Any | None = None,
        secret_store: SecretStore | None = None,
    ) -> None:
        if prepared is not None and (backend is not None or sandbox_config is not None):
            raise ValueError("prepared already defines the backend and sandbox configuration")
        self.control = prepared.run_controller if prepared is not None and prepared.run_controller is not None else RunController()
        self.control.set_event_handler(self._on_control_event)
        self.on_delta = on_delta
        self.on_event = on_event
        self._event_handler: RunEventHandler | None = None
        self._seen_tool_calls: set[str] = set()
        self._subagent_tool_ids: set[str] = set()
        self.settings = settings
        self._summary_eligibility = SummaryEligibility()
        self._sandbox_config = sandbox_config or (settings.sandbox if settings else None)
        self._busy = False
        self._operation_lock = Lock()
        self.configuration = RuntimeConfiguration()
        self.configuration.permission_mode = PermissionMode.ASK
        self.configuration.reasoning_effort = "default"
        self.configuration.pending_reasoning_effort: str | None = None
        self.configuration.pending_model_id: str | None = None
        self.configuration.pending_permission_mode: PermissionMode | None = None
        configured_mode: SandboxMode = (
            self._sandbox_config.mode if self._sandbox_config is not None else "restricted"
        )
        self._configured_sandbox_mode = configured_mode
        self.configuration.sandbox_mode = configured_mode
        self.configuration.pending_sandbox_mode: SandboxMode | None = None
        self._context_usage_invalidated = False
        self._resume_context: RecoveryContext | None = None
        self._environment = EnvironmentCache()
        self.control.environment_cache = self._environment
        self._closed = False
        self._close_completed = False
        self.mcp = mcp_manager
        self._runtime: SessionRuntime | None = None
        secrets_dir = (
            (settings.config_dir if settings is not None and settings.config_dir is not None else None)
            or (
                self._sandbox_config.protected_config_dir
                if self._sandbox_config is not None and self._sandbox_config.protected_config_dir is not None
                else None
            )
            or (
                prepared.spec.settings.config_dir
                if prepared is not None and prepared.spec.settings is not None
                else None
            )
        )
        self.secret_store = secret_store if secret_store is not None else SecretStore(secrets_dir)
        self._committed_secret_interactions: dict[str, dict[str, str]] = {}
        self.control.secret_refs_provider = self.summary_secrets
        if self.mcp is not None:
            bind_mcp_store = getattr(self.mcp, "set_secret_store", None)
            if callable(bind_mcp_store):
                bind_mcp_store(self.secret_store)

        self.session_store = session_store
        if self.session_store is None and enable_sessions:
            root = workspace or (
                self._sandbox_config.workspace if self._sandbox_config else Path.cwd()
            )
            self.session_store = SessionStore.for_workspace(root)

        self._attachment_tempdir: tempfile.TemporaryDirectory[str] | None = None
        if self.session_store is not None:
            self.attachment_store = self.session_store.attachment_store
        else:
            self._attachment_tempdir = tempfile.TemporaryDirectory(prefix="deep-agent-attachments-")
            self.attachment_store = AttachmentStore(Path(self._attachment_tempdir.name))

        saver = checkpointer
        if saver is not None and self.session_store is not None and saver is not self.session_store.checkpointer:
            raise ValueError("checkpointer must be the session store checkpointer")
        if saver is None and self.session_store is not None:
            saver = self.session_store.checkpointer
        if saver is None and prepared is not None:
            saver = prepared.checkpointer

        cfg = settings or Settings()
        profile = cfg.get_profile(model_id) if model_id else cfg.active_profile
        self.configuration.current_model_id = profile.id
        initial_model = model or (prepared.model if prepared is not None else build_chat_model(
            profile, attachment_store=self.attachment_store, trust_env=cfg.trust_env,
            http_proxy_mode=cfg.http_proxy_mode,
            timeout=cfg.request_timeout, session_id=thread_id,
        ))
        object.__setattr__(initial_model, "_deep_agent_model_id", self.configuration.current_model_id)
        self._spec = prepared.spec if prepared is not None else AgentSpec(
            settings=cfg,
            trust_env=cfg.trust_env,
            instructions=cfg.agent_instructions,
            hidden_tools=cfg.hidden_tools,
            backend=backend, sandbox=self._sandbox_config or cfg.sandbox,
            deepseek_api_key=cfg.resolved_deepseek_api_key,
        )
        self._pause_condition = prepared.pause_condition if prepared is not None else (lambda: False)
        self._custom_interrupt_on = None
        if prepared is not None and prepared.interrupt_on and prepared.permission_mode is not PermissionMode.AUTO:
            from agent.mcp.names import is_managed_mcp_name

            native_interrupt = {
                name: rule for name, rule in prepared.interrupt_on.items() if not is_managed_mcp_name(name)
            }
            if native_interrupt and native_interrupt != (interrupt_on_for_mode(PermissionMode.ASK) or {}):
                self._custom_interrupt_on = native_interrupt
        if prepared is not None:
            inferred = prepared.permission_mode or permission_mode_from_interrupt_on(prepared.interrupt_on)
            if inferred is PermissionMode.ALLOW and not allow_mode_available(prepared.execution_mode):
                raise ValueError(allow_mode_unavailable_reason(prepared.execution_mode))
            self.configuration.permission_mode = inferred
        reuse_prepared = (
            prepared is not None
            and saver is prepared.checkpointer
            and initial_model is prepared.model
            and mcp_manager is None
            and (settings is None or prepared.spec.settings == settings)
        )
        override = prepared.interrupt_on if prepared is not None else None
        if mcp_manager is not None:
            override = self._custom_interrupt_on if self.configuration.permission_mode is PermissionMode.ASK else None
        self.prepared = prepared if reuse_prepared else build_agent(
            self._spec, initial_model, self.configuration.permission_mode, saver,
            self.control, self._pause_condition,
            interrupt_on_override=override,
            backend_selection=prepared.backend_selection if prepared is not None else None,
            mcp=mcp_manager, settings=settings,
        )
        self._local_backend_selection = self.prepared.backend_selection
        self._local_spec_backend = self._spec.backend
        local_ws = workspace or (self._sandbox_config.workspace if self._sandbox_config else Path.cwd())
        protected_local: list[Path] = []
        if self._sandbox_config is not None:
            protected_local.extend(self._sandbox_config.protected_files)
            if self._sandbox_config.protected_config_dir is not None:
                protected_local.append(self._sandbox_config.protected_config_dir)
        if secrets_dir is not None:
            protected_local.append(secrets_dir)
        self.ssh = SSHManager(
            config_dir=secrets_dir,
            secret_store=self.secret_store,
            local_workspace=local_ws,
            protected_local_paths=protected_local,
        )
        self._bind_backend_secrets()
        self._checkpointer = self.prepared.checkpointer
        self._chat_model = initial_model

        # Every runner owns exactly one lease for the thread it may write.
        self._runtime = SessionRuntime(
            session_store=self.session_store, checkpointer=self._checkpointer,
            settings=self.settings.model_catalog if self.settings is not None else None,
            persist_on_first_message=persist_on_first_message,
        )
        self._runtime.acquire_initial(
            thread_id, model_id=self.configuration.current_model_id,
            permission_mode=self.configuration.permission_mode.value,
        )
        if self.session_store is not None:
            saved = self.session_store.get(self.thread_id)
            if saved is not None:
                plan = self._runtime.restore_plan(saved, execution_mode=self.prepared.execution_mode, auto_available=self.auto_available())
                try:
                    self._apply_restore_plan(plan)
                except Exception:
                    self._runtime.release()
                    raise
                for notice in plan.notices:
                    _emit(self.on_event, RunEvent(type="runtime_config_failed", content=notice))
                self.configuration.pending_reasoning_effort = saved.pending_reasoning_effort
                self.configuration.pending_model_id = saved.pending_model_id
                self.configuration.pending_permission_mode = parse_permission_mode(saved.pending_permission_mode or "")
        # The initial model may predate the resolved thread (draft or prepared
        # model); bind session headers before the first request, not by mutating
        # an existing client.
        self._ensure_model_session()
        try:
            self._ensure_approval_guard(self.thread_id)
        except Exception:
            self._runtime.release()
            raise
        self.control.set_pending_config_check(self._has_pending_runtime_config)

        self.state_path = (
            self.session_store.path if self.session_store is not None
            else workspace_state_path(workspace or Path.cwd())
        )

    @property
    def thread_id(self) -> str:
        """The thread this runner currently points at (lease may be absent)."""
        assert self._runtime is not None and self._runtime.thread_id is not None
        return self._runtime.thread_id

    def _require_active_session(self) -> None:
        """Invariant guard: writes to a persisted thread need its lease held."""
        assert self._runtime is not None
        if self._runtime.is_blank_draft and self._runtime.pending_switch is None:
            return
        if self._runtime.lease is None:
            raise RuntimeError("This runner owns no session; start or switch to one first")
        if self._runtime.lease.thread_id != self.thread_id:
            raise RuntimeError("The session lease does not cover the active thread")
        if self._runtime.pending_switch is not None:
            raise RuntimeError("A session switch is in progress")

    def list_models(self) -> list[ModelProfile]:
        if self.settings is None:
            return []
        return list(self.settings.list_profiles())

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
        if self._closed:
            raise RuntimeError("Runner is closed")
        self._require_active_session()
        return self.configuration.request_sandbox(mode)

    def active_ssh_backend(self) -> SSHExecutionBackend | None:
        backend = self.prepared.backend
        return backend if isinstance(backend, SSHExecutionBackend) else None

    def is_ssh_active(self) -> bool:
        return self.active_ssh_backend() is not None

    def ssh_status(self) -> dict[str, Any]:
        backend = self.active_ssh_backend()
        if backend is None:
            return {"active": False, "connected": False}
        profile = backend.profile
        return {
            "active": True,
            "connected": not backend.disconnected,
            "alias": profile.alias,
            "target": profile.display_target(),
            "remote_dir": backend.workspace_root,
            "scope": backend.scope,
            "forwards": backend.connection.list_forwards(),
            "disconnect_reason": backend.disconnect_reason,
            "os_name": backend.remote_info.get("os_name", "unknown"),
            "user": backend.remote_info.get("user", profile.user or "unknown"),
        }

    def pending_ssh_action(self) -> tuple[str, Any] | None:
        with self.configuration.lock:
            return self.configuration.pending_ssh_action

    @staticmethod
    def _discard_pending_ssh_action(action: tuple[str, Any] | None, *, keep: SSHExecutionBackend | None = None) -> None:
        if action is not None and action[0] == "activate":
            candidate = action[1]
            if isinstance(candidate, SSHExecutionBackend) and candidate is not keep:
                try:
                    candidate.close(stop_services=False)
                except Exception:  # noqa: BLE001
                    pass

    def request_ssh_activate(self, backend: SSHExecutionBackend) -> None:
        if self._closed:
            backend.close(stop_services=False)
            raise RuntimeError("Runner is closed")
        try:
            self._require_active_session()
        except BaseException:
            backend.close(stop_services=False)
            raise
        superseded = None
        with self.configuration.lock:
            superseded = self.configuration.pending_ssh_action
            self.configuration.pending_ssh_action = ("activate", backend)
        self._discard_pending_ssh_action(superseded, keep=backend)

    def request_ssh_deactivate(self, *, stop_services: bool = False) -> None:
        if self._closed:
            raise RuntimeError("Runner is closed")
        self._require_active_session()
        superseded = None
        with self.configuration.lock:
            superseded = self.configuration.pending_ssh_action
            self.configuration.pending_ssh_action = ("deactivate", bool(stop_services))
        self._discard_pending_ssh_action(superseded)

    def _has_pending_runtime_config(self) -> bool:
        return self.configuration.has_pending() or (self.mcp is not None and self.mcp.toolset_dirty())

    def _save_pending_config(self) -> None:
        if self.session_store is not None:
            self.session_store.set_pending_config(
                self.thread_id, model_id=self.configuration.pending_model_id,
                reasoning_effort=self.configuration.pending_reasoning_effort,
                permission_mode=self.configuration.pending_permission_mode.value if self.configuration.pending_permission_mode else None,
            )

    def reasoning_effort(self) -> str:
        return self.configuration.reasoning_effort

    def pending_reasoning_effort(self) -> str | None:
        with self.configuration.lock:
            return self.configuration.pending_reasoning_effort

    def request_model_change(
        self, id_or_prefix: str, *, reasoning_effort: str | None = None,
    ) -> ModelProfile:
        if self._closed:
            raise RuntimeError("Runner is closed")
        self._require_active_session()
        if self.settings is None:
            raise RuntimeError("Model switching requires Settings with llm.models")
        profile = self.settings.get_profile(id_or_prefix)
        with self.configuration.lock:
            self.configuration.request_model(profile, reasoning_effort)
            self._save_pending_config()
        return profile

    def auto_available(self) -> bool:
        return permission_available(
            PermissionMode.AUTO,
            execution_mode=self.prepared.execution_mode,
            has_deepseek_key=bool(self._spec.deepseek_api_key),
        )

    def request_permission_change(self, mode: PermissionMode | str) -> PermissionMode:
        if self._closed:
            raise RuntimeError("Runner is closed")
        self._require_active_session()
        parsed = parse_permission_mode(mode) if isinstance(mode, str) else mode
        with self.configuration.lock:
            if parsed == PermissionMode.AUTO and not self.auto_available():
                mode = PermissionMode.ASK
            mode = self.configuration.request_permission(mode, self.prepared.execution_mode)
            self._save_pending_config()
        return mode

    def apply_pending_config_if_idle(
        self,
        handler: RunEventHandler | None = None,
        *,
        lock_timeout: float = 0,
    ) -> bool:
        """Apply a queued model, permission, sandbox, or MCP toolset change."""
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
                has_env_switch = (
                    self.configuration.pending_sandbox_mode is not None
                    or self.configuration.pending_ssh_action is not None
                )
            if has_env_switch and self.background_task_count():
                return False
            self._apply_pending_runtime_config(handler)
            return True
        finally:
            self._operation_lock.release()

    def _apply_pending_runtime_config(self, handler: RunEventHandler | None = None) -> None:
        failures: list[str] = []
        ssh_notices: list[str] = []
        ssh_cleanup: dict[str, Any] | None = None
        applied_sandbox = None
        applied_ssh = False
        activated_ssh_backend: SSHExecutionBackend | None = None
        replaced_ssh_backend: SSHExecutionBackend | None = None
        failed_pending_ssh_backend: SSHExecutionBackend | None = None
        with self.configuration.lock:
            model_id = self.configuration.pending_model_id
            mode = self.configuration.pending_permission_mode
            effort = self.configuration.pending_reasoning_effort
            sandbox_mode = self.configuration.pending_sandbox_mode
            ssh_action = self.configuration.pending_ssh_action
            mcp_dirty = self.mcp is not None and self.mcp.toolset_dirty()
            if (
                model_id is None and mode is None and effort is None
                and sandbox_mode is None and ssh_action is None and not mcp_dirty
            ):
                return
            profile = self.current_model()
            if model_id is not None:
                try:
                    if self.settings is None:
                        raise KeyError(model_id)
                    profile = self.settings.get_profile(model_id)
                    # Pending switches saved before effort support use the new model's default.
                    if effort is None:
                        effort = "default"
                except KeyError:
                    failures.append(f"Pending model {model_id} is unavailable")
                    model_id = None
                    effort = None
            if effort is not None and effort != "default" and (
                profile is None or effort not in profile.reasoning_efforts
            ):
                failures.append(f"Pending reasoning effort {effort} is unavailable; using default")
                effort = "default"

            next_execution_mode = self.prepared.execution_mode
            next_backend_selection = self.prepared.backend_selection
            next_spec_backend = self._spec.backend
            if ssh_action is not None:
                action_kind, action_payload = ssh_action
                if action_kind == "activate":
                    ssh_backend = action_payload
                    next_execution_mode = ExecutionMode.REMOTE_SSH
                    next_backend_selection = BackendSelection(
                        ssh_backend,
                        ExecutionMode.REMOTE_SSH,
                        warning=(
                            f"Remote SSH ({ssh_backend.profile.alias}): "
                            "no local Bubblewrap sandbox isolation; commands run with remote SSH user permissions."
                        ),
                    )
                    next_spec_backend = ssh_backend
                    effective_mode = mode or self.configuration.permission_mode
                    if effective_mode is PermissionMode.ALLOW:
                        mode = PermissionMode.ASK
                        ssh_notices.append(
                            f"Permission downgraded from allow to ask on SSH connect ({ssh_backend.profile.alias}); "
                            "remote SSH has no local bwrap sandbox."
                        )
                elif action_kind == "deactivate":
                    next_backend_selection = self._local_backend_selection
                    next_execution_mode = (
                        self._local_backend_selection.mode
                        if self._local_backend_selection is not None else ExecutionMode.CUSTOM
                    )
                    next_spec_backend = self._local_spec_backend

            if mode is PermissionMode.ALLOW and not allow_mode_available(next_execution_mode):
                failures.append(allow_mode_unavailable_reason(next_execution_mode))
                mode = None
            if mode is PermissionMode.AUTO and not permission_available(
                PermissionMode.AUTO,
                execution_mode=next_execution_mode,
                has_deepseek_key=bool(self._spec.deepseek_api_key),
            ):
                failures.append(AUTO_FALLBACK_REASON)
                mode = PermissionMode.ASK

            previous = self.prepared, self._chat_model, self._spec
            applied_mcp = False
            rebuild_needed = (
                model_id is not None or mode is not None or effort is not None
                or mcp_dirty or ssh_action is not None
            )
            rebuild_succeeded = False
            target_mode = mode or self.configuration.permission_mode
            target_effort = effort if effort is not None else self.configuration.reasoning_effort
            if rebuild_needed:
                # Phase 1: Fallible preparation & graph rebuild (fully rollback-safe).
                try:
                    chat = self._chat_model
                    if profile is not None and (model_id is not None or effort is not None):
                        chat = build_chat_model(
                            profile, attachment_store=self.attachment_store,
                            trust_env=self._spec.trust_env,
                            http_proxy_mode=self.settings.http_proxy_mode,
                            reasoning_effort=None if target_effort == "default" else target_effort,
                            timeout=self.settings.request_timeout,
                            session_id=self.thread_id,
                        )
                    if ssh_action is not None:
                        self._spec = replace(self._spec, backend=next_spec_backend)
                    self._rebuild_prepared(
                        model=chat,
                        permission_mode=target_mode,
                        backend_selection=next_backend_selection,
                    )
                    rebuild_succeeded = True
                except Exception as exc:  # noqa: BLE001
                    self.prepared, self._chat_model, self._spec = previous
                    if ssh_action is not None and ssh_action[0] == "activate":
                        failed_pending_ssh_backend = ssh_action[1]
                    failures.append(str(exc))
                    model_id = None
                    mode = None
                    effort = None
                    applied_mcp = False
                    applied_ssh = False

            # Phase 2: Irreversible commit point. Once committed, auxiliary metadata/cache
            # failures are reported without rolling back the active runtime or closing it.
            if rebuild_succeeded:
                applied_mcp = mcp_dirty
                if ssh_action is not None:
                    applied_ssh = True
                    if ssh_action[0] == "activate":
                        activated_ssh_backend = ssh_action[1]
                        replaced_ssh_backend = self.ssh.commit_active_backend(
                            activated_ssh_backend,
                            session_id=self.thread_id,
                        )
                        self.configuration.sandbox_mode = activated_ssh_backend.scope
                    elif ssh_action[0] == "deactivate":
                        try:
                            ssh_cleanup = self.ssh.disconnect(stop_services=bool(ssh_action[1]))
                        except Exception as exc:  # noqa: BLE001
                            failures.append(f"SSH disconnect cleanup error: {exc}")
                        self.configuration.sandbox_mode = (
                            self._sandbox_config.mode
                            if self._sandbox_config is not None else self._configured_sandbox_mode
                        )
                    try:
                        self._environment.invalidate(self.thread_id)
                    except Exception as exc:  # noqa: BLE001
                        failures.append(f"Environment cache invalidation failed: {exc}")
                if model_id is not None:
                    self._context_usage_invalidated = True
                    self.configuration.current_model_id = profile.id
                if mode is not None:
                    self.configuration.permission_mode = mode
                if effort is not None:
                    self.configuration.reasoning_effort = effort
                if self.session_store is not None:
                    try:
                        self.session_store.touch(
                            self.thread_id,
                            model_id=self.configuration.current_model_id,
                            permission_mode=target_mode.value,
                            reasoning_effort=target_effort,
                        )
                    except Exception as exc:  # noqa: BLE001
                        failures.append(f"Session metadata update failed: {exc}")
            applied_sandbox = None
            if sandbox_mode is not None:
                try:
                    self._apply_sandbox_mode(sandbox_mode)
                    applied_sandbox = sandbox_mode
                except Exception as exc:  # noqa: BLE001
                    failures.append(str(exc))
            self.configuration.pending_model_id = None
            self.configuration.pending_permission_mode = None
            self.configuration.pending_reasoning_effort = None
            self.configuration.pending_sandbox_mode = None
            self.configuration.pending_ssh_action = None
            if applied_sandbox is not None:
                self.configuration.sandbox_mode = applied_sandbox
            try:
                self._save_pending_config()
            except Exception as exc:  # noqa: BLE001
                failures.append(f"Failed to clear pending session config: {exc}")

        # Phase 3: Post-commit teardown and reconnect port-forward restoration (outside config lock).
        forwards_to_restore: dict[int, int] = {}
        if activated_ssh_backend is not None and activated_ssh_backend._restore_forwards_on_activate:
            if (
                replaced_ssh_backend is not None
                and replaced_ssh_backend.profile.alias == activated_ssh_backend.profile.alias
                and replaced_ssh_backend.connection.closed is not True
            ):
                forwards_to_restore = replaced_ssh_backend.connection.list_forwards()
            else:
                forwards_to_restore = dict(activated_ssh_backend._saved_forwards_for_restore)
            activated_ssh_backend._restore_forwards_on_activate = False
            activated_ssh_backend._saved_forwards_for_restore = {}
        if replaced_ssh_backend is not None:
            try:
                replaced_ssh_backend.close(stop_services=False)
            except Exception:  # noqa: BLE001
                pass
        if activated_ssh_backend is not None and forwards_to_restore:
            restored_labels: list[str] = []
            for local_port, remote_port in forwards_to_restore.items():
                try:
                    activated_ssh_backend.connection.forward_port(local_port, remote_port)
                    restored_labels.append(f"127.0.0.1:{local_port}→:{remote_port}")
                except Exception as exc:  # noqa: BLE001
                    failures.append(
                        f"Failed to restore SSH port forward 127.0.0.1:{local_port}→:{remote_port}: {exc}"
                    )
            if restored_labels:
                ssh_notices.append(f"Restored SSH port forward(s): {', '.join(restored_labels)}")
        if failed_pending_ssh_backend is not None:
            try:
                failed_pending_ssh_backend.close(stop_services=False)
            except Exception:  # noqa: BLE001
                pass
        for failure in failures:
            _emit(handler or self.on_event, RunEvent(type="runtime_config_failed", content=failure, is_error=True))
        if (
            model_id is not None or mode is not None or effort is not None
            or applied_sandbox is not None or applied_mcp or applied_ssh
        ):
            _emit(handler or self.on_event, RunEvent(
                type="runtime_config_applied",
                result={"model_id": self.configuration.current_model_id, "permission_mode": self.configuration.permission_mode.value,
                        "reasoning_effort": self.configuration.reasoning_effort, "reasoning_changed": effort is not None,
                        "model_changed": model_id is not None, "permission_changed": mode is not None,
                        "sandbox_mode": self.configuration.sandbox_mode, "sandbox_changed": applied_sandbox is not None,
                        "mcp_changed": applied_mcp,
                        "ssh_changed": applied_ssh,
                        "ssh_active": self.is_ssh_active(),
                        "ssh_status": self.ssh_status(),
                        "ssh_notices": ssh_notices,
                        "ssh_cleanup": ssh_cleanup},
            ))

    def _apply_sandbox_mode(self, mode: SandboxMode) -> None:
        backend = self.prepared.backend
        if isinstance(backend, SSHExecutionBackend):
            self.ssh.set_scope(mode)
            self._environment.invalidate(self.thread_id)
            return
        if not isinstance(backend, WorkspaceCompositeBackend):
            raise ValueError("Sandbox mode can only be changed for a Bubblewrap or SSH backend")
        backend.apply_sandbox_mode(mode)
        if self._sandbox_config is not None:
            self._sandbox_config = replace(self._sandbox_config, mode=mode)
        if self._spec.sandbox is not None:
            self._spec = replace(self._spec, sandbox=replace(self._spec.sandbox, mode=mode))

    def supports_input(self, kind: InputKind) -> bool:
        profile = self.current_model()
        return kind == "text" if profile is None else profile.supports_input(kind)

    def supports_next_input(self, kind: InputKind) -> bool:
        """Capability of the model the next inference will use, pending switch included."""
        profile = self.pending_model() or self.current_model()
        return kind == "text" if profile is None else profile.supports_input(kind)

    def context_window(self) -> int:
        """Configured context window in tokens; 0 when the profile does not declare one."""
        profile = self.current_model()
        return 0 if profile is None else profile.context_window

    def model_metrics_history(self) -> list[dict[str, Any]]:
        return self.session_store.model_metrics_history(self.thread_id) if self.session_store is not None else []

    def latest_usage(self) -> dict[str, int]:
        """Latest valid input usage from the current model in the effective checkpoint."""
        try:
            state = self.prepared.graph.get_state(self._thread_config())
            if self._context_usage_invalidated:
                return {}
            values = state.values or {}
            messages = list(values.get("messages", []) or [])
            middleware = self.prepared.compact_middleware
            if middleware is not None:
                messages = middleware._summarization._apply_event_to_messages(
                    messages, values.get("_summarization_event"),
                )
            return _usage_from_messages(messages, model_id=self.configuration.current_model_id)
        except Exception:  # noqa: BLE001
            # 恢复时压缩中间件私有接口或存储读取失败，保守返回 Unknown。
            return {}

    @_exclusive_operation
    def compact_context(self) -> CompactResult:
        """Run Deep Agents' compact tool in the graph, then close its tool turn."""
        self._require_active_session()
        self._require_empty_input_queue()
        middleware = self.prepared.compact_middleware
        if middleware is None:
            raise RuntimeError("Manual compaction middleware is unavailable")
        config = self._thread_config()
        state = self.prepared.graph.get_state(config)
        if getattr(state, "next", ()) or self.current_interrupt() is not None:
            raise RuntimeError("Finish the pending interaction before compacting")
        values = state.values or {}
        messages = list(values.get("messages", []) or [])
        effective = middleware._summarization._apply_event_to_messages(
            messages, values.get("_summarization_event"),
        )
        usage = _usage_from_messages(effective)
        used = usage.get("input_tokens")
        window = self.context_window()
        if not window and self.prepared.model is not None:
            profile = self.prepared.model.profile
            if isinstance(profile, dict) and isinstance(profile.get("max_input_tokens"), int):
                window = profile["max_input_tokens"]
        if not middleware._is_eligible_for_compaction(effective):
            return CompactResult("ineligible", used, window)
        if not middleware._summarization._determine_cutoff_index(effective):
            return CompactResult("nothing_to_compact", used, window)

        self._busy = True
        self.control.begin_run()
        try:
            call_id = f"manual-compact-{uuid4()}"
            last_ai = next((item for item in reversed(effective) if isinstance(item, AIMessage)), None)
            metadata = dict(last_ai.response_metadata) if last_ai is not None else {}
            self.prepared.graph.update_state(config, {"messages": [AIMessage(
                content="",
                tool_calls=[{"name": "compact_conversation", "args": {}, "id": call_id}],
                usage_metadata=usage or None,
                response_metadata=metadata,
            )]}, as_node="model")
            self.prepared.graph.invoke(None, config, interrupt_after=["tools"])
            after = self.prepared.graph.get_state(config)
            tool_result = next((
                item for item in reversed((after.values or {}).get("messages", []) or [])
                if isinstance(item, ToolMessage) and item.tool_call_id == call_id
            ), None)
            message = str(tool_result.content) if tool_result is not None else ""
            status = "compacted" if message.startswith("Conversation compacted.") else "failed"
            self.prepared.graph.update_state(
                config, {"messages": [AIMessage(
                    content="", additional_kwargs={"manual_compact_completed": True} if status == "compacted" else {},
                )]}, as_node="model",
            )
            self.prepared.graph.invoke(None, config, interrupt_before=["model"])
            if self.prepared.graph.get_state(config).next:
                raise RuntimeError("Compaction left the agent with a pending graph step")
            if tool_result is None:
                raise RuntimeError("Compaction tool did not return a result")
            if status == "compacted":
                self._context_usage_invalidated = True
            if status == "compacted" and self.session_store is not None:
                self.session_store.touch(self.thread_id, last_run_status=StopReason.STOP)
            return CompactResult(status, used, window, message)
        finally:
            self._busy = False
            self.control.end_run()

    def switch_model(self, id_or_prefix: str) -> ModelProfile:
        """Deferred model switch, applied at the next safe boundary."""
        return self.request_model_change(id_or_prefix)

    def permission_mode(self) -> PermissionMode:
        return self.configuration.permission_mode

    def set_permission_mode(self, mode: PermissionMode | str) -> PermissionMode:
        """Deferred permission switch, applied at the next safe boundary."""
        return self.request_permission_change(mode)

    def _rebuild_prepared(
        self,
        *,
        model: BaseChatModel | None = None,
        permission_mode: PermissionMode | None = None,
        thread_id: str | None = ...,
        backend_selection: BackendSelection | None = ...,
    ) -> None:
        mode = permission_mode or self.configuration.permission_mode
        chat = model if model is not None else self._chat_model
        if chat is None and self.settings is not None:
            chat = build_chat_model(
                self.settings.get_profile(self.configuration.current_model_id),
                trust_env=self._spec.trust_env,
                http_proxy_mode=self.settings.http_proxy_mode,
                reasoning_effort=None if self.configuration.reasoning_effort == "default" else self.configuration.reasoning_effort,
                attachment_store=self.attachment_store,
                timeout=self.settings.request_timeout,
                session_id=self._runtime.thread_id if self._runtime is not None else None,
            )
        if thread_id is ...:
            thread_id = self._runtime.thread_id if self._runtime is not None else None
        effective_selection = self.prepared.backend_selection if backend_selection is ... else backend_selection
        self.prepared = build_agent(
            self._spec, chat, mode, self._checkpointer,
            self.control, self._pause_condition,
            interrupt_on_override=self._custom_interrupt_on if mode is PermissionMode.ASK else None,
            backend_selection=effective_selection,
            mcp=self.mcp, settings=self.settings,
            thread_id=thread_id,
        )
        self._bind_backend_secrets()
        self._chat_model = chat

    def _bind_backend_secrets(self) -> None:
        """Bind store-level sandbox credential & redaction providers onto the active backend."""
        bind = getattr(self.prepared.backend, "set_secret_provider", None)
        if callable(bind):
            bind(
                self.secret_store.sandbox_env_for_session,
                self.summary_secrets,
                (
                    self.secret_store.acquire_redaction_hold,
                    self.secret_store.release_redaction_hold,
                ),
            )

    def _session_model(self, thread_id: str | None) -> BaseChatModel | None:
        """A new client for ``thread_id`` when the current profile needs rebinding.

        Returning a fresh model — never mutating ``default_headers`` on the live
        client — keeps concurrent SubAgents on their own session identities.
        """
        if self.settings is None:
            return None
        # Only models built from a profile can be rebuilt from it; an injected
        # custom BaseChatModel has no session binding and must be preserved.
        if not hasattr(self._chat_model, "_deep_agent_session_id"):
            return None
        model_id = getattr(self._chat_model, "_deep_agent_model_id", None)
        if not isinstance(model_id, str) or not model_id:
            return None
        try:
            profile = self.settings.get_profile(model_id)
        except KeyError:
            return None
        if not profile.has_session_headers:
            return None
        expected = profile.resolved_headers(thread_id)
        if dict(getattr(self._chat_model, "default_headers", None) or {}) == expected:
            return None
        effort = self.configuration.reasoning_effort
        return build_chat_model(
            profile, attachment_store=self.attachment_store,
            trust_env=self._spec.trust_env,
            http_proxy_mode=self.settings.http_proxy_mode,
            reasoning_effort=None if effort == "default" else effort,
            timeout=self.settings.request_timeout, session_id=thread_id,
        )

    def _ensure_model_session(self, thread_id: str | None = ...) -> None:
        """Rebuild the active model when its session headers no longer match."""
        if self._runtime is None:
            return
        if thread_id is ...:
            thread_id = self._runtime.thread_id
        model = self._session_model(thread_id)
        if model is not None:
            self._rebuild_prepared(model=model, thread_id=thread_id)

    def _ensure_approval_guard(self, thread_id: str | None) -> None:
        """Rebuild when Ask needs a different Auto replay guard for ``thread_id`` than the current graph has."""
        from agent.runtime.auto_approval import ApprovalJournal

        if self.prepared.permission_mode is not PermissionMode.ASK:
            return
        needed = bool(thread_id) and ApprovalJournal.has_thread(self._checkpointer, thread_id)
        if needed != self.prepared.approval_guard:
            self._rebuild_prepared(thread_id=thread_id)

    @property
    def sandbox_pool(self) -> SandboxPool | None:
        """本 Runner 跨会话复用的持久沙箱。"""
        return self.prepared.sandbox_pool

    def execution_snapshots(self, thread_id: str | None = None) -> dict[str, dict[str, Any]]:
        """Read-only snapshots of active or unconsumed executions owned by ``thread_id``."""
        from agent.execution.ports import interactive_backend

        owner = self.thread_id if thread_id is None else thread_id
        backend = interactive_backend(self.prepared.backend)
        return backend.execution_snapshots(owner) if backend is not None and owner else {}

    def list_active_executions(self, thread_id: str | None = None) -> list[dict[str, Any]]:
        """List active interactive (pipe/pty) processes owned by the active session."""
        from agent.execution.ports import interactive_backend

        owner = self.thread_id if thread_id is None else thread_id
        backend = interactive_backend(self.prepared.backend)
        return list(backend.list_active_executions(owner)) if backend is not None and owner else []

    def send_execution_input(
        self,
        execution_id: str,
        *,
        chars: str = "",
        action: str = "write",
        write_timeout: float = 15.0,
    ) -> None:
        """Send direct user input to an owned running process without fabricating tool calls."""
        from agent.execution.ports import interactive_backend

        backend = interactive_backend(self.prepared.backend)
        if backend is None:
            raise NotImplementedError("Active backend does not support direct process input")
        backend.send_execution_input(
            execution_id,
            chars=chars,
            action=action,
            write_timeout=write_timeout,
            thread_id=self.thread_id,
        )

    def resize_execution(self, execution_id: str, rows: int, cols: int) -> None:
        """Forward terminal dimensions to an owned running PTY process."""
        from agent.execution.ports import interactive_backend

        backend = interactive_backend(self.prepared.backend)
        if backend is not None and self.thread_id:
            backend.resize_execution(execution_id, rows, cols, thread_id=self.thread_id)

    def _end_sandbox_session(self, reason: str) -> None:
        pool = self.sandbox_pool
        if pool is not None:
            pool.shutdown(reason)
        if self._local_backend_selection is not None:
            local_pool = sandbox_pool_of(self._local_backend_selection.backend)
            if local_pool is not None and local_pool is not pool:
                local_pool.shutdown(reason)

    def _close_mcp(self) -> None:
        manager = getattr(self, "mcp", None)
        if manager is not None:
            manager.close()

    def request_pause(self) -> None:
        self.control.request_pause()

    def request_cancel(self) -> None:
        """Request hard cancel of the model stream, cancellable tools, and the graph.

        Returns without waiting; the operation in progress reports the outcome.
        Also cancels a run reserved with ``reserve_run`` that has not started.
        Only the run's own exit path records its stop reason: the cancel may
        arrive after the run already finished, and a run that never reaches
        that path stays PENDING, which recovery already handles.
        """
        self.control.cancel()
        # An idle parent has no run to cancel, but its background subagents
        # are still the user's work in progress.
        manager = self._subagent_manager()
        if manager is not None:
            manager.cancel_all()

    def _subagent_manager(self) -> Any:
        return getattr(self.control, "subagent_manager", None)

    def background_task_count(self) -> int:
        """Background subagents of this runner that are still running."""
        manager = self._subagent_manager()
        return manager.background_count if manager is not None else 0

    def task_log_store(self) -> Any:
        """The tree's task log, or None when this runner has no subagent manager."""
        manager = self._subagent_manager()
        return getattr(manager, "log_store", None) if manager is not None else None

    def cancel_background_tasks(self) -> None:
        """Stop background subagents without cancelling the parent run."""
        manager = self._subagent_manager()
        if manager is not None:
            manager.cancel_all()

    def _drop_background_tasks(self, *, wait: float | None = None) -> bool:
        """Leave the conversation: stop its background tasks and forget their results."""
        manager = self._subagent_manager()
        stopped = manager.cancel_all(wait=wait, discard=True) if manager is not None else True
        self.control.clear_notifications()
        return stopped

    def reserve_run(self) -> int:
        """Mark that the caller is dispatching a run so an early cancel is not lost."""
        return self.control.reserve_run()

    def release_run_reservation(self, reservation: int) -> None:
        self.control.release_reservation(reservation)

    def steer(self, text: str) -> None:
        # No _exclusive_operation: steering must enter while a run holds the
        # operation lock, but never while the runner is detached or closed.
        if self._closed:
            raise RuntimeError("Runner is closed")
        self._require_active_session()
        self.control.steer(text)

    def follow_up(self, text: str) -> None:
        if self._closed:
            raise RuntimeError("Runner is closed")
        self._require_active_session()
        self.control.follow_up(text)

    def take_unapplied_messages(self) -> list[str]:
        return [item.text for item in self.control.take_unapplied()]

    def summary_secrets(self) -> tuple[SecretRef, ...]:
        base = known_secret_refs(self.settings or self._spec.settings, self._spec.deepseek_api_key)
        managed = self.secret_store.redaction_refs(session_id=self.thread_id)
        return (*base, *managed)

    def list_secrets(self) -> list[SecretMetadata]:
        return self.secret_store.list_secrets(session_id=self.thread_id)

    def check_secret_overwrites(
        self,
        items: Sequence[tuple[str, ManagedStorage]],
    ) -> list[SecretMetadata]:
        return self.secret_store.find_conflicts(items, session_id=self.thread_id)

    def _notify_secrets_changed(self, names: Iterable[str]) -> None:
        """Single secret-mutation notification hook for host consumers such as MCPManager."""
        invalidate_mcp = getattr(self.mcp, "invalidate_credential", None)
        if not callable(invalidate_mcp):
            return
        for name in dict.fromkeys(names):
            if name:
                invalidate_mcp(name)

    def set_secret(
        self,
        name: str,
        value: str,
        *,
        scope: SecretScope,
        storage: ManagedStorage = "session",
        consumers: Sequence[str] = (),
        overwrite: bool = False,
    ) -> SecretMetadata:
        meta = self.secret_store.set_secret(
            name,
            value,
            scope=scope,
            storage=storage,
            session_id=self.thread_id,
            consumers=consumers,
            overwrite=overwrite,
        )
        self._notify_secrets_changed((meta.name,))
        return meta

    def delete_secret(
        self,
        name: str,
        *,
        storage: ManagedStorage | None = None,
    ) -> bool:
        removed = self.secret_store.delete_secret(
            name, storage=storage, session_id=self.thread_id,
        )
        if removed:
            self._notify_secrets_changed((name,))
        return removed

    def authorize_secret_consumer(
        self,
        name: str,
        consumer: str,
        *,
        expected_scope: SecretScope = "host",
    ) -> bool:
        return self.secret_store.authorize_consumer(
            name,
            consumer,
            expected_scope=expected_scope,
            session_id=self.thread_id,
        )

    def list_sessions(self, *, limit: int = 50) -> list[SessionInfo]:
        assert self._runtime is not None
        return self._runtime.list_sessions(limit=limit)

    def thread_has_content(self, thread_id: str | None = None) -> bool:
        tid = thread_id or self.thread_id
        if not tid:
            return False
        if self.session_store is not None:
            assert self._runtime is not None
            return self._runtime.thread_has_checkpoint(tid)
        try:
            state = self.prepared.graph.get_state({"configurable": {"thread_id": tid}})
        except Exception:  # noqa: BLE001
            return False
        messages = list((state.values or {}).get("messages", []) or [])
        return any(bool(getattr(message, "content", None) or getattr(message, "tool_calls", None)) for message in messages)

    def load_session(self, session_id: str) -> SessionSnapshot | None:
        assert self._runtime is not None
        info = self._runtime.resolve(session_id)
        if info is None:
            return None
        return read_snapshot(self.prepared.graph, info, self.session_store)

    @_exclusive_operation
    def switch_session(self, session_id: str) -> SessionSnapshot:
        """Switch synchronously; a busy target raises instead of detaching."""
        result = self._begin_session_switch(session_id, detach_on_busy=False)
        if result.status == "busy":
            raise SessionLockBusyError(
                f"Session {result.target_id} is already open in another window"
            )
        assert result.snapshot is not None
        return result.snapshot

    @_exclusive_operation
    def begin_session_switch(self, session_id: str) -> SessionSwitchResult:
        """Phase one of a switch: either finish immediately or detach to wait."""
        return self._begin_session_switch(session_id, detach_on_busy=True)

    @_exclusive_operation
    def complete_session_switch(
        self,
        session_id: str,
        *,
        cancelled: Callable[[], bool] | None = None,
    ) -> SessionSnapshot | None:
        """Phase two: wait for a busy target, then load it and take ownership.

        Returns None when the wait was cancelled or superseded; the runner stays
        detached (no lease) in that case.
        """
        assert self._runtime is not None
        if self._runtime.pending_switch != session_id or self._runtime.lease is not None:
            return None
        lease = self._runtime.wait_acquire(session_id, cancelled=cancelled)
        if lease is None:
            return None
        if (
            self._closed
            or self._runtime.pending_switch != session_id
            or self._runtime.lease is not None
            or (cancelled is not None and cancelled())
        ):
            lease.release()
            return None
        info = self._runtime.get(session_id)
        if info is None:
            self._runtime.clear_pending()
            lease.release()
            raise KeyError(f"Unknown session: {session_id}")
        return self._load_and_commit_switch(info, lease)

    def _begin_session_switch(self, session_id: str, *, detach_on_busy: bool) -> SessionSwitchResult:
        assert self._runtime is not None
        info = self._runtime.resolve(session_id)
        if info is None:
            raise KeyError(f"Unknown session: {session_id}")
        if info.id != self.thread_id:
            self._require_empty_input_queue()
            self._drop_background_tasks()
        self._runtime.clear_pending()
        # A→A with the lease still held only reloads the snapshot; every other
        # target is acquired first so the old thread never sees a lock gap.
        already_owned = self._runtime.owns(info.id)
        lease = None if already_owned else self._runtime.try_acquire(info.id)
        if lease is None and not already_owned:
            if not detach_on_busy:
                return SessionSwitchResult(status="busy", target_id=info.id)
            # The old thread must accept no further operations while waiting.
            self._runtime.detach_for_wait(info.id)
            return SessionSwitchResult(status="busy", target_id=info.id)
        snapshot = self._load_and_commit_switch(info, lease)
        return SessionSwitchResult(status="switched", target_id=info.id, snapshot=snapshot)

    def _load_and_commit_switch(
        self, info: SessionInfo, lease: SessionLeaseLike | None,
    ) -> SessionSnapshot:
        """Prepare everything, then commit the switch as the final step.

        All fallible graph / catalog / checkpointer reads happen while the old
        session is still held and before the target row is written, so a
        failure rolls back cleanly and never dirties the target's catalog row.
        ``touch`` is the only fallible operation left, and ``adopt`` — followed
        by in-memory updates only — is the commit point.
        """
        assert self._runtime is not None
        previous = (self._chat_model, self.configuration.current_model_id, self.configuration.permission_mode,
                    self.configuration.pending_model_id, self.configuration.pending_permission_mode,
                    self.configuration.reasoning_effort, self.configuration.pending_reasoning_effort)
        plan = self._runtime.restore_plan(info, execution_mode=self.prepared.execution_mode, auto_available=self.auto_available())
        try:
            snapshot = self.load_session(info.id)
            if snapshot is None:
                raise KeyError(f"Unknown session: {info.id}")
            self._apply_restore_plan(plan, thread_id=info.id)
            has_checkpoint = self._runtime.thread_has_checkpoint(info.id)
            recovery = self._runtime.recovery_context(
                info,
                has_checkpoint=has_checkpoint,
                interrupt_active=snapshot.interrupt_kind is not None,
            )
            # Guard rebuild is fallible; keep it BEFORE touching SQLite or adopting lease.
            self._ensure_approval_guard(info.id)
            self.session_store.touch(
                info.id, model_id=self.configuration.current_model_id,
                permission_mode=self.configuration.permission_mode.value, reasoning_effort=self.configuration.reasoning_effort,
            )
            refreshed = self._runtime.get(info.id)
        except Exception:
            try:
                old_model, old_id, old_mode, old_pending_model, old_pending_mode, old_effort, old_pending_effort = previous
                self._rebuild_prepared(model=old_model, permission_mode=old_mode)
                with self.configuration.lock:
                    self.configuration.current_model_id = old_id
                    self.configuration.permission_mode = old_mode
                    self.configuration.pending_model_id = old_pending_model
                    self.configuration.pending_permission_mode = old_pending_mode
                    self.configuration.reasoning_effort = old_effort
                    self.configuration.pending_reasoning_effort = old_pending_effort
            finally:
                if lease is not None:
                    lease.release()
            raise
        if refreshed is not None:
            snapshot.info = refreshed
        if lease is not None:
            self._runtime.adopt(snapshot.info.id, lease)
        else:
            self._runtime.bind(snapshot.info.id)
        self.secret_store.prune_retired()
        self.configuration.pending_reasoning_effort = info.pending_reasoning_effort
        self._context_usage_invalidated = False
        self.configuration.pending_model_id = info.pending_model_id
        self.configuration.pending_permission_mode = parse_permission_mode(info.pending_permission_mode or "")
        if self.configuration.pending_model_id and self.settings is not None:
            try:
                self.settings.get_profile(self.configuration.pending_model_id)
            except KeyError:
                snapshot.notices.append(f"Pending model {self.configuration.pending_model_id} is unavailable; switch cancelled.")
                self.configuration.pending_model_id = None
                self.configuration.pending_reasoning_effort = None
        if self.configuration.pending_permission_mode is PermissionMode.ALLOW and not allow_mode_available(self.prepared.execution_mode):
            snapshot.notices.append("Pending allow permission is unavailable here; switch cancelled.")
            self.configuration.pending_permission_mode = None
        self._save_pending_config()
        self.control.clear_pause()
        self.control.set_defer_steering(bool(snapshot.interrupt_kind))
        snapshot.notices.extend(plan.notices)
        self._resume_context = recovery
        self._environment.invalidate(snapshot.info.id)
        if self.is_ssh_active():
            self.request_ssh_deactivate(stop_services=False)
            self._apply_pending_runtime_config()
            snapshot.notices.append("Resumed session in local mode (disconnected previous SSH target).")
        self._restore_configured_sandbox_mode()
        return snapshot

    def _restore_configured_sandbox_mode(self) -> None:
        """Resumed sessions use the configured filesystem mode, not a prior /sandbox choice."""
        self.configuration.pending_sandbox_mode = None
        if self.configuration.sandbox_mode == self._configured_sandbox_mode:
            return
        backend = self.prepared.backend
        if isinstance(backend, WorkspaceCompositeBackend):
            backend.apply_sandbox_mode(self._configured_sandbox_mode)
        self.configuration.sandbox_mode = self._configured_sandbox_mode

    def _apply_restore_plan(self, plan: RestorePlan, *, thread_id: str | None = ...) -> None:
        if thread_id is ...:
            thread_id = self._runtime.thread_id if self._runtime is not None else None
        profile: ModelProfile | None = None
        model: BaseChatModel | None = None
        if self.settings is not None and plan.model_id and (
            plan.model_id != self.configuration.current_model_id or plan.reasoning_effort != self.configuration.reasoning_effort
        ):
            profile = self.settings.get_profile(plan.model_id)
            model = build_chat_model(
                profile, attachment_store=self.attachment_store,
                trust_env=self._spec.trust_env,
                http_proxy_mode=self.settings.http_proxy_mode,
                reasoning_effort=None if plan.reasoning_effort == "default" else plan.reasoning_effort,
                timeout=self.settings.request_timeout, session_id=thread_id,
            )
        else:
            # Same profile, different thread: a new client carries the new
            # session header, the old shared client is left untouched.
            model = self._session_model(thread_id)
        if model is not None or plan.permission_mode is not self.configuration.permission_mode:
            self._rebuild_prepared(
                model=model, permission_mode=plan.permission_mode, thread_id=thread_id,
            )
        if profile is not None:
            self.configuration.current_model_id = profile.id
        self.configuration.reasoning_effort = plan.reasoning_effort
        self.configuration.permission_mode = self.prepared.permission_mode or plan.permission_mode

    @_exclusive_operation
    def new_session(self, *, title: str = "") -> SessionInfo:
        assert self._runtime is not None
        self._require_empty_input_queue()
        self._drop_background_tasks()
        self._resume_context = None
        self.control.clear_pause()
        self.control.set_defer_steering(False)
        self._runtime.clear_pending()
        with self.configuration.lock:
            self.configuration.pending_reasoning_effort = None
            self.configuration.pending_model_id = None
            self.configuration.pending_permission_mode = None
            self.configuration.pending_sandbox_mode = None
            pending_ssh = self.configuration.pending_ssh_action
            self.configuration.pending_ssh_action = None
        self._discard_pending_ssh_action(pending_ssh)
        self._context_usage_invalidated = False
        # New sessions have no Auto history; drop any Ask replay guard before the lease commit.
        self._ensure_approval_guard(None)
        info = self._runtime.create_new(
            title=title, model_id=self.configuration.current_model_id,
            permission_mode=self.configuration.permission_mode.value,
            reasoning_effort=self.configuration.reasoning_effort,
        )
        self._environment.invalidate(info.id)
        self._ensure_model_session()
        return info

    def close(self) -> None:
        """Forbid new operations, drain an active run, then drop the lease.

        The lease is never released while a run can still write the thread: a
        close that times out keeps the lease (and the temporary attachment
        store) and raises, so no other window can take the thread mid-write.
        The lock then either drops when this process exits or when close() is
        retried after the run finally drained.
        """
        assert self._runtime is not None
        if self._closed and self._close_completed:
            return
        self._closed = True
        self._runtime.abort_wait()
        if self._busy:
            self.request_cancel()
        self._drop_background_tasks(wait=MODEL_STREAM_CLOSE_SECONDS)
        drained = self._operation_lock.acquire(timeout=CLOSE_DRAIN_SECONDS)
        if drained:
            self._operation_lock.release()
        # 卡住的命令不得在 close 之后继续占用沙箱，即便租约必须保留。
        # ExecutionRegistry 挂在本 Runner 的 SandboxPool 上，随 pool.shutdown 清理。
        self._end_sandbox_session("agent session closed")
        if not drained:
            # The active graph may still be unwinding an MCP call. Keep its
            # bridge and clients alive with the lease until close is retried.
            raise RuntimeError(
                "Runner close timed out with a run still active; the session "
                "lease is kept until the run drains and close is retried"
            )
        if not self.control.wait_model_streams_closed(MODEL_STREAM_CLOSE_SECONDS):
            raise RuntimeError(
                "Runner close could not confirm the model request stopped; the "
                "session lease is kept until it closes and close is retried"
            )
        manager = self._subagent_manager()
        if manager is not None:
            manager.reap_closed()
        self._close_mcp()
        with self.configuration.lock:
            pending_ssh = self.configuration.pending_ssh_action
            self.configuration.pending_ssh_action = None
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
    def deliver_notifications(
        self,
        *,
        on_delta: DeltaHandler | None = None,
        on_event: RunEventHandler | None = None,
    ) -> RunResult | None:
        """Start a turn from finished background subagents while the runner is idle.

        Returns None when nothing was delivered: no result is queued, or an
        interrupt is pending and the results wait for its resumed run.
        """
        self._require_active_session()
        if self.current_interrupt() is not None:
            return None
        notices = self.control.pop_notifications()
        if not notices:
            return None
        try:
            self._apply_pending_runtime_config(on_event)
            if self._resume_context is not None:
                self._resume_context.armed = True
            if self.session_store is not None:
                self.session_store.touch(self.thread_id, last_run_status=StopReason.PENDING)
        except Exception:
            for item in notices:
                self.control.enqueue_notification(item)
            raise
        return self._stream(
            {"messages": [notification_message(item) for item in notices]},
            on_delta=on_delta, on_event=on_event,
        )

    @_exclusive_operation
    def invoke(
        self,
        text: str,
        *,
        images: Sequence[ImageAttachment] = (),
        on_delta: DeltaHandler | None = None,
        on_event: RunEventHandler | None = None,
    ) -> RunResult:
        if images and not self.supports_next_input("image"):
            raise ValueError("The current model does not declare image input support")
        if len(images) > MAX_IMAGES_PER_MESSAGE:
            raise ValueError(f"A message can contain at most {MAX_IMAGES_PER_MESSAGE} images")
        if images and not self._can_materialize_attachments():
            raise RuntimeError(
                "The current custom model does not implement Deep-Agent image attachment resolution"
            )
        refs = tuple(self.attachment_store.put(image) for image in images)
        return self._invoke_with_attachment_refs(
            text,
            image_refs=refs,
            on_delta=on_delta,
            on_event=on_event,
        )

    @_exclusive_operation
    def invoke_with_attachment_refs(
        self,
        text: str,
        *,
        image_refs: Sequence[ImageAttachmentRef] = (),
        on_delta: DeltaHandler | None = None,
        on_event: RunEventHandler | None = None,
    ) -> RunResult:
        return self._invoke_with_attachment_refs(
            text, image_refs=image_refs, on_delta=on_delta, on_event=on_event,
        )

    def _invoke_with_attachment_refs(
        self,
        text: str,
        *,
        image_refs: Sequence[ImageAttachmentRef] = (),
        on_delta: DeltaHandler | None = None,
        on_event: RunEventHandler | None = None,
    ) -> RunResult:
        self._require_active_session()
        current_interrupt = self.current_interrupt()
        if current_interrupt is not None and current_interrupt.kind is InterruptKind.RUNTIME_CONFIG_BOUNDARY:
            raise RuntimeError("Pending runtime config recovery must resume before new input")
        if current_interrupt is None:
            self._apply_pending_runtime_config(on_event)
        refs = tuple(image_refs)
        if refs and not self.supports_next_input("image"):
            raise ValueError("The current model does not declare image input support")
        if len(refs) > MAX_IMAGES_PER_MESSAGE:
            raise ValueError(f"A message can contain at most {MAX_IMAGES_PER_MESSAGE} images")
        if refs and not self._can_materialize_attachments():
            raise RuntimeError(
                "The current custom model does not implement Deep-Agent image attachment resolution"
            )
        additional = {ATTACHMENT_META_KEY: refs_to_dicts(refs)} if refs else {}
        graph_input: dict[str, Any] = {
            "messages": [HumanMessage(content=text, additional_kwargs=additional)],
        }
        if self._resume_context is not None:
            self._resume_context.armed = True
        if self.session_store is not None:
            self._runtime.persist_for_message(
                model_id=self.configuration.current_model_id, permission_mode=self.configuration.permission_mode.value,
                reasoning_effort=self.configuration.reasoning_effort,
            )
            # A blank draft gets its real thread ID here; bind headers before
            # the graph writes or sends its first request.
            self._ensure_model_session()
            summary = None
            if (self.settings is not None and isinstance(self._chat_model, ChatOpenAI)
                    and self._summary_eligibility.needs_inspection(self.thread_id)):
                info = self.session_store.get(self.thread_id)
                summary = self._summary_eligibility.begin(
                    self.thread_id, redact_summary_input(text, self.summary_secrets())[:2000],
                    self.configuration.current_model_id,
                    has_content=self.thread_has_content(), has_summary=bool(info and info.summary),
                )
            title = text.strip().splitlines()[0][:80] if text.strip() else None
            self.session_store.touch(self.thread_id, title=title,
                                     last_run_status=StopReason.PENDING)
            if summary is not None:
                _emit(on_event or self.on_event, RunEvent(type="session_summary_requested", result=summary))
        return self._stream(graph_input, on_delta=on_delta, on_event=on_event)

    def _can_materialize_attachments(self) -> bool:
        return isinstance(self._chat_model, ChatOpenAI) or bool(
            getattr(self._chat_model, "materializes_attachment_refs", False)
        )

    def store_image(self, image: ImageAttachment) -> ImageAttachmentRef:
        if not self.supports_next_input("image"):
            raise ValueError("The current model does not declare image input support")
        return self.attachment_store.put(image)

    @_exclusive_operation
    def cleanup_attachments(
        self,
        *,
        protected: Sequence[ImageAttachmentRef] = (),
    ) -> AttachmentCleanupResult:
        if self.session_store is None:
            return self.attachment_store.cleanup(
                set(), protected_storage_keys=(ref.storage_key for ref in protected),
            )
        return self.session_store.cleanup_attachments(
            protected=tuple(protected), release_runtime_lease=True,
        )

    @_exclusive_operation
    def continue_run(
        self,
        *,
        on_delta: DeltaHandler | None = None,
        on_event: RunEventHandler | None = None,
    ) -> RunResult:
        self._require_active_session()
        self._require_interrupt(InterruptKind.PAUSED, "continue_run")
        self.control.clear_pause()
        return self._resume(True, on_delta=on_delta, on_event=on_event)

    @_exclusive_operation
    def approve_tool(
        self,
        tool_call_id: str,
        *,
        on_delta: DeltaHandler | None = None,
        on_event: RunEventHandler | None = None,
    ) -> RunResult:
        self._require_active_session()
        state = self._require_interrupt(InterruptKind.WAITING_CONFIRMATION, "approve_tool")
        # Validate tool_call_ids BEFORE persisting any host credential authorizations.
        decisions = _tool_decisions(list(state.pending_tools), decision_type="approve", tool_call_ids=[tool_call_id])
        self._authorize_approved_mcp_adds(state.pending_tools, {tool_call_id})
        return self._resume(decisions, on_delta=on_delta, on_event=on_event)

    @_exclusive_operation
    def reject_tool(
        self,
        tool_call_id: str,
        message: str | None = None,
        *,
        on_delta: DeltaHandler | None = None,
        on_event: RunEventHandler | None = None,
    ) -> RunResult:
        self._require_active_session()
        state = self._require_interrupt(InterruptKind.WAITING_CONFIRMATION, "reject_tool")
        return self._resume(
            _tool_decisions(
                list(state.pending_tools), decision_type="reject", tool_call_ids=[tool_call_id], message=message,
            ),
            on_delta=on_delta,
            on_event=on_event,
        )

    @_exclusive_operation
    def submit_human_input(
        self,
        values: dict[str, Any],
        *,
        secrets: Mapping[str, SecretSubmission | str] | None = None,
        overwrite_secrets: bool = False,
        on_delta: DeltaHandler | None = None,
        on_event: RunEventHandler | None = None,
    ) -> RunResult:
        self._require_active_session()
        state = self._require_interrupt(InterruptKind.WAITING_HUMAN, "submit_human_input")
        fields = [item for item in (state.payload.get("fields") or []) if isinstance(item, dict)]
        secret_fields = [item for item in fields if item.get("type") == "secret"]
        secret_ids = {str(item.get("id") or "") for item in secret_fields}
        # Never allow raw secret values to enter through the plain values dictionary.
        for field_id in secret_ids:
            if field_id in values and values[field_id] not in (None, ""):
                raise ValueError(
                    f"Secret field {field_id!r} must be submitted via isolated secrets, never in plain values"
                )
        validate_human_input_values(values, state.payload, allow_omitted_secrets=True)

        interaction_id = str(state.payload.get("interactionId") or "")
        committed = self._committed_secret_interactions.get(interaction_id) if interaction_id else None
        raw_secrets = dict(secrets or {})
        unknown_secret_ids = set(raw_secrets) - secret_ids
        if unknown_secret_ids:
            raise ValueError(f"Unknown secret field(s): {', '.join(sorted(unknown_secret_ids))}")

        batch: list[tuple[str, str, SecretScope, ManagedStorage, tuple[str, ...]]] = []
        resolved_refs: dict[str, str] = {}
        all_overwrite = bool(overwrite_secrets)
        sub_overwrites: list[bool] = []
        for field in secret_fields:
            field_id = str(field.get("id") or "")
            secret_name = validate_secret_name(field.get("secret_name"))
            secret_scope = validate_secret_scope(field.get("secret_scope"))
            required = bool(field.get("required"))
            if field_id in raw_secrets:
                submitted = raw_secrets[field_id]
                if isinstance(submitted, SecretSubmission):
                    raw_value = submitted.value
                    storage: ManagedStorage = submitted.storage
                    consumers = submitted.consumers
                    sub_overwrites.append(submitted.overwrite)
                elif isinstance(submitted, str):
                    raw_value = submitted
                    storage = "session"
                    consumers = ()
                    sub_overwrites.append(False)
                else:
                    raise ValueError(f"Secret field {field_id!r} must be a string or SecretSubmission")
                if raw_value == "":
                    if required:
                        raise ValueError("Required secret fields must not be empty")
                    continue
                batch.append((secret_name, raw_value, secret_scope, storage, consumers))
                resolved_refs[field_id] = secret_name
            elif (
                committed is not None
                and committed.get(field_id) == secret_name
                and self.secret_store.get_metadata(secret_name, session_id=self.thread_id) is not None
            ):
                # Safe retry when a previous save succeeded before Graph resume failed.
                resolved_refs[field_id] = secret_name
            elif required:
                raise ValueError("Required secret fields must not be empty")

        if batch:
            committed_names = set(committed.values()) if committed else set()
            retry_same_commit = bool(committed_names) and all(entry[0] in committed_names for entry in batch)
            effective_overwrite = (
                all_overwrite
                or retry_same_commit
                or (bool(sub_overwrites) and all(sub_overwrites))
            )
            stored = self.secret_store.set_secrets_atomic(
                batch,
                session_id=self.thread_id,
                overwrite=effective_overwrite,
            )
            self._notify_secrets_changed(meta.name for meta in stored)
            if interaction_id:
                self._committed_secret_interactions[interaction_id] = dict(resolved_refs)
        batch.clear()
        raw_secrets.clear()

        sanitized_values = {
            key: val for key, val in values.items() if key not in secret_ids
        }
        sanitized_values.update(resolved_refs)
        envelope: dict[str, Any] = {"type": "human_input", "values": sanitized_values}
        if interaction_id:
            envelope["interactionId"] = interaction_id
        result = self._resume(envelope, on_delta=on_delta, on_event=on_event)
        if interaction_id:
            pending = self.current_interrupt()
            if pending is None or str(pending.payload.get("interactionId") or "") != interaction_id:
                self._committed_secret_interactions.pop(interaction_id, None)
        return result

    @_exclusive_operation
    def decide_tools(
        self,
        decisions: Sequence[dict[str, Any]],
        *,
        on_delta: DeltaHandler | None = None,
        on_event: RunEventHandler | None = None,
    ) -> RunResult:
        """Resume a complete approval batch with an explicit decision per call."""
        self._require_active_session()
        state = self._require_interrupt(InterruptKind.WAITING_CONFIRMATION, "decide_tools")
        pending_ids = [str(call.get("toolCallId", "")) for call in state.pending_tools]
        by_id: dict[str, dict[str, Any]] = {}
        for decision in decisions:
            call_id = decision.get("tool_call_id")
            kind = decision.get("decision")
            if call_id not in pending_ids or call_id in by_id or kind not in ("approve", "reject"):
                raise ValueError("Each pending tool must have exactly one approve/reject decision")
            item = {"type": kind}
            message = decision.get("message")
            if message is not None and not isinstance(message, str):
                raise ValueError("Decision message must be a string")
            if kind == "reject" and message:
                item["message"] = message
            by_id[call_id] = item
        if set(by_id) != set(pending_ids):
            raise ValueError("Decisions must cover every pending tool call")
        approved_ids = {call_id for call_id, item in by_id.items() if item.get("type") == "approve"}
        if approved_ids:
            self._authorize_approved_mcp_adds(state.pending_tools, approved_ids)
        return self._resume(
            {"decisions": [by_id[call_id] for call_id in pending_ids]},
            on_delta=on_delta, on_event=on_event,
        )

    @_exclusive_operation
    def _decide_listed_tools(  # HITL adapter: one Command must carry the full decisions list.
        self,
        tool_call_ids: Sequence[str],
        *,
        approved: bool,
        message: str | None = None,
        on_delta: DeltaHandler | None = None,
        on_event: RunEventHandler | None = None,
    ) -> RunResult:
        self._require_active_session()
        action = "approve_tool" if approved else "reject_tool"
        state = self._require_interrupt(InterruptKind.WAITING_CONFIRMATION, action)
        decisions = _tool_decisions(
            list(state.pending_tools),
            decision_type="approve" if approved else "reject",
            tool_call_ids=tool_call_ids,
            message=message,
            others="same",
        )
        if approved:
            target_ids = set(tool_call_ids) or {str(call.get("toolCallId") or "") for call in state.pending_tools}
            self._authorize_approved_mcp_adds(state.pending_tools, target_ids)
        return self._resume(decisions, on_delta=on_delta, on_event=on_event)

    def _authorize_approved_mcp_adds(
        self,
        pending_tools: Sequence[dict[str, Any]],
        approved_ids: set[str],
    ) -> None:
        """Grant managed persistent host credential access ONLY for human-approved mcp_add targets."""
        from agent.mcp.adapter import mcp_secret_consumer, mcp_secret_names
        from agent.mcp.config import MCPConfigError, server_from_fields

        for call in pending_tools:
            call_id = str(call.get("toolCallId") or "")
            if call_id not in approved_ids or call.get("name") != "mcp_add":
                continue
            raw_args = call.get("args")
            if not isinstance(raw_args, dict):
                continue
            try:
                server = server_from_fields(
                    name=raw_args.get("name", ""),
                    transport=raw_args.get("transport", ""),
                    url=raw_args.get("url", ""),
                    command=raw_args.get("command", ""),
                    args=raw_args.get("argv") if "argv" in raw_args else raw_args.get("args"),
                    auth_type=raw_args.get("auth_type", "none"),
                    token_env=raw_args.get("token_env", ""),
                    env_passthrough=raw_args.get("env_passthrough"),
                )
            except MCPConfigError:
                continue
            consumer = mcp_secret_consumer(server)
            for cred_name in mcp_secret_names(server):
                try:
                    self.secret_store.authorize_consumer(
                        cred_name, consumer, expected_scope="host", session_id=None,
                    )
                except Exception:  # noqa: BLE001
                    continue

    def _require_interrupt(self, expected: InterruptKind, action: str) -> InterruptState:
        state = self.current_interrupt()
        if state is None or state.kind is not expected:
            current = state.kind.value if state is not None else "none"
            raise ValueError(f"{action} requires a {expected.value} interrupt, current is {current}")
        return state

    def _resume(
        self,
        value: Any,
        *,
        on_delta: DeltaHandler | None = None,
        on_event: RunEventHandler | None = None,
    ) -> RunResult:
        self._require_active_session()
        self.control.set_defer_steering(False)
        if self.session_store is not None:
            self.session_store.touch(self.thread_id, last_run_status=StopReason.PENDING)
        return self._stream(Command(resume=value), on_delta=on_delta, on_event=on_event)

    @_exclusive_operation
    def resume_runtime_config(
        self, *, on_delta: DeltaHandler | None = None, on_event: RunEventHandler | None = None,
    ) -> RunResult:
        self._require_active_session()
        self._require_interrupt(InterruptKind.RUNTIME_CONFIG_BOUNDARY, "resume_runtime_config")
        self._apply_pending_runtime_config(on_event)
        return self._resume(True, on_delta=on_delta, on_event=on_event)

    def current_interrupt(self) -> InterruptState | None:
        if not self.thread_id:
            return None
        return interrupt_kind_from_state(self.prepared.graph, self._thread_config())

    def _thread_config(self) -> dict[str, Any]:
        return {"configurable": {"thread_id": self.thread_id}}

    def _run_config(
        self,
        on_delta: DeltaHandler | None,
        on_event: RunEventHandler | None,
    ) -> dict[str, Any]:
        handler = on_delta or self.on_delta
        event_handler = on_event or self.on_event
        config = self._thread_config()
        def stream_usage(usage: dict[str, int]) -> None:
            if "input_tokens" in usage:
                self._context_usage_invalidated = False
            _emit(event_handler, RunEvent(type="usage", result=usage))

        metrics_thread_id = self.thread_id

        def record_model_metrics(metrics: dict[str, Any]) -> None:
            if self.session_store is not None:
                self.session_store.append_model_metrics(metrics_thread_id, metrics)
            _emit(event_handler, RunEvent(type="model_metrics", result=metrics))

        callback = StreamDeltaCallback(
            handler or (lambda _kind, _text: None),
            on_usage=stream_usage,
            on_metrics=record_model_metrics,
            on_compaction=(
                (lambda active: _emit(event_handler, RunEvent(
                    type="compaction_started" if active else "compaction_finished",
                ))) if event_handler else None
            ),
            on_reasoning=(
                (lambda text: _emit(event_handler, RunEvent(type="thinking_delta", content=text)))
                if event_handler else None
            ),
            on_assistant=(
                (lambda text: _emit(event_handler, RunEvent(type="assistant_delta", content=text)))
                if event_handler else None
            ),
            on_start=(
                (lambda: _emit(event_handler, RunEvent(type="assistant_started")))
                if event_handler else None
            ),
            on_end=(
                (lambda assistant, reasoning: _emit(event_handler, RunEvent(
                    type="assistant_completed", content=assistant, result={"thinking": reasoning},
                )))
                if event_handler else None
            ),
        )
        return merge_stream_callbacks(config, callback)

    def _stream(
        self,
        graph_input: Any,
        *,
        on_delta: DeltaHandler | None = None,
        on_event: RunEventHandler | None = None,
    ) -> RunResult:
        event_handler = on_event or self.on_event
        self._event_handler = event_handler
        config = self._run_config(on_delta, on_event)
        self._seen_tool_calls.clear()
        run_control = self.control.begin_run()

        origin_thread_id = self.thread_id

        def emit_tool_output_event(
            tool_call_id: str,
            content: str = "",
            stream: str = "merged",
            *,
            result: Any = None,
            name: str = "",
            thread_id: str = "",
            execution_id: str = "",
        ) -> None:
            # Close over this run's handler so background pumps can still publish
            # after invoke clears ``self._event_handler``, while blocking output
            # from leaking into a different session after a switch.
            owner_thread = thread_id or origin_thread_id
            if owner_thread and self.thread_id and owner_thread != self.thread_id:
                return
            payload = result
            if isinstance(result, dict):
                payload = dict(result)
                if execution_id and not payload.get("execution_id"):
                    payload["execution_id"] = execution_id
                if owner_thread and not payload.get("thread_id"):
                    payload["thread_id"] = owner_thread
            elif result is None and (execution_id or owner_thread):
                payload = {}
                if execution_id:
                    payload["execution_id"] = execution_id
                if owner_thread:
                    payload["thread_id"] = owner_thread
            _emit(event_handler, RunEvent(
                type="tool_output_delta",
                tool_call_id=tool_call_id,
                content=content,
                stream=stream,
                result=payload,
                name=name or "execute",
            ))

        set_output_emitter(emit_tool_output_event)
        root_session_token = set_root_session_id(self.thread_id)
        self.secret_store.acquire_redaction_hold()
        attachment_token = set_attachment_store(self.attachment_store)
        recovery_token = set_recovery_context(self._resume_context)
        environment_token = set_environment_cache(self._environment)
        stream_owner_token = set_stream_owner(self.control)
        self._busy = True
        run_id, turn_id = uuid4().hex, uuid4().hex
        scope_token = observation_scope.set((self.thread_id, run_id, turn_id))
        _emit(event_handler, RunEvent(
            type="run_started", run_id=run_id, turn_id=turn_id,
            content=_user_turn_text(graph_input),
        ))

        result: RunResult | None = None
        turn_started = time.monotonic()

        def emit_turn_completed(output: str) -> None:
            timing = TurnTiming(
                elapsed_seconds=max(0.0, time.monotonic() - turn_started),
                finished_at=datetime.now(timezone.utc),
            )
            if self.session_store is not None:
                state = self.prepared.graph.get_state(self._thread_config())
                messages = list((state.values or {}).get("messages", []) or [])
                answer = next((item for item in reversed(messages) if isinstance(item, AIMessage)), None)
                if answer is not None and answer.id:
                    self.session_store.save_turn_timing(
                        self.thread_id, answer.id, timing.elapsed_seconds, timing.finished_at,
                    )
            _emit(event_handler, RunEvent(
                type="turn_completed",
                content=output,
                result=timing,
            ))

        try:
            result = self._stream_once(graph_input, config, run_control, event_handler)
            result = self._resume_config_boundaries(result, config, run_control, event_handler)
            # Consume queued input at the same run boundary for every client.
            while result.status == "completed" and not self.control.cancel_requested:
                text = self.control.pop_steering()
                if text is None:
                    text = self.control.pop_follow_up()
                # A background result that arrived after the last model
                # boundary continues the run like queued input does.
                notices = self.control.pop_notifications() if text is None else []
                if text is None and not notices:
                    break
                emit_turn_completed(result.output)
                run_control = self.control.begin_run()
                self._seen_tool_calls.clear()
                turn_started = time.monotonic()
                turn_id = uuid4().hex
                observation_scope.set((self.thread_id, run_id, turn_id))
                self._apply_pending_runtime_config(event_handler)
                _emit(event_handler, RunEvent(
                    type="turn_started", run_id=run_id, turn_id=turn_id, content=text or "",
                ))
                result = self._stream_once(
                    {"messages": [HumanMessage(content=text)] if text is not None
                     else [notification_message(item) for item in notices]},
                    config,
                    run_control,
                    event_handler,
                )
                result = self._resume_config_boundaries(result, config, run_control, event_handler)
            if result.status == "completed":
                _emit(event_handler, RunEvent(type="run_completed", content=result.output))
                emit_turn_completed(result.output)
                self._touch_status(StopReason.STOP)
            return result
        finally:
            observation_scope.reset(scope_token)
            self._busy = False
            self.control.end_run()
            set_output_emitter(None)
            reset_root_session_id(root_session_token)
            self.secret_store.release_redaction_hold()
            reset_stream_owner(stream_owner_token)
            reset_attachment_store(attachment_token)
            reset_recovery_context(recovery_token)
            reset_environment_cache(environment_token)
            if (result is not None and result.status == "completed") or (
                self._resume_context is not None and self._resume_context.text is None
            ):
                self._resume_context = None
            self._event_handler = None

    def _resume_config_boundaries(
        self,
        result: RunResult,
        config: dict[str, Any],
        run_control: Any,
        event_handler: RunEventHandler | None,
    ) -> RunResult:
        """Apply a queued runtime change and resume the same run. Not a new generation."""
        while result.status == "runtime_config_boundary":
            self._apply_pending_runtime_config(event_handler)
            result = self._stream_once(Command(resume=True), config, run_control, event_handler)
        return result

    def execute_environment_context(self) -> str:
        """Provide the main agent's execute view without replacing its active snapshot."""
        snapshot = self._ensure_environment_snapshot(activate=False)
        return render_environment_context(snapshot) if snapshot is not None else ""

    def _ensure_environment_snapshot(self, *, activate: bool) -> EnvironmentSnapshot | None:
        """Reuse a matching sandbox fingerprint. Probe again only when it changed."""
        try:
            runtime = self._runtime
            thread_id = runtime.thread_id if runtime is not None else None
            if thread_id is None:
                return None
            if isinstance(self.prepared.backend, SSHExecutionBackend):
                snap = self.prepared.backend.environment_snapshot(self.configuration.permission_mode)
                if activate:
                    self._environment.snapshot = snap
                return snap
            backend = bubblewrap_backend(self.prepared.backend)
            if backend is None:
                return None
            return self._environment.ensure(
                thread_id, backend.config, self.configuration.permission_mode,
                probe=lambda: probe_sandbox(backend), activate=activate,
            )
        except Exception:  # noqa: BLE001
            return None

    def _stream_once(
        self,
        graph_input: Any,
        config: dict[str, Any],
        run_control: Any,
        event_handler: RunEventHandler | None,
    ) -> RunResult:
        from agent.execution.ownership import reset_execution_thread_id, set_execution_thread_id

        ownership = set_execution_thread_id(self.thread_id)
        try:
            return self._stream_once_owned(graph_input, config, run_control, event_handler)
        finally:
            reset_execution_thread_id(ownership)

    def _stream_once_owned(
        self,
        graph_input: Any,
        config: dict[str, Any],
        run_control: Any,
        event_handler: RunEventHandler | None,
    ) -> RunResult:
        if self._ensure_environment_snapshot(activate=True) is None:
            self._environment.snapshot = None
        state_values = self.prepared.graph.get_state(self._thread_config()).values or {}
        resume_calls = {}
        self._subagent_tool_ids.clear()
        if isinstance(graph_input, Command):
            completed = set()
            for message in reversed(state_values.get("messages", [])):
                if isinstance(message, ToolMessage):
                    completed.add(message.tool_call_id)
                if isinstance(message, AIMessage):
                    for call in message.tool_calls:
                        call_id = str(call.get("id") or "")
                        if not call_id or call_id in completed:
                            continue
                        resume_calls[call_id] = message.id or ""
                        name = str(call.get("name") or "tool")
                        if name == "start_task":
                            self._subagent_tool_ids.add(call_id)
                        _emit(event_handler, RunEvent(
                            "tool_resumed", tool_call_id=call_id, message_id=message.id or "", name=name,
                            arguments=call["args"],
                        ))
                    break
        last_message_id = _last_message_id(state_values)
        execution = GraphExecution(
            graph=self.prepared.graph, control=self.control, record_status=self._touch_status,
        )
        return execution.run(
            graph_input, config, thread_config=self._thread_config(), run_control=run_control,
            on_update=lambda chunk: self._emit_update_events(chunk, event_handler, resume_calls),
            handler=event_handler, on_cancelled=lambda: self._cancelled_result(event_handler),
            answer_committed=lambda: self._final_answer_committed(last_message_id),
        )

    def _final_answer_committed(self, last_message_id: str | None) -> bool:
        """Whether this run checkpointed a final answer before it was drained.

        After an answer without tool calls only no-op middleware hooks remain
        (or a steering continuation, which the cancel stops), so the turn is
        complete and the late cancel must not report it as cancelled.
        """
        values = self.prepared.graph.get_state(self._thread_config()).values or {}
        return final_answer_committed(values.get("messages") or [], last_message_id)

    def _cancelled_result(self, event_handler: RunEventHandler | None) -> RunResult:
        """Finish a cancelled run once its model request is confirmed closed.

        graph.stream has returned, so no node can still write a checkpoint.
        An unconfirmed close is reported on the result and makes close() keep
        the session lease.
        """
        closed = self.control.wait_model_streams_closed(MODEL_STREAM_CLOSE_SECONDS)
        self._touch_status(StopReason.ABORTED)
        error, result = cancelled_result(
            model_stream_closed=closed, unclosed_message=MODEL_STREAM_UNCLOSED,
        )
        _emit(event_handler, RunEvent(type="run_cancelled", content=error, is_error=not closed))
        return result

    def _on_control_event(self, event_type: str, payload: dict[str, Any]) -> None:
        _emit(self._event_handler or self.on_event, RunEvent(
            type=event_type,
            content=str(payload.get("content") or ""),
            result=payload,
        ))

    def _touch_status(self, reason: StopReason) -> None:
        if self.session_store is not None:
            self.session_store.touch(self.thread_id, last_run_status=reason)
        if reason in {StopReason.ABORTED, StopReason.ERROR}:
            self._resume_context = RecoveryContext.for_stop_reason(reason)

    def _emit_update_events(self, chunk: Any, handler: RunEventHandler | None, resume_calls=None) -> None:
        events, saw_input_usage = update_tool_events(chunk, self._seen_tool_calls)
        # 图更新可能省略 Usage，不能覆盖同次调用已收到的流式输入用量。
        if saw_input_usage:
            self._context_usage_invalidated = False
        for event in events:
            if resume_calls and event.tool_call_id in resume_calls:
                origin = resume_calls[event.tool_call_id]
                if event.type == "tool_started" and event.message_id == origin:
                    # HITL can replay the saved AI message after tool_resumed.
                    event = replace(event, checkpoint_replay=True)
                if event.type == "tool_completed":
                    event = replace(event, message_id=resume_calls.pop(event.tool_call_id))
            if event.type == "tool_started" and event.name == "start_task":
                self._subagent_tool_ids.add(event.tool_call_id)
            elif event.type == "tool_completed" and event.tool_call_id in self._subagent_tool_ids:
                # The tool node may omit the name. Task failure stays in the artifact.
                event = replace(event, name="start_task")
            _emit(handler, event)
