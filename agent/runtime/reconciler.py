"""Unified runtime reconciliation, graph rebuild, session-switch commit, and typed runner ports."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from langchain_core.language_models.chat_models import BaseChatModel

from agent.bootstrap.factory import build_agent
from agent.execution.backend import BackendSelection
from agent.execution.filesystem import WorkspaceCompositeBackend
from agent.execution.policy import SandboxMode
from agent.execution.ports import interactive_backend
from agent.execution.types import ExecutionMode
from agent.models.profile import ModelProfile
from agent.redaction import SecretRef, known_secret_refs
from agent.runtime.auto_approval import ApprovalJournal
from agent.runtime.contracts import RunEvent, RunEventHandler
from agent.runtime.events import _emit
from agent.runtime.permissions import (
    AUTO_FALLBACK_REASON,
    PermissionMode,
    allow_mode_available,
    allow_mode_unavailable_reason,
    parse_permission_mode,
    permission_available,
)
from agent.secrets.store import ManagedStorage, SecretMetadata, SecretScope
from agent.sessions.contracts import SessionInfo
from agent.sessions.lifecycle import RestorePlan, SessionLeaseLike
from agent.sessions.snapshots import SessionSnapshot
from agent.ssh.backend import SSHExecutionBackend

if TYPE_CHECKING:
    from agent.execution.pool import SandboxPool
    from agent.runtime.runner import AgentRunner


class SecretsPort:
    """Typed session-bound credential port exposed as ``runner.secrets``."""

    def __init__(self, runner: AgentRunner) -> None:
        self._runner = runner

    def summary_refs(self) -> tuple[SecretRef, ...]:
        r = self._runner
        base = known_secret_refs(r.settings or r._spec.settings, r._spec.deepseek_api_key)
        return (*base, *r.secret_store.redaction_refs(session_id=r.thread_id))

    def list(self) -> list[SecretMetadata]:
        return self._runner.secret_store.list_secrets(session_id=self._runner.thread_id)

    def find_conflicts(self, items: Sequence[tuple[str, ManagedStorage]]) -> list[SecretMetadata]:
        return self._runner.secret_store.find_conflicts(items, session_id=self._runner.thread_id)

    def notify_changed(self, names: Iterable[str]) -> None:
        invalidate = getattr(self._runner.mcp, "invalidate_credential", None)
        if not callable(invalidate):
            return
        for name in dict.fromkeys(names):
            if name:
                invalidate(name)

    def set(
        self,
        name: str,
        value: str,
        *,
        scope: SecretScope,
        storage: ManagedStorage = "session",
        consumers: Sequence[str] = (),
        overwrite: bool = False,
    ) -> SecretMetadata:
        meta = self._runner.secret_store.set_secret(
            name, value, scope=scope, storage=storage,
            session_id=self._runner.thread_id, consumers=consumers, overwrite=overwrite,
        )
        self.notify_changed((meta.name,))
        return meta

    def delete(self, name: str, *, storage: ManagedStorage | None = None) -> bool:
        removed = self._runner.secret_store.delete_secret(name, storage=storage, session_id=self._runner.thread_id)
        if removed:
            self.notify_changed((name,))
        return removed

    def authorize_consumer(
        self, name: str, consumer: str, *, expected_scope: SecretScope = "host",
    ) -> bool:
        return self._runner.secret_store.authorize_consumer(
            name, consumer, expected_scope=expected_scope, session_id=self._runner.thread_id,
        )


class ExecutionsPort:
    """Typed interactive execution port exposed as ``runner.executions``."""

    def __init__(self, runner: AgentRunner) -> None:
        self._runner = runner

    @property
    def pool(self) -> SandboxPool | None:
        return self._runner.prepared.sandbox_pool

    def snapshots(self, thread_id: str | None = None) -> dict[str, dict[str, Any]]:
        owner = self._runner.thread_id if thread_id is None else thread_id
        backend = interactive_backend(self._runner.prepared.backend)
        return backend.execution_snapshots(owner) if backend is not None and owner else {}

    def list_active(self, thread_id: str | None = None) -> list[dict[str, Any]]:
        owner = self._runner.thread_id if thread_id is None else thread_id
        backend = interactive_backend(self._runner.prepared.backend)
        return list(backend.list_active_executions(owner)) if backend is not None and owner else []

    def send_input(
        self,
        execution_id: str,
        *,
        chars: str = "",
        action: str = "write",
        write_timeout: float = 15.0,
    ) -> None:
        backend = interactive_backend(self._runner.prepared.backend)
        if backend is None:
            raise NotImplementedError("Active backend does not support direct process input")
        backend.send_execution_input(
            execution_id, chars=chars, action=action, write_timeout=write_timeout, thread_id=self._runner.thread_id,
        )

    def resize(self, execution_id: str, rows: int, cols: int) -> None:
        backend = interactive_backend(self._runner.prepared.backend)
        if backend is not None and self._runner.thread_id:
            backend.resize_execution(execution_id, rows, cols, thread_id=self._runner.thread_id)


class TasksPort:
    """Typed subagent background task port exposed as ``runner.tasks``."""

    def __init__(self, runner: AgentRunner) -> None:
        self._runner = runner

    def _manager(self) -> Any:
        return getattr(self._runner.control, "subagent_manager", None)

    @property
    def background_count(self) -> int:
        manager = self._manager()
        return manager.background_count if manager is not None else 0

    @property
    def log_store(self) -> Any:
        manager = self._manager()
        return getattr(manager, "log_store", None) if manager is not None else None

    def cancel_all(self) -> None:
        manager = self._manager()
        if manager is not None:
            manager.cancel_all()

    def drop(self, *, wait: float | None = None) -> bool:
        manager = self._manager()
        stopped = manager.cancel_all(wait=wait, discard=True) if manager is not None else True
        self._runner.control.clear_notifications()
        return stopped


def rebuild_prepared(
    runner: AgentRunner,
    *,
    model: BaseChatModel | None = None,
    permission_mode: PermissionMode | None = None,
    thread_id: str | None = ...,  # type: ignore[assignment]
    backend_selection: BackendSelection | None = ...,  # type: ignore[assignment]
) -> None:
    mode = permission_mode or runner.configuration.permission_mode
    chat = model if model is not None else runner._chat_model
    if chat is None and runner.settings is not None:
        chat = runner._build_chat_model(
            runner.settings.get_profile(runner.configuration.current_model_id),
            trust_env=runner._spec.trust_env,
            http_proxy_mode=runner.settings.http_proxy_mode,
            reasoning_effort=None if runner.configuration.reasoning_effort == "default" else runner.configuration.reasoning_effort,
            attachment_store=runner.attachment_store,
            timeout=runner.settings.request_timeout,
            session_id=runner._runtime.thread_id if runner._runtime is not None else None,
        )
    if thread_id is ...:
        thread_id = runner._runtime.thread_id if runner._runtime is not None else None
    effective_selection = runner.prepared.backend_selection if backend_selection is ... else backend_selection
    runner.prepared = build_agent(
        runner._spec, chat, mode, runner._checkpointer,
        runner.control, runner._pause_condition,
        interrupt_on_override=runner._custom_interrupt_on if mode is PermissionMode.ASK else None,
        backend_selection=effective_selection,
        mcp=runner.mcp, settings=runner.settings,
        thread_id=thread_id,
    )
    runner._bind_backend_secrets()
    runner._chat_model = chat


def session_model(runner: AgentRunner, thread_id: str | None) -> BaseChatModel | None:
    if runner.settings is None or runner._chat_model is None:
        return None
    if not hasattr(runner._chat_model, "_deep_agent_session_id"):
        return None
    model_id = getattr(runner._chat_model, "_deep_agent_model_id", None)
    if not isinstance(model_id, str) or not model_id:
        return None
    try:
        profile = runner.settings.get_profile(model_id)
    except KeyError:
        return None
    if not profile.has_session_headers:
        return None
    expected = profile.resolved_headers(thread_id)
    if dict(getattr(runner._chat_model, "default_headers", None) or {}) == expected:
        return None
    effort = runner.configuration.reasoning_effort
    return runner._build_chat_model(
        profile, attachment_store=runner.attachment_store,
        trust_env=runner._spec.trust_env,
        http_proxy_mode=runner.settings.http_proxy_mode,
        reasoning_effort=None if effort == "default" else effort,
        timeout=runner.settings.request_timeout, session_id=thread_id,
    )


def ensure_runtime_ready(runner: AgentRunner, thread_id: str | None) -> None:
    """Reconcile session-bound model headers AND Ask replay guard in at most ONE graph rebuild."""
    model = session_model(runner, thread_id)
    guard_mismatch = (
        runner.prepared.permission_mode is PermissionMode.ASK
        and (bool(thread_id) and ApprovalJournal.has_thread(runner._checkpointer, thread_id)) != runner.prepared.approval_guard
    )
    if model is not None or guard_mismatch:
        runner._rebuild_prepared(model=model, thread_id=thread_id)


def apply_sandbox_mode(runner: AgentRunner, mode: SandboxMode) -> None:
    backend = runner.prepared.backend
    if isinstance(backend, SSHExecutionBackend):
        runner.ssh.set_scope(mode)
        runner._environment.invalidate(runner.thread_id)
        return
    if not isinstance(backend, WorkspaceCompositeBackend):
        raise ValueError("Sandbox mode can only be changed for a Bubblewrap or SSH backend")
    backend.apply_sandbox_mode(mode)
    if runner._sandbox_config is not None:
        runner._sandbox_config = replace(runner._sandbox_config, mode=mode)
    if runner._spec.sandbox is not None:
        runner._spec = replace(runner._spec, sandbox=replace(runner._spec.sandbox, mode=mode))


def apply_restore_plan(
    runner: AgentRunner, plan: RestorePlan, *, thread_id: str | None = ...,  # type: ignore[assignment]
) -> None:
    if thread_id is ...:
        thread_id = runner._runtime.thread_id if runner._runtime is not None else None
    profile: ModelProfile | None = None
    model: BaseChatModel | None = None
    if runner.settings is not None and plan.model_id and (
        plan.model_id != runner.configuration.current_model_id or plan.reasoning_effort != runner.configuration.reasoning_effort
    ):
        profile = runner.settings.get_profile(plan.model_id)
        model = runner._build_chat_model(
            profile, attachment_store=runner.attachment_store,
            trust_env=runner._spec.trust_env,
            http_proxy_mode=runner.settings.http_proxy_mode,
            reasoning_effort=None if plan.reasoning_effort == "default" else plan.reasoning_effort,
            timeout=runner.settings.request_timeout, session_id=thread_id,
        )
    else:
        model = session_model(runner, thread_id)
    guard_needed = (
        plan.permission_mode is PermissionMode.ASK
        and bool(thread_id)
        and ApprovalJournal.has_thread(runner._checkpointer, thread_id)
    )
    if (
        model is not None
        or plan.permission_mode is not runner.configuration.permission_mode
        or plan.permission_mode is not runner.prepared.permission_mode
        or guard_needed != runner.prepared.approval_guard
    ):
        runner._rebuild_prepared(model=model, permission_mode=plan.permission_mode, thread_id=thread_id)
    if profile is not None:
        runner.configuration.current_model_id = profile.id
    runner.configuration.reasoning_effort = plan.reasoning_effort
    runner.configuration.permission_mode = runner.prepared.permission_mode or plan.permission_mode


def load_and_commit_switch(
    runner: AgentRunner, info: SessionInfo, lease: SessionLeaseLike | None,
) -> SessionSnapshot:
    assert runner._runtime is not None
    previous = (
        runner._chat_model, runner.configuration.current_model_id, runner.configuration.permission_mode,
        runner.configuration.pending_model_id, runner.configuration.pending_permission_mode,
        runner.configuration.reasoning_effort, runner.configuration.pending_reasoning_effort,
    )
    plan = runner._runtime.restore_plan(
        info, execution_mode=runner.prepared.execution_mode, auto_available=runner.auto_available(),
    )
    try:
        snapshot = runner.load_session(info.id)
        if snapshot is None:
            raise KeyError(f"Unknown session: {info.id}")
        apply_restore_plan(runner, plan, thread_id=info.id)
        has_checkpoint = runner._runtime.thread_has_checkpoint(info.id)
        recovery = runner._runtime.recovery_context(
            info, has_checkpoint=has_checkpoint, interrupt_active=snapshot.interrupt_kind is not None,
        )
        runner.session_store.touch(
            info.id, model_id=runner.configuration.current_model_id,
            permission_mode=runner.configuration.permission_mode.value,
            reasoning_effort=runner.configuration.reasoning_effort,
        )
        refreshed = runner._runtime.get(info.id)
    except Exception:
        try:
            old_model, old_id, old_mode, old_pm, old_pp, old_eff, old_peff = previous
            runner._rebuild_prepared(model=old_model, permission_mode=old_mode)
            with runner.configuration.lock:
                runner.configuration.current_model_id = old_id
                runner.configuration.permission_mode = old_mode
                runner.configuration.pending_model_id = old_pm
                runner.configuration.pending_permission_mode = old_pp
                runner.configuration.reasoning_effort = old_eff
                runner.configuration.pending_reasoning_effort = old_peff
        finally:
            if lease is not None:
                lease.release()
        raise
    if refreshed is not None:
        snapshot.info = refreshed
    if lease is not None:
        runner._runtime.adopt(snapshot.info.id, lease)
    else:
        runner._runtime.bind(snapshot.info.id)
    runner.secret_store.prune_retired()
    runner.configuration.pending_reasoning_effort = info.pending_reasoning_effort
    runner._context_usage_invalidated = False
    runner.configuration.pending_model_id = info.pending_model_id
    runner.configuration.pending_permission_mode = parse_permission_mode(info.pending_permission_mode or "")
    if runner.configuration.pending_model_id and runner.settings is not None:
        try:
            runner.settings.get_profile(runner.configuration.pending_model_id)
        except KeyError:
            snapshot.notices.append(f"Pending model {runner.configuration.pending_model_id} is unavailable; switch cancelled.")
            runner.configuration.pending_model_id = None
            runner.configuration.pending_reasoning_effort = None
    if runner.configuration.pending_permission_mode is PermissionMode.ALLOW and not allow_mode_available(runner.prepared.execution_mode):
        snapshot.notices.append("Pending allow permission is unavailable here; switch cancelled.")
        runner.configuration.pending_permission_mode = None
    runner._save_pending_config()
    runner.control.clear_pause()
    runner.control.set_defer_steering(bool(snapshot.interrupt_kind))
    snapshot.notices.extend(plan.notices)
    runner._resume_context = recovery
    runner._environment.invalidate(snapshot.info.id)
    if runner.is_ssh_active():
        runner.request_ssh_deactivate(stop_services=False)
        apply_pending_runtime_config(runner)
        snapshot.notices.append("Resumed session in local mode (disconnected previous SSH target).")
    runner._restore_configured_sandbox_mode()
    return snapshot


def apply_pending_runtime_config(runner: AgentRunner, handler: RunEventHandler | None = None) -> None:
    failures: list[str] = []
    ssh_notices: list[str] = []
    ssh_cleanup: dict[str, Any] | None = None
    applied_sandbox = None
    applied_ssh = False
    activated_ssh_backend: SSHExecutionBackend | None = None
    replaced_ssh_backend: SSHExecutionBackend | None = None
    failed_pending_ssh_backend: SSHExecutionBackend | None = None

    with runner.configuration.lock:
        cfg = runner.configuration
        model_id, mode, effort = cfg.pending_model_id, cfg.pending_permission_mode, cfg.pending_reasoning_effort
        sandbox_mode, ssh_action = cfg.pending_sandbox_mode, cfg.pending_ssh_action
        mcp_dirty = runner.mcp is not None and runner.mcp.toolset_dirty()
        if (
            model_id is None and mode is None and effort is None
            and sandbox_mode is None and ssh_action is None and not mcp_dirty
        ):
            return
        profile = runner.current_model()
        if model_id is not None:
            try:
                if runner.settings is None:
                    raise KeyError(model_id)
                profile = runner.settings.get_profile(model_id)
                if effort is None:
                    effort = "default"
            except KeyError:
                failures.append(f"Pending model {model_id} is unavailable")
                model_id = effort = None
        if effort is not None and effort != "default" and (profile is None or effort not in profile.reasoning_efforts):
            failures.append(f"Pending reasoning effort {effort} is unavailable; using default")
            effort = "default"

        next_execution_mode = runner.prepared.execution_mode
        next_backend_selection = runner.prepared.backend_selection
        next_spec_backend = runner._spec.backend
        if ssh_action is not None:
            action_kind, action_payload = ssh_action
            if action_kind == "activate":
                ssh_backend = action_payload
                next_execution_mode = ExecutionMode.REMOTE_SSH
                next_backend_selection = BackendSelection(
                    ssh_backend, ExecutionMode.REMOTE_SSH,
                    warning=(
                        f"Remote SSH ({ssh_backend.profile.alias}): "
                        "no local Bubblewrap sandbox isolation; commands run with remote SSH user permissions."
                    ),
                )
                next_spec_backend = ssh_backend
                if (mode or cfg.permission_mode) is PermissionMode.ALLOW:
                    mode = PermissionMode.ASK
                    ssh_notices.append(
                        f"Permission downgraded from allow to ask on SSH connect ({ssh_backend.profile.alias}); "
                        "remote SSH has no local bwrap sandbox."
                    )
            elif action_kind == "deactivate":
                next_backend_selection = runner._local_backend_selection
                next_execution_mode = (
                    runner._local_backend_selection.mode
                    if runner._local_backend_selection is not None else ExecutionMode.CUSTOM
                )
                next_spec_backend = runner._local_spec_backend

        if mode is PermissionMode.ALLOW and not allow_mode_available(next_execution_mode):
            failures.append(allow_mode_unavailable_reason(next_execution_mode))
            mode = None
        if mode is PermissionMode.AUTO and not permission_available(
            PermissionMode.AUTO, execution_mode=next_execution_mode,
            has_deepseek_key=bool(runner._spec.deepseek_api_key),
        ):
            failures.append(AUTO_FALLBACK_REASON)
            mode = PermissionMode.ASK

        previous = runner.prepared, runner._chat_model, runner._spec
        applied_mcp = False
        rebuild_needed = any((model_id is not None, mode is not None, effort is not None, mcp_dirty, ssh_action is not None))
        rebuild_succeeded = False
        target_mode = mode or cfg.permission_mode
        target_effort = effort if effort is not None else cfg.reasoning_effort
        if rebuild_needed:
            try:
                chat = runner._chat_model
                if profile is not None and (model_id is not None or effort is not None):
                    chat = runner._build_chat_model(
                        profile, attachment_store=runner.attachment_store,
                        trust_env=runner._spec.trust_env,
                        http_proxy_mode=runner.settings.http_proxy_mode,
                        reasoning_effort=None if target_effort == "default" else target_effort,
                        timeout=runner.settings.request_timeout, session_id=runner.thread_id,
                    )
                if ssh_action is not None:
                    runner._spec = replace(runner._spec, backend=next_spec_backend)
                runner._rebuild_prepared(model=chat, permission_mode=target_mode, backend_selection=next_backend_selection)
                rebuild_succeeded = True
            except Exception as exc:  # noqa: BLE001
                runner.prepared, runner._chat_model, runner._spec = previous
                if ssh_action is not None and ssh_action[0] == "activate":
                    failed_pending_ssh_backend = ssh_action[1]
                failures.append(str(exc))
                model_id = mode = effort = None
                applied_mcp = applied_ssh = False

        if rebuild_succeeded:
            applied_mcp = mcp_dirty
            if ssh_action is not None:
                applied_ssh = True
                if ssh_action[0] == "activate":
                    activated_ssh_backend = ssh_action[1]
                    replaced_ssh_backend = runner.ssh.commit_active_backend(activated_ssh_backend, session_id=runner.thread_id)
                    cfg.sandbox_mode = activated_ssh_backend.scope
                elif ssh_action[0] == "deactivate":
                    try:
                        ssh_cleanup = runner.ssh.disconnect(stop_services=bool(ssh_action[1]))
                    except Exception as exc:  # noqa: BLE001
                        failures.append(f"SSH disconnect cleanup error: {exc}")
                    cfg.sandbox_mode = runner._sandbox_config.mode if runner._sandbox_config is not None else runner._configured_sandbox_mode
                try:
                    runner._environment.invalidate(runner.thread_id)
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"Environment cache invalidation failed: {exc}")
            if model_id is not None:
                runner._context_usage_invalidated = True
                cfg.current_model_id = profile.id
            if mode is not None:
                cfg.permission_mode = mode
            if effort is not None:
                cfg.reasoning_effort = effort
            if runner.session_store is not None:
                try:
                    runner.session_store.touch(
                        runner.thread_id, model_id=cfg.current_model_id,
                        permission_mode=target_mode.value, reasoning_effort=target_effort,
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"Session metadata update failed: {exc}")

        if sandbox_mode is not None:
            try:
                apply_sandbox_mode(runner, sandbox_mode)
                applied_sandbox = sandbox_mode
            except Exception as exc:  # noqa: BLE001
                failures.append(str(exc))
        cfg.pending_model_id = cfg.pending_permission_mode = cfg.pending_reasoning_effort = None
        cfg.pending_sandbox_mode = cfg.pending_ssh_action = None
        if applied_sandbox is not None:
            cfg.sandbox_mode = applied_sandbox
        try:
            runner._save_pending_config()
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
    for stale in (replaced_ssh_backend, failed_pending_ssh_backend):
        if stale is not None:
            try:
                stale.close(stop_services=False)
            except Exception:  # noqa: BLE001
                pass
    if activated_ssh_backend is not None and forwards_to_restore:
        restored_labels: list[str] = []
        for local_port, remote_port in forwards_to_restore.items():
            try:
                activated_ssh_backend.connection.forward_port(local_port, remote_port)
                restored_labels.append(f"127.0.0.1:{local_port}→:{remote_port}")
            except Exception as exc:  # noqa: BLE001
                failures.append(f"Failed to restore SSH port forward 127.0.0.1:{local_port}→:{remote_port}: {exc}")
        if restored_labels:
            ssh_notices.append(f"Restored SSH port forward(s): {', '.join(restored_labels)}")
    for failure in failures:
        _emit(handler or runner.on_event, RunEvent(type="runtime_config_failed", content=failure, is_error=True))
    if any((model_id is not None, mode is not None, effort is not None, applied_sandbox is not None, applied_mcp, applied_ssh)):
        _emit(handler or runner.on_event, RunEvent(
            type="runtime_config_applied",
            result={
                "model_id": runner.configuration.current_model_id,
                "permission_mode": runner.configuration.permission_mode.value,
                "reasoning_effort": runner.configuration.reasoning_effort,
                "reasoning_changed": effort is not None,
                "model_changed": model_id is not None,
                "permission_changed": mode is not None,
                "sandbox_mode": runner.configuration.sandbox_mode,
                "sandbox_changed": applied_sandbox is not None,
                "mcp_changed": applied_mcp,
                "ssh_changed": applied_ssh,
                "ssh_active": runner.is_ssh_active(),
                "ssh_status": runner.ssh_status(),
                "ssh_notices": ssh_notices,
                "ssh_cleanup": ssh_cleanup,
            },
        ))
