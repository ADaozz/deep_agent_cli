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
        return (*known_secret_refs(r.settings or r._spec.settings, r._spec.deepseek_api_key), *r.secret_store.redaction_refs(session_id=r.thread_id))

    def list(self) -> list[SecretMetadata]:
        return self._runner.secret_store.list_secrets(session_id=self._runner.thread_id)

    def find_conflicts(self, items: Sequence[tuple[str, ManagedStorage]]) -> list[SecretMetadata]:
        return self._runner.secret_store.find_conflicts(items, session_id=self._runner.thread_id)

    def notify_changed(self, names: Iterable[str]) -> None:
        if callable(invalidate := getattr(self._runner.mcp, "invalidate_credential", None)):
            for name in dict.fromkeys(names):
                if name:
                    invalidate(name)

    def set(
        self, name: str, value: str, *, scope: SecretScope, storage: ManagedStorage = "session",
        consumers: Sequence[str] = (), overwrite: bool = False, preserve_consumers: bool = False,
    ) -> SecretMetadata:
        meta = self._runner.secret_store.set_secret(
            name, value, scope=scope, storage=storage, session_id=self._runner.thread_id,
            consumers=consumers, overwrite=overwrite, preserve_consumers=preserve_consumers,
        )
        self.notify_changed((meta.name,))
        return meta

    def rotate(
        self, name: str, value: str, *, storage: ManagedStorage | None = None,
    ) -> SecretMetadata:
        meta = self._runner.secret_store.rotate_secret(name, value, storage=storage, session_id=self._runner.thread_id)
        self.notify_changed((meta.name,))
        return meta

    def delete(self, name: str, *, storage: ManagedStorage | None = None) -> bool:
        removed = self._runner.secret_store.delete_secret(name, storage=storage, session_id=self._runner.thread_id)
        if removed:
            self.notify_changed((name,))
        return removed

    def authorize_consumer(self, name: str, consumer: str, *, expected_scope: SecretScope = "host") -> bool:
        return self._runner.secret_store.authorize_consumer(name, consumer, expected_scope=expected_scope, session_id=self._runner.thread_id)

    def revoke_consumer(self, name: str, consumer: str) -> bool:
        changed = self._runner.secret_store.revoke_consumer(name, consumer, session_id=self._runner.thread_id)
        if changed:
            self.notify_changed((name,))
        return changed


class ExecutionsPort:
    """Typed interactive execution port exposed as ``runner.executions``."""

    def __init__(self, runner: AgentRunner) -> None:
        self._runner = runner

    @property
    def pool(self) -> SandboxPool | None:
        return self._runner.prepared.sandbox_pool

    def snapshots(self, thread_id: str | None = None) -> dict[str, dict[str, Any]]:
        owner, backend = (self._runner.thread_id if thread_id is None else thread_id), interactive_backend(self._runner.prepared.backend)
        return backend.execution_snapshots(owner) if backend is not None and owner else {}

    def list_active(self, thread_id: str | None = None) -> list[dict[str, Any]]:
        owner, backend = (self._runner.thread_id if thread_id is None else thread_id), interactive_backend(self._runner.prepared.backend)
        return list(backend.list_active_executions(owner)) if backend is not None and owner else []

    def send_input(self, execution_id: str, *, chars: str = "", action: str = "write", write_timeout: float = 15.0) -> None:
        if (backend := interactive_backend(self._runner.prepared.backend)) is None:
            raise NotImplementedError("Active backend does not support direct process input")
        backend.send_execution_input(execution_id, chars=chars, action=action, write_timeout=write_timeout, thread_id=self._runner.thread_id)

    def resize(self, execution_id: str, rows: int, cols: int) -> None:
        if (backend := interactive_backend(self._runner.prepared.backend)) is not None and self._runner.thread_id:
            backend.resize_execution(execution_id, rows, cols, thread_id=self._runner.thread_id)


class TasksPort:
    """Typed subagent background task port exposed as ``runner.tasks``."""

    def __init__(self, runner: AgentRunner) -> None:
        self._runner = runner

    def _manager(self) -> Any:
        return getattr(self._runner.control, "subagent_manager", None)

    @property
    def background_count(self) -> int:
        return m.background_count if (m := self._manager()) is not None else 0

    @property
    def log_store(self) -> Any:
        return getattr(m, "log_store", None) if (m := self._manager()) is not None else None

    def cancel_all(self) -> None:
        if (m := self._manager()) is not None:
            m.cancel_all()

    def drop(self, *, wait: float | None = None) -> bool:
        stopped = m.cancel_all(wait=wait, discard=True) if (m := self._manager()) is not None else True
        self._runner.control.clear_notifications()
        return stopped


def _build_profile_model(runner: AgentRunner, profile: ModelProfile, *, effort: str, thread_id: str | None) -> BaseChatModel:
    assert runner.settings is not None
    return runner._build_chat_model(
        profile, attachment_store=runner.attachment_store, trust_env=runner._spec.trust_env,
        http_proxy_mode=runner.settings.http_proxy_mode,
        reasoning_effort=None if effort == "default" else effort,
        timeout=runner.settings.request_timeout, session_id=thread_id,
    )


def _close_model_quiet(model: Any) -> None:
    if model is None:
        return
    from agent.models.stream_lifecycle import close_model_http_clients

    try:
        close_model_http_clients(model)
    except Exception:  # noqa: BLE001
        pass


def _close_extra_models(prepared: Any) -> None:
    extra = getattr(prepared, "owned_extra_models", ())
    if not extra:
        return
    for extra_model in extra:
        _close_model_quiet(extra_model)
    try:
        prepared.owned_extra_models = ()
    except Exception:  # noqa: BLE001
        pass


def rebuild_prepared(
    runner: AgentRunner, *, model: BaseChatModel | None = None, permission_mode: PermissionMode | None = None,
    thread_id: str | None = ..., backend_selection: BackendSelection | None = ...,  # type: ignore[assignment]
    owns_model: bool | None = None,
) -> None:
    mode = permission_mode or runner.configuration.permission_mode
    tid = (runner._runtime.thread_id if runner._runtime is not None else None) if thread_id is ... else thread_id
    chat = model if model is not None else runner._chat_model
    built_new_chat = False
    if chat is None and runner.settings is not None:
        chat = _build_profile_model(runner, runner.settings.get_profile(runner.configuration.current_model_id), effort=runner.configuration.reasoning_effort, thread_id=tid)
        built_new_chat = True
    eff_sel = runner.prepared.backend_selection if backend_selection is ... else backend_selection
    old_prepared, old_chat, old_owned = runner.prepared, runner._chat_model, bool(getattr(runner, "_owns_chat_model", False))
    try:
        next_prepared = build_agent(
            runner._spec, chat, mode, runner._checkpointer, runner.control, runner._pause_condition,
            interrupt_on_override=runner._custom_interrupt_on if mode is PermissionMode.ASK else None,
            backend_selection=eff_sel, mcp=runner.mcp, settings=runner.settings, thread_id=tid,
        )
    except BaseException:
        if built_new_chat and chat is not old_chat:
            _close_model_quiet(chat)
        raise
    runner.prepared = next_prepared
    runner._bind_backend_secrets()
    runner._chat_model = chat
    if chat is not old_chat:
        runner._owns_chat_model = built_new_chat if owns_model is None else owns_model
        if old_owned:
            _close_model_quiet(old_chat)
    if old_prepared is not runner.prepared:
        _close_extra_models(old_prepared)


def session_model(runner: AgentRunner, thread_id: str | None) -> BaseChatModel | None:
    if runner.settings is None or runner._chat_model is None or not hasattr(runner._chat_model, "_deep_agent_session_id"):
        return None
    if not isinstance(mid := getattr(runner._chat_model, "_deep_agent_model_id", None), str) or not mid:
        return None
    try:
        profile = runner.settings.get_profile(mid)
    except KeyError:
        return None
    if not profile.has_session_headers or dict(getattr(runner._chat_model, "default_headers", None) or {}) == profile.resolved_headers(thread_id):
        return None
    return _build_profile_model(runner, profile, effort=runner.configuration.reasoning_effort, thread_id=thread_id)


def ensure_runtime_ready(runner: AgentRunner, thread_id: str | None) -> None:
    model = session_model(runner, thread_id)
    guard_mismatch = (
        runner.prepared.permission_mode is PermissionMode.ASK
        and (bool(thread_id) and ApprovalJournal.has_thread(runner._checkpointer, thread_id)) != runner.prepared.approval_guard
    )
    if model is not None or guard_mismatch:
        try:
            runner._rebuild_prepared(model=model, thread_id=thread_id, owns_model=True if model is not None else None)
        except BaseException:
            if model is not None:
                _close_model_quiet(model)
            raise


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


def apply_restore_plan(runner: AgentRunner, plan: RestorePlan, *, thread_id: str | None = ...) -> None:  # type: ignore[assignment]
    if thread_id is ...:
        thread_id = runner._runtime.thread_id if runner._runtime is not None else None
    profile: ModelProfile | None = None
    if runner.settings is not None and plan.model_id and (plan.model_id != runner.configuration.current_model_id or plan.reasoning_effort != runner.configuration.reasoning_effort):
        profile = runner.settings.get_profile(plan.model_id)
        model = _build_profile_model(runner, profile, effort=plan.reasoning_effort, thread_id=thread_id)
    else:
        model = session_model(runner, thread_id)
    guard_needed = plan.permission_mode is PermissionMode.ASK and bool(thread_id) and ApprovalJournal.has_thread(runner._checkpointer, thread_id)
    if model is not None or plan.permission_mode is not runner.configuration.permission_mode or plan.permission_mode is not runner.prepared.permission_mode or guard_needed != runner.prepared.approval_guard:
        try:
            runner._rebuild_prepared(model=model, permission_mode=plan.permission_mode, thread_id=thread_id, owns_model=True if model is not None else None)
        except BaseException:
            if model is not None:
                _close_model_quiet(model)
            raise
    if profile is not None:
        runner.configuration.current_model_id = profile.id
    runner.configuration.reasoning_effort = plan.reasoning_effort
    runner.configuration.permission_mode = runner.prepared.permission_mode or plan.permission_mode


def load_and_commit_switch(runner: AgentRunner, info: SessionInfo, lease: SessionLeaseLike | None) -> SessionSnapshot:
    assert runner._runtime is not None
    cfg = runner.configuration
    prev = (runner._chat_model, bool(getattr(runner, "_owns_chat_model", False)), cfg.current_model_id, cfg.permission_mode, cfg.pending_model_id, cfg.pending_permission_mode, cfg.reasoning_effort, cfg.pending_reasoning_effort)
    plan = runner._runtime.restore_plan(info, execution_mode=runner.prepared.execution_mode, auto_available=runner.auto_available())
    try:
        if (snapshot := runner.load_session(info.id)) is None:
            raise KeyError(f"Unknown session: {info.id}")
        apply_restore_plan(runner, plan, thread_id=info.id)
        recovery = runner._runtime.recovery_context(info, has_checkpoint=runner._runtime.thread_has_checkpoint(info.id), interrupt_active=snapshot.interrupt_kind is not None)
        runner.session_store.touch(info.id, model_id=cfg.current_model_id, permission_mode=cfg.permission_mode.value, reasoning_effort=cfg.reasoning_effort)
        refreshed = runner._runtime.get(info.id)
    except Exception:
        try:
            old_m, old_owned, old_id, old_mode, old_pm, old_pp, old_eff, old_peff = prev
            runner._rebuild_prepared(model=old_m, permission_mode=old_mode, owns_model=old_owned)
            with cfg.lock:
                cfg.current_model_id, cfg.permission_mode, cfg.pending_model_id, cfg.pending_permission_mode, cfg.reasoning_effort, cfg.pending_reasoning_effort = old_id, old_mode, old_pm, old_pp, old_eff, old_peff
        finally:
            if lease is not None:
                lease.release()
        raise
    if refreshed is not None:
        snapshot.info = refreshed
    runner._runtime.adopt(snapshot.info.id, lease) if lease is not None else runner._runtime.bind(snapshot.info.id)
    runner.secret_store.prune_retired()
    runner._context_usage_invalidated = False
    cfg.pending_reasoning_effort, cfg.pending_model_id, cfg.pending_permission_mode = info.pending_reasoning_effort, info.pending_model_id, parse_permission_mode(info.pending_permission_mode or "")
    if cfg.pending_model_id and runner.settings is not None:
        try:
            runner.settings.get_profile(cfg.pending_model_id)
        except KeyError:
            snapshot.notices.append(f"Pending model {cfg.pending_model_id} is unavailable; switch cancelled.")
            cfg.pending_model_id = cfg.pending_reasoning_effort = None
    if cfg.pending_permission_mode is PermissionMode.ALLOW and not allow_mode_available(runner.prepared.execution_mode):
        snapshot.notices.append("Pending allow permission is unavailable here; switch cancelled.")
        cfg.pending_permission_mode = None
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
    applied_ssh = applied_mcp = False
    activated_ssh: SSHExecutionBackend | None = None
    replaced_ssh: SSHExecutionBackend | None = None
    failed_ssh: SSHExecutionBackend | None = None
    old_owned_model: Any = None
    new_chat: BaseChatModel | None = None
    old_prepared: Any = None

    cfg = runner.configuration
    with cfg.lock:
        snap_model_id = cfg.pending_model_id
        snap_mode = cfg.pending_permission_mode
        snap_effort = cfg.pending_reasoning_effort
        snap_sandbox_mode = cfg.pending_sandbox_mode
        snap_ssh_action = cfg.pending_ssh_action
        cur_permission_mode = cfg.permission_mode
        cur_reasoning_effort = cfg.reasoning_effort
        cur_model_id = cfg.current_model_id
        mcp_dirty = runner.mcp is not None and runner.mcp.toolset_dirty()
        if all(v is None for v in (snap_model_id, snap_mode, snap_effort, snap_sandbox_mode, snap_ssh_action)) and not mcp_dirty:
            return
        model_id, mode, effort, sandbox_mode, ssh_action = snap_model_id, snap_mode, snap_effort, snap_sandbox_mode, snap_ssh_action
        prev_prepared, prev_chat, prev_spec = runner.prepared, runner._chat_model, runner._spec
        prev_owns_chat = bool(getattr(runner, "_owns_chat_model", False))
        local_sel, local_spec_backend = runner._local_backend_selection, runner._local_spec_backend

    profile = runner.current_model()
    if model_id is not None:
        try:
            if runner.settings is None:
                raise KeyError(model_id)
            profile = runner.settings.get_profile(model_id)
            effort = effort or "default"
        except KeyError:
            failures.append(f"Pending model {model_id} is unavailable")
            model_id = effort = None
    if effort is not None and effort != "default" and (profile is None or effort not in profile.reasoning_efforts):
        failures.append(f"Pending reasoning effort {effort} is unavailable; using default")
        effort = "default"

    next_exec, next_sel, next_spec_backend = prev_prepared.execution_mode, prev_prepared.backend_selection, prev_spec.backend
    if ssh_action is not None:
        kind, payload = ssh_action
        if kind == "activate":
            next_exec, next_spec_backend = ExecutionMode.REMOTE_SSH, payload
            next_sel = BackendSelection(payload, ExecutionMode.REMOTE_SSH, warning=f"Remote SSH ({payload.profile.alias}): no local Bubblewrap sandbox isolation; commands run with remote SSH user permissions.")
            if (mode or cur_permission_mode) is PermissionMode.ALLOW:
                mode = PermissionMode.ASK
                ssh_notices.append(f"Permission downgraded from allow to ask on SSH connect ({payload.profile.alias}); remote SSH has no local bwrap sandbox.")
        elif kind == "deactivate":
            next_sel, next_spec_backend = local_sel, local_spec_backend
            next_exec = next_sel.mode if next_sel is not None else ExecutionMode.CUSTOM

    if mode is PermissionMode.ALLOW and not allow_mode_available(next_exec):
        failures.append(allow_mode_unavailable_reason(next_exec))
        mode = None
    if mode is PermissionMode.AUTO and not permission_available(PermissionMode.AUTO, execution_mode=next_exec, has_deepseek_key=bool(prev_spec.deepseek_api_key)):
        failures.append(AUTO_FALLBACK_REASON)
        mode = PermissionMode.ASK

    target_mode, target_effort = mode or cur_permission_mode, effort if effort is not None else cur_reasoning_effort
    need_rebuild = any((model_id is not None, mode is not None, effort is not None, mcp_dirty, ssh_action is not None))
    rebuild_ok = False
    built_new_model = False
    next_prepared = None
    next_spec = prev_spec
    if need_rebuild:
        try:
            if profile is not None and (model_id is not None or effort is not None):
                new_chat = _build_profile_model(runner, profile, effort=target_effort, thread_id=runner.thread_id)
                built_new_model = True
            else:
                new_chat = prev_chat
            if ssh_action is not None:
                next_spec = replace(prev_spec, backend=next_spec_backend)
                runner._spec = next_spec
            runner._rebuild_prepared(
                model=new_chat, permission_mode=target_mode,
                backend_selection=next_sel, owns_model=True if built_new_model else None,
            )
            next_prepared = runner.prepared
            rebuild_ok = True
        except Exception as exc:  # noqa: BLE001
            runner._spec = prev_spec
            runner.prepared = prev_prepared
            runner._chat_model = prev_chat
            runner._owns_chat_model = prev_owns_chat
            if built_new_model and new_chat is not prev_chat:
                _close_model_quiet(new_chat)
            if ssh_action is not None and ssh_action[0] == "activate":
                failed_ssh = ssh_action[1]
            failures.append(str(exc))
            model_id = mode = effort = None

    with cfg.lock:
        if rebuild_ok and next_prepared is not None:
            applied_mcp = mcp_dirty
            old_prepared = runner.prepared
            runner._spec = next_spec
            runner.prepared = next_prepared
            runner._bind_backend_secrets()
            runner._chat_model = new_chat
            if built_new_model and new_chat is not prev_chat:
                runner._owns_chat_model = True
                if prev_owns_chat:
                    old_owned_model = prev_chat
            if ssh_action is not None:
                applied_ssh = True
                if ssh_action[0] == "activate":
                    activated_ssh = ssh_action[1]
                    replaced_ssh = runner.ssh.commit_active_backend(activated_ssh, session_id=runner.thread_id)
                    cfg.sandbox_mode = activated_ssh.scope
                elif ssh_action[0] == "deactivate":
                    cfg.sandbox_mode = runner._sandbox_config.mode if runner._sandbox_config is not None else runner._configured_sandbox_mode
            if model_id is not None and profile is not None:
                runner._context_usage_invalidated = True
                cfg.current_model_id = profile.id
            if mode is not None:
                cfg.permission_mode = mode
            if effort is not None:
                cfg.reasoning_effort = effort
            committed_model_id = cfg.current_model_id
        else:
            committed_model_id = cur_model_id

        if cfg.pending_model_id == snap_model_id:
            cfg.pending_model_id = None
        if cfg.pending_permission_mode == snap_mode:
            cfg.pending_permission_mode = None
        if cfg.pending_reasoning_effort == snap_effort:
            cfg.pending_reasoning_effort = None
        if cfg.pending_sandbox_mode == snap_sandbox_mode:
            cfg.pending_sandbox_mode = None
        if cfg.pending_ssh_action is snap_ssh_action:
            cfg.pending_ssh_action = None

    if rebuild_ok:
        if old_prepared is not None and old_prepared is not runner.prepared:
            _close_extra_models(old_prepared)
        if old_owned_model is not None:
            _close_model_quiet(old_owned_model)
        if ssh_action is not None:
            if ssh_action[0] == "deactivate":
                try:
                    ssh_cleanup = runner.ssh.disconnect(stop_services=bool(ssh_action[1]))
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"SSH disconnect cleanup error: {exc}")
            try:
                runner._environment.invalidate(runner.thread_id)
            except Exception as exc:  # noqa: BLE001
                failures.append(f"Environment cache invalidation failed: {exc}")
        if runner.session_store is not None:
            try:
                runner.session_store.touch(runner.thread_id, model_id=committed_model_id, permission_mode=target_mode.value, reasoning_effort=target_effort)
            except Exception as exc:  # noqa: BLE001
                failures.append(f"Session metadata update failed: {exc}")

    if sandbox_mode is not None:
        try:
            runner._apply_sandbox_mode(sandbox_mode)
            applied_sandbox = sandbox_mode
            with cfg.lock:
                cfg.sandbox_mode = applied_sandbox
        except Exception as exc:  # noqa: BLE001
            failures.append(str(exc))
    try:
        runner._save_pending_config()
    except Exception as exc:  # noqa: BLE001
        failures.append(f"Failed to clear pending session config: {exc}")

    forwards: dict[int, int] = {}
    if activated_ssh is not None and activated_ssh._restore_forwards_on_activate:
        forwards = (
            replaced_ssh.connection.list_forwards()
            if (replaced_ssh is not None and replaced_ssh.profile.alias == activated_ssh.profile.alias and replaced_ssh.connection.closed is not True)
            else dict(activated_ssh._saved_forwards_for_restore)
        )
        activated_ssh._restore_forwards_on_activate, activated_ssh._saved_forwards_for_restore = False, {}
    for stale in (replaced_ssh, failed_ssh):
        if stale is not None:
            try:
                stale.close(stop_services=False)
            except Exception:  # noqa: BLE001
                pass
    if activated_ssh is not None and forwards:
        restored: list[str] = []
        for lp, rp in forwards.items():
            try:
                activated_ssh.connection.forward_port(lp, rp)
                restored.append(f"127.0.0.1:{lp}→:{rp}")
            except Exception as exc:  # noqa: BLE001
                failures.append(f"Failed to restore SSH port forward 127.0.0.1:{lp}→:{rp}: {exc}")
        if restored:
            ssh_notices.append(f"Restored SSH port forward(s): {', '.join(restored)}")
    for failure in failures:
        _emit(handler or runner.on_event, RunEvent(type="runtime_config_failed", content=failure, is_error=True))
    if any((model_id is not None, mode is not None, effort is not None, applied_sandbox is not None, applied_mcp, applied_ssh)):
        _emit(handler or runner.on_event, RunEvent(type="runtime_config_applied", result={
            "model_id": runner.configuration.current_model_id, "permission_mode": runner.configuration.permission_mode.value,
            "reasoning_effort": runner.configuration.reasoning_effort, "reasoning_changed": effort is not None,
            "model_changed": model_id is not None, "permission_changed": mode is not None,
            "sandbox_mode": runner.configuration.sandbox_mode, "sandbox_changed": applied_sandbox is not None,
            "mcp_changed": applied_mcp, "ssh_changed": applied_ssh, "ssh_active": runner.is_ssh_active(),
            "ssh_status": runner.ssh_status(), "ssh_notices": ssh_notices, "ssh_cleanup": ssh_cleanup,
        }))
