"""CLI permission and sandbox access selection workflow built on ModalHost."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from agent.cli.modal_host import ModalResult
from agent.execution.policy import parse_sandbox_mode
from agent.runtime.contracts import InterruptKind, RunEvent, UnknownInterruptError
from agent.runtime.permissions import (
    AUTO_FALLBACK_REASON,
    PERMISSION_ALLOW_SSH_WARNING,
    PERMISSION_ALLOW_WARNING,
    PermissionMode,
    allow_mode_available,
    allow_mode_unavailable_reason,
    parse_permission_mode,
    permission_mode_option_label,
)

if TYPE_CHECKING:
    from agent.cli.interaction_flow import InteractionFlow
    from agent.cli.modal_host import ModalHost
    from agent.cli.run_events_controller import RunEventsController
    from agent.cli.session_controller import SessionController
    from agent.cli.state import CliState
    from agent.runtime.runner import AgentRunner


class AccessSelection:
    def __init__(
        self,
        *,
        dialogs: ModalHost,
        interaction_flow: Callable[[], InteractionFlow],
        run_events: Callable[[], RunEventsController],
        runner: AgentRunner,
        sessions: Callable[[], SessionController],
        set_status: Callable[..., None],
        state: CliState,
        invalidate: Callable[[], None],
    ) -> None:
        self.dialogs = dialogs
        self.interaction_flow = interaction_flow
        self.run_events = run_events
        self.runner = runner
        self.sessions = sessions
        self.set_status = set_status
        self.state = state
        self.invalidate = invalidate

    def _apply_idle_events(self, interrupt: Any) -> bool:
        if self.state.running or interrupt is not None:
            return False
        events: list[RunEvent] = []
        if not self.runner.apply_pending_config_if_idle(events.append):
            return False
        for event in events:
            self.run_events()._apply_event(event, announce=False)
        return any(event.type == "runtime_config_failed" for event in events)

    def _request_permission_mode(self, mode: PermissionMode) -> None:
        before = self.runner.permission_mode()
        self.runner.request_permission_change(mode)
        interrupt = self.runner.current_interrupt()
        if self._apply_idle_events(interrupt):
            self.set_status(f"Permission switch failed; permission remains {self.runner.permission_mode().value}.")
            return
        notice = (
            f"Permission: {self.runner.permission_mode().value}."
            if self.runner.pending_permission_mode() is None
            else f"Permission switch queued: {before.value} → {mode.value}. Current work uses {before.value}."
        )
        if interrupt is not None and interrupt.kind is InterruptKind.WAITING_CONFIRMATION:
            notice += " Existing approval remains under ask; press F2 to approve or reject."
        self.state.add_system(notice)
        self.set_status(notice)

    def _request_sandbox_mode(self, mode: str) -> None:
        before = self.runner.sandbox_mode()
        try:
            self.runner.request_sandbox_mode(mode)
        except ValueError as exc:
            self.state.add_system(str(exc), error=True)
            return
        if self._apply_idle_events(self.runner.current_interrupt()):
            self.set_status(f"Sandbox switch failed; filesystem mode remains {self.runner.sandbox_mode()}.")
            return
        notice = (
            f"Sandbox filesystem: {self.runner.sandbox_mode()}."
            if self.runner.pending_sandbox_mode() is None
            else f"Sandbox switch queued: {before} → {mode}. Current work uses {before}."
        )
        self.state.add_system(notice)
        self.set_status(notice)

    def _allow_available(self) -> bool:
        return allow_mode_available(self.runner.prepared.execution_mode)

    def _apply_permission_choice(self, mode: PermissionMode) -> None:
        if mode is PermissionMode.AUTO and not self.runner.auto_available():
            self._request_permission_mode(PermissionMode.ASK)
            self.set_status(AUTO_FALLBACK_REASON)
            return
        if mode is PermissionMode.ALLOW and not self._allow_available():
            self.state.add_system(allow_mode_unavailable_reason(self.runner.prepared.execution_mode), error=True)
            return
        if (
            mode is PermissionMode.ALLOW
            and self.runner.permission_mode() is not PermissionMode.ALLOW
            and self.runner.pending_permission_mode() is not PermissionMode.ALLOW
        ):
            self._begin_allow_permission_confirm()
            return
        try:
            self._request_permission_mode(mode)
        except (RuntimeError, ValueError) as exc:
            self.state.add_system(str(exc), error=True)

    async def select_permission(self, arg: str = "") -> None:
        if self.sessions().waiting:
            self.set_status(self.sessions().wait_status(), transient=False)
            return
        if self.dialogs.current is not None:
            self.set_status("Finish the current interaction before changing permission mode")
            return
        if raw := arg.strip():
            mode = parse_permission_mode(raw)
            if mode is None:
                hint = "ask, auto or allow" if self.runner.auto_available() else ("ask or allow" if self._allow_available() else "ask")
                self.state.add_system(f"Unknown permission mode. Use /permission {hint}", error=True)
                return
            self._apply_permission_choice(mode)
            return
        if self.state.running:
            self.set_status("Use /permission ask|auto|allow while a run is active")
            return
        current = self.runner.permission_mode()
        modes = [PermissionMode.ASK]
        if self.runner.auto_available():
            modes.append(PermissionMode.AUTO)
        if self._allow_available():
            modes.append(PermissionMode.ALLOW)
        if len(modes) == 1:
            self.state.add_system("Permission mode is locked to ask because ALLOW requires SANDBOXED execution.")
            self.set_status("Permission: ask")
            return
        options = [
            {"value": m.value, "label": permission_mode_option_label(m, current=current is m)}
            for m in modes
        ]

        def _on_finish(_ctrl: Any, res: ModalResult[Any]) -> None:
            if not res.submitted:
                self.set_status("Permission change cancelled")
                return
            chosen = parse_permission_mode(str(res.value or ""))
            if chosen is None:
                self.state.add_system("No permission mode selected", error=True)
                return
            self._apply_permission_choice(chosen)

        self.dialogs.show_select(
            "Permission mode", options,
            kind="permission", field_id="mode", label="Mode",
            question="Choose how tools are approved before they run",
            initial=modes.index(current) if current in modes else 0,
            on_finish=_on_finish,
        )

    def _show_sandbox_mounts(self) -> None:
        from agent.execution.layout import render_launch_manifest

        if self.runner.is_ssh_active():
            status = self.runner.ssh_status()
            self.state.add_command_panel(
                "/sandbox mounts",
                f"Remote SSH target: {status.get('alias')} ({status.get('target')})\n"
                f"Remote dir: {status.get('remote_dir')} · scope={status.get('scope')}\n"
                "Local Bubblewrap bind mounts do not apply in remote SSH mode.",
            )
            self.invalidate()
            return
        backend = getattr(self.runner.prepared, "backend", None)
        config = getattr(getattr(backend, "executor", None), "config", None) or self.runner._sandbox_config
        if config is None:
            self.state.add_system("Sandbox mount policy is not available for this backend.", error=True)
            return
        self.state.add_command_panel("/sandbox mounts", render_launch_manifest(
            config, skills_dir=getattr(backend, "skills_dir", None),
            pending_mode=self.runner.pending_sandbox_mode(),
        ))
        self.invalidate()

    async def select_sandbox(self, arg: str = "") -> None:
        if self.sessions().waiting:
            self.set_status(self.sessions().wait_status(), transient=False)
            return
        if self.dialogs.current is not None:
            self.set_status("Finish the current interaction before changing sandbox mode")
            return
        raw = arg.strip()
        if raw == "mounts":
            self._show_sandbox_mounts()
            return
        if raw:
            mode = parse_sandbox_mode(raw)
            if mode is None:
                self.state.add_system("Unknown sandbox mode. Use /sandbox restricted, /sandbox full-access, or /sandbox mounts", error=True)
                return
            self._request_sandbox_mode(mode)
            return
        if self.state.running:
            self.set_status("Use /sandbox restricted|full-access while a run is active")
            return
        current = self.runner.sandbox_mode()
        options = [
            {
                "value": "restricted",
                "label": "restricted · workspace, skills, and declared mounts; system directories stay read-only"
                + (" · current" if current == "restricted" else ""),
            },
            {
                "value": "full-access",
                "label": "full-access · write the real filesystem except the agent install and configuration (HIGH RISK)"
                + (" · current" if current == "full-access" else ""),
            },
        ]

        def _on_finish(_ctrl: Any, res: ModalResult[Any]) -> None:
            if not res.submitted:
                self.set_status("Sandbox change cancelled")
                return
            chosen = parse_sandbox_mode(str(res.value or ""))
            if chosen is None:
                self.state.add_system("No sandbox mode selected", error=True)
                return
            self._request_sandbox_mode(chosen)

        self.dialogs.show_select(
            "Sandbox filesystem", options,
            kind="sandbox", field_id="mode", label="Mode",
            question="Choose which files execute and file tools can change.",
            initial=0 if current == "restricted" else 1,
            on_finish=_on_finish,
        )

    def _begin_allow_permission_confirm(self) -> None:
        warning = PERMISSION_ALLOW_SSH_WARNING if self.runner.is_ssh_active() else PERMISSION_ALLOW_WARNING

        def _on_finish(_ctrl: Any, res: ModalResult[str]) -> None:
            if not res.submitted:
                if self.interaction_flow()._reopen_pending_interaction(notify_missing=False):
                    self.state.add_system("ALLOW mode cancelled")
                else:
                    self.set_status("ALLOW mode cancelled")
                return
            if (res.value or "") != "ALLOW":
                self.state.add_system('ALLOW not enabled. Type ALLOW exactly to confirm, or use /permission ask.', error=True)
                if not self.interaction_flow()._reopen_pending_interaction(notify_missing=False):
                    self.set_status("Permission: ask")
                return
            try:
                self._request_permission_mode(PermissionMode.ALLOW)
            except (RuntimeError, ValueError) as exc:
                self.state.add_system(str(exc), error=True)
            self.interaction_flow()._reopen_pending_interaction(notify_missing=False)

        self.dialogs.show_prompt(
            "Enable ALLOW? (HIGH RISK)",
            kind="permission_confirm", field_id="confirm", label="Type ALLOW to confirm",
            question=warning, on_finish=_on_finish, on_resume=self._show_allow_confirm_status,
        )
        self._show_allow_confirm_status()

    def _allow_confirm_open(self) -> bool:
        return self.dialogs.current is not None and self.dialogs.current.kind == "permission_confirm"

    def _current_interrupt_or_none(self) -> Any:
        try:
            return self.runner.current_interrupt()
        except UnknownInterruptError:
            return None

    def _show_allow_confirm_status(self) -> None:
        interrupt = self._current_interrupt_or_none()
        kind = interrupt.kind if interrupt is not None else None
        suffix = {
            InterruptKind.WAITING_CONFIRMATION: " · approval pending · F2",
            InterruptKind.WAITING_HUMAN: " · question pending · F2",
            InterruptKind.PAUSED: " · pause pending · F2",
        }.get(kind, "")
        self.set_status(f"Type ALLOW to confirm · Esc cancel{suffix}", transient=False, panel_hint=kind is None)

    def _note_interrupt_behind_allow_confirm(self, status: str) -> None:
        prefix = {
            "waiting_confirmation": "Tool approval is waiting.",
            "waiting_human": "A question is waiting.",
        }.get(status, "A pause is waiting.")
        self.state.add_system(f"{prefix} This ALLOW prompt stays open; F2 opens {'the approval' if status == 'waiting_confirmation' else 'it'} and Esc returns here.")
        self._show_allow_confirm_status()
