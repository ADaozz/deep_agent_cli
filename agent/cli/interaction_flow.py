"""CLI runtime interrupt flow (approval, human input, pause, runtime_auth) over ModalHost."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, Callable

from agent.cli.interactions import InteractionController
from agent.cli.pasted_content import PastedContentDraft
from agent.cli.skills import SkillDraft
from agent.runtime.contracts import InterruptKind, UnknownInterruptError

if TYPE_CHECKING:
    from prompt_toolkit.buffer import Buffer
    from agent.cli.access_selection import AccessSelection
    from agent.cli.modal_host import ModalHost
    from agent.cli.run_dispatch import RunDispatch
    from agent.cli.state import CliState
    from agent.cli.view_state import InputDrafts
    from agent.runtime.runner import AgentRunner


class InteractionFlow:
    """Coordinates runtime interrupts and delegates all other modals to ModalHost."""

    def __init__(
        self,
        *,
        _on_event_thread: Callable[..., Any],
        access_selection: Callable[[], AccessSelection],
        buffer: Buffer,
        dialogs: ModalHost,
        drafts: InputDrafts,
        run_dispatch: Callable[[], RunDispatch],
        runner: AgentRunner,
        set_status: Callable[..., None],
        state: CliState,
        invalidate: Callable[[], None],
        clear_secret_buffer: Callable[[], None] | None = None,
    ) -> None:
        self._on_event_thread = _on_event_thread
        self.access_selection = access_selection
        self.buffer = buffer
        self.dialogs = dialogs
        self.drafts = drafts
        self.run_dispatch = run_dispatch
        self.runner = runner
        self.set_status = set_status
        self.state = state
        self.invalidate = invalidate
        self._clear_secret_buffer = clear_secret_buffer or (lambda: None)

    def _finish_interaction(self, *, cancelled: bool = False) -> None:
        interaction = self.dialogs.current
        if interaction is None:
            return
        if self.dialogs.has_handler():
            self.dialogs.finish(cancelled=cancelled)
            return
        if interaction.source == "runtime_auth":
            callback = interaction.auth_callback
            secret = None if cancelled else interaction.runtime_auth_secret()
            interaction.clear_secrets()
            self._clear_secret_buffer()
            self.dialogs.current = None
            if callable(callback):
                callback(secret)
            self.set_status("Authentication cancelled" if cancelled else "Authentication submitted")
            self.invalidate()
            return
        if interaction.kind == "approval":
            self._restore_approval_draft()
        if cancelled and interaction.kind in {"pause", "approval", "human"}:
            if interaction.kind == "human":
                self._restore_approval_draft()
            interaction.clear_secrets()
            self._clear_secret_buffer()
            self._dismiss_pending_interrupt(interaction.kind)
            return
        if cancelled:
            self.dialogs.dismiss()
            return
        if interaction.kind == "pause":
            if interaction.values.get("continue") == "continue":
                self.dialogs.current = None
                self.run_dispatch()._start_run("", resume_call=partial(
                    self.runner.continue_run, on_event=self._on_event_thread,
                ))
            else:
                self._dismiss_pending_interrupt("pause")
            return
        if interaction.kind == "approval":
            ids = [item for item in interaction.tool_call_ids if item]
            approved = str(interaction.values.get("approved") or "") == "approve"
            self.dialogs.current = None
            if len(ids) == 1:
                fn = self.runner.approve_tool if approved else self.runner.reject_tool
                resume_call = partial(fn, ids[0], on_event=self._on_event_thread)
            else:
                resume_call = partial(
                    self.runner._decide_listed_tools, ids, approved=approved,
                    on_event=self._on_event_thread,
                )
            self.run_dispatch()._start_run("", resume_call=resume_call)
            return
        # Agent human_input: shared security confirmation flow.
        status = interaction.prepare_secret_submission(self.runner.secrets.find_conflicts)
        if status == "declined":
            self._restore_approval_draft()
            interaction.clear_secrets()
            self._clear_secret_buffer()
            self._dismiss_pending_interrupt("human")
            return
        if status == "needs_overwrite":
            self.set_status("Credential exists · confirm overwrite", transient=False)
            self.invalidate()
            return
        values = interaction.plain_values()
        secret_subs = interaction.secret_submissions()
        overwrite = interaction.is_overwrite_authorized()
        interaction.clear_secrets()
        self._clear_secret_buffer()
        self.dialogs.current = None
        self._restore_approval_draft()
        kwargs: dict[str, Any] = {"on_event": self._on_event_thread}
        if secret_subs:
            kwargs["secrets"] = secret_subs
            kwargs["overwrite_secrets"] = overwrite
        self.run_dispatch()._start_run("", resume_call=partial(self.runner.submit_human_input, values, **kwargs))

    def _restore_approval_draft(self) -> None:
        if self.dialogs.approval_draft is None:
            return
        document, pasted, skill = self.dialogs.approval_draft
        self.dialogs.approval_draft = None
        self.drafts.pasted = pasted
        self.drafts.skill = skill
        self.buffer.set_document(document)

    def _dismiss_pending_interrupt(self, kind: str) -> None:
        self.dialogs.current = None
        self.state.running = False
        if self.dialogs.current is not None:
            if self.dialogs.current.kind == "permission_confirm":
                self.access_selection()._show_allow_confirm_status()
            self.invalidate()
            return
        label = {"approval": "Approval", "human": "Input", "pause": "Pause"}.get(kind, "Input")
        self.set_status(f"{label} still pending · F2 to decide", transient=False)

    def _reopen_pending_interaction_preserving_allow(self) -> bool:
        """F2: show the pending interrupt, returning to an open ALLOW prompt on Esc."""
        preserve = self.access_selection()._allow_confirm_open()
        return self._reopen_pending_interaction(push_over_current=preserve)

    def _approval_execution_scope(self) -> str:
        mode = self.runner.prepared.execution_mode.value.lower()
        return f"Sandbox ({self.runner.sandbox_mode()})" if mode == "sandboxed" else "Custom backend"

    def _approval_mcp_tool_lookup(self) -> Callable[[str], tuple[str, str] | None] | None:
        manager = getattr(self.runner, "mcp", None)
        if manager is None or not hasattr(manager, "list_servers"):
            return None
        mapping: dict[str, tuple[str, str]] = {}
        try:
            for server_state in manager.list_servers():
                for tool in getattr(server_state, "tools", ()) or ():
                    tool_name = str(getattr(tool, "name", "") or "")
                    srv = str(getattr(tool, "mcp_server_name", "") or "")
                    rem = str(getattr(tool, "mcp_remote_name", "") or "")
                    if tool_name and (srv or rem):
                        mapping[tool_name] = (srv, rem)
        except Exception:  # noqa: BLE001
            return None
        return mapping.get if mapping else None

    def _trusted_secret_consumers(self, payload: dict[str, Any]) -> dict[str, tuple[str, ...]]:
        manager = getattr(self.runner, "mcp", None)
        if manager is None or not hasattr(manager, "list_servers"):
            return {}
        from agent.mcp.adapter import mcp_secret_names

        try:
            servers = list(manager.list_servers())
        except Exception:  # noqa: BLE001
            return {}
        by_secret: dict[str, list[str]] = {}
        for server_state in servers:
            cfg = getattr(server_state, "config", None)
            if cfg is None:
                continue
            for cred_name in mcp_secret_names(cfg):
                by_secret.setdefault(cred_name, [])
                if cfg.name not in by_secret[cred_name]:
                    by_secret[cred_name].append(cfg.name)
        matched: dict[str, tuple[str, ...]] = {}
        for item in payload.get("fields") or []:
            if isinstance(item, dict) and item.get("type") == "secret" and str(item.get("secret_scope") or "").strip().lower() == "host":
                name = str(item.get("secret_name") or "").strip()
                if name and name in by_secret:
                    matched[name] = tuple(by_secret[name])
        return matched

    def _save_editor_draft_if_present(self) -> None:
        if self.dialogs.current is not None or self.dialogs.deferred is not None or self.dialogs.approval_draft is not None:
            return
        if self.buffer.text or self.drafts.pasted.has_blocks or self.drafts.skill.has_blocks:
            self.dialogs.approval_draft = (self.buffer.document, self.drafts.pasted, self.drafts.skill)
            self.drafts.pasted = PastedContentDraft()
            self.drafts.skill = SkillDraft()
            self.buffer.reset()

    def dismiss_current_dialog(self, *, clear_deferred: bool = False) -> None:
        """Close active modal(s) cleanly via ModalHost (revert previews, wipe secrets, unblock auth)."""
        self.dialogs.dismiss(clear_stack=clear_deferred)

    def _reopen_pending_interaction(self, *, notify_missing: bool = True, push_over_current: bool = False) -> bool:
        try:
            interrupt = self.runner.current_interrupt()
        except UnknownInterruptError as exc:
            self.state.add_system(str(exc), error=True)
            self.set_status("Unknown interrupt")
            return False
        if interrupt is None:
            if notify_missing:
                self.state.add_system("No pending interaction")
                self.set_status("No pending interaction")
            return False
        if interrupt.kind is InterruptKind.RUNTIME_CONFIG_BOUNDARY:
            self.dismiss_current_dialog()
            self.state.add_system("Completing a pending runtime config switch before the next model call.")
            self.run_dispatch()._start_run("", resume_call=partial(
                self.runner.resume_runtime_config, on_event=self._on_event_thread,
            ))
            return True
        if interrupt.kind is InterruptKind.WAITING_CONFIRMATION:
            if not push_over_current:
                self.dismiss_current_dialog()
            if self.dialogs.current is None and self.dialogs.deferred is None and self.dialogs.approval_draft is None:
                self.dialogs.approval_draft = (self.buffer.document, self.drafts.pasted, self.drafts.skill)
                self.drafts.pasted = PastedContentDraft()
                self.drafts.skill = SkillDraft()
                self.buffer.reset()
            self.dialogs.show(
                InteractionController.approval(
                    list(interrupt.pending_tools),
                    secrets=self.runner.summary_secrets(),
                    execution_scope=self._approval_execution_scope(),
                    mcp_tool_lookup=self._approval_mcp_tool_lookup(),
                ),
                status="Waiting for input", push=push_over_current,
            )
        elif interrupt.kind is InterruptKind.WAITING_HUMAN:
            if not push_over_current:
                self.dismiss_current_dialog()
            self._save_editor_draft_if_present()
            self.dialogs.show(
                InteractionController.human(
                    interrupt.payload,
                    secret_consumers=self._trusted_secret_consumers(interrupt.payload),
                ),
                status="Waiting for input", push=push_over_current,
            )
        elif interrupt.kind is InterruptKind.PAUSED:
            if not push_over_current:
                self.dismiss_current_dialog()
            self.dialogs.show(InteractionController.pause(), status="Paused", push=push_over_current)
        else:
            self.state.add_system(f"Unsupported interrupt: {interrupt.kind}", error=True)
            return False
        return True
