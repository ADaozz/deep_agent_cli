"""Apply runner events and results to the CLI interaction state."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable
from typing import Any

from agent.cli.completion import model_display_name
from agent.runtime.contracts import RunEvent, RunResult
from agent.sessions.summary import SessionSummaryRequest


if TYPE_CHECKING:
    from agent.runtime.runner import AgentRunner
    from prompt_toolkit.buffer import Buffer
    from agent.cli.state import CliState
    from agent.cli.view_state import DialogState, RunPresentation
    from agent.cli.working_messages import WorkingMessageRotation


class RunEventsController:
    def __init__(
        self, *,
        request_summary: Callable[[SessionSummaryRequest], None],
        _allow_confirm_open: Callable[..., Any],
        _announce_mcp_switch: Callable[..., Any],
        _note_interrupt_behind_allow_confirm: Callable[..., Any],
        _reopen_pending_interaction: Callable[..., Any],
        _show_allow_confirm_status: Callable[..., Any],
        _start_queued_run: Callable[..., Any],
        _working_messages: Callable[[], WorkingMessageRotation],
        buffer: Buffer,
        dialogs: DialogState,
        run_view: RunPresentation,
        runner: AgentRunner,
        set_status: Callable[..., None],
        state: CliState,
        invalidate: Callable[[], None],
        on_execution_finished: Callable[[str], None] | None = None,
    ) -> None:
        self.request_summary = request_summary
        self._allow_confirm_open = _allow_confirm_open
        self._announce_mcp_switch = _announce_mcp_switch
        self._note_interrupt_behind_allow_confirm = _note_interrupt_behind_allow_confirm
        self._reopen_pending_interaction = _reopen_pending_interaction
        self._show_allow_confirm_status = _show_allow_confirm_status
        self._start_queued_run = _start_queued_run
        self._working_messages = _working_messages
        self.buffer = buffer
        self.dialogs = dialogs
        self.run_view = run_view
        self.runner = runner
        self.set_status = set_status
        self.state = state
        self.invalidate = invalidate
        self._on_execution_finished = on_execution_finished


    def _apply_event(self, event: RunEvent, *, announce: bool = True) -> None:
        if event.type == "session_summary_requested" and isinstance(event.result, SessionSummaryRequest):
            self.request_summary(event.result)
            return
        previous_status = self.state.status
        self.state.apply(event)
        if self.state.status != previous_status:
            if event.type == "steering_queued":
                notice = self.state.status
                self.state.status = previous_status
                self.set_status(notice)
            elif self._allow_confirm_open() and event.type == "interaction_requested":
                self._show_allow_confirm_status()
            else:
                self.set_status(self.state.status, transient=False)
        if event.type in {"run_started", "run_cancelling"} or not self.state.running:
            self._working_messages().reset()
        if event.type == "runtime_config_applied" and isinstance(event.result, dict):
            changes = []
            if event.result.get("model_changed"):
                self.state.usage.clear()
                model = self.runner.current_model()
                changes.append(f"Model: {model_display_name(model) if model else event.result['model_id']} · {event.result['reasoning_effort']}")
            elif event.result.get("reasoning_changed"):
                model = self.runner.current_model()
                changes.append(f"Model: {model_display_name(model) if model else event.result['model_id']} · {event.result['reasoning_effort']}")
            if event.result.get("permission_changed"):
                changes.append(f"permission: {event.result['permission_mode']}")
            if event.result.get("sandbox_changed"):
                changes.append(f"sandbox: {event.result['sandbox_mode']}")
            if event.result.get("mcp_changed"):
                self._announce_mcp_switch()
            if event.result.get("ssh_changed") and announce:
                status = event.result.get("ssh_status") or {}
                if event.result.get("ssh_active"):
                    self.state.add_system(
                        f"SSH active: {status.get('alias')} ({status.get('target')}) at {status.get('remote_dir')}"
                    )
                else:
                    self.state.add_system("SSH disconnected; execution returned to local workspace.")
                for note in event.result.get("ssh_notices") or ():
                    self.state.add_system(str(note))
            if announce:
                if event.result.get("model_changed") or event.result.get("reasoning_changed"):
                    self.set_status("; ".join(changes))
                if event.result.get("permission_changed"):
                    self.state.add_system(f"permission: {event.result['permission_mode']}")
                if event.result.get("sandbox_changed"):
                    self.state.add_system(f"sandbox: {event.result['sandbox_mode']}")
        elif event.type == "runtime_config_failed":
            self.state.add_system(f"Pending runtime config failed: {event.content}", error=True)
        elif event.type == "tool_output_delta" and event.stream == "execution_finished" and isinstance(event.result, dict):
            if self._on_execution_finished is not None:
                self._on_execution_finished(str(event.result.get("execution_id") or ""))
        elif (event.type == "subagent_finished" and isinstance(event.result, dict)
              and not self.state.running
              and (self.run_view.task is None or self.run_view.task.done())):
            # The main agent is idle: wake it with the background result. A
            # pending approval or dialog keeps the result queued instead.
            self._start_queued_run()
        self.invalidate()

    def _handle_result(self, result: RunResult) -> None:
        send_queued = self.run_view.send_queue_after_cancel
        self.run_view.send_queue_after_cancel = False
        if result.status == "cancelled":
            self.state.running = False
            if result.error:
                self.state.add_system(result.error, error=True)
                self.set_status("Cancel cleanup not confirmed", transient=False)
            elif self.state.status != "Cancelled":
                self.set_status("Cancelled", transient=False)
        if result.status == "paused":
            self.state.running = False
            self.state.add_system("Paused at a checkpoint. Submit /pause again is unnecessary; press Enter to resume.")
        if result.status in {"waiting_confirmation", "waiting_human", "paused"}:
            if self._allow_confirm_open():
                self._note_interrupt_behind_allow_confirm(result.status)
            elif self.dialogs.current is not None or (
                result.status == "waiting_confirmation" and (self.buffer.text or self.state.attachments)
            ):
                # An asynchronous interrupt must not silently hijack an open picker/dialog
                # (or an active editor/attachment draft for tool approvals).
                self.state.running = False
                label = {
                    "waiting_confirmation": "Approval",
                    "waiting_human": "Input",
                    "paused": "Pause",
                }[result.status]
                self.set_status(f"{label} still pending · F2 to decide", transient=False)
            else:
                self._reopen_pending_interaction()
        elif self.dialogs.deferred is not None:
            self.dialogs.current = self.dialogs.deferred
            self.dialogs.deferred = None
            self._show_allow_confirm_status()
        elif result.status == "completed" or (result.status == "cancelled" and send_queued and not result.error):
            # Input can arrive after the worker's final queue check, while
            # the UI still considers that worker to be running.
            self._start_queued_run()
        self.invalidate()
