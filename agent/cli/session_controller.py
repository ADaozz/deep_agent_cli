"""CLI session workflow: /new, /resume, and waiting out a session held elsewhere."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from agent.cli.lifecycle import TaskStop
from agent.cli.modal_host import ModalResult

if TYPE_CHECKING:
    from prompt_toolkit.buffer import Buffer
    from agent.cli.interaction_flow import InteractionFlow
    from agent.cli.lifecycle import AppLifecycle
    from agent.cli.modal_host import ModalHost
    from agent.cli.session_summaries import SessionSummaries
    from agent.cli.state import CliState
    from agent.runtime.runner import AgentRunner


WAIT_STATUS = "Waiting for session {} · Esc cancels"


class SessionController:
    def __init__(
        self,
        *,
        summaries: Callable[[], SessionSummaries],
        _restore_queued_to_editor: Callable[..., Any],
        _run_blocking: Callable[..., Awaitable[Any]],
        buffer: Buffer,
        dialogs: ModalHost,
        interaction_flow: Callable[[], InteractionFlow],
        lifecycle: Callable[[], AppLifecycle],
        reset_session_view: Callable[..., Any],
        runner: AgentRunner,
        set_status: Callable[..., None],
        state: CliState,
        invalidate: Callable[[], None],
    ) -> None:
        self.summaries = summaries
        self._restore_queued_to_editor = _restore_queued_to_editor
        self._run_blocking = _run_blocking
        self.buffer = buffer
        self.dialogs = dialogs
        self.interaction_flow = interaction_flow
        self.lifecycle = lifecycle
        self.reset_session_view = reset_session_view
        self.runner = runner
        self.set_status = set_status
        self.state = state
        self.invalidate = invalidate
        self.open_picker_on_start = False
        self.startup_session_id: str | None = None
        self._wait_target: str | None = None
        self._wait_cancelled = False
        self._wait_task: asyncio.Task[None] | None = None

    @property
    def waiting(self) -> bool:
        return self._wait_target is not None

    @property
    def wait_target(self) -> str | None:
        return self._wait_target

    @property
    def wait_task(self) -> asyncio.Task[None] | None:
        return self._wait_task

    def wait_status(self) -> str:
        assert self._wait_target is not None
        return WAIT_STATUS.format(self._wait_target[:8])

    async def start(self) -> None:
        if self.startup_session_id is not None:
            await self._switch_with_wait(self.startup_session_id)
        elif self.open_picker_on_start:
            await self.resume()

    def new_session(self) -> None:
        if self.state.running:
            self.set_status("Cancel the active run before starting a new session")
            return
        if self.waiting:
            self.set_status(self.wait_status(), transient=False)
            return
        self._restore_queued_to_editor(self.buffer)
        try:
            info = self.runner.new_session()
        except RuntimeError as exc:
            self.state.add_system(str(exc), error=True)
            return
        self.summaries().remember(info)
        self.reset_session_view()
        self.state.clear()
        self.state.session_id = info.id
        self.state.context_pristine = True
        self.state.attachments.clear()
        self.state.add_system(f"Started session {info.id}" if info.id else "New session")
        self.set_status("Ready", transient=False)

    async def resume(self, arg: str = "") -> None:
        if self.lifecycle().exiting or self.waiting:
            return
        if self.state.running:
            self.set_status("Cancel the active run before switching sessions")
            return
        if self.runner.session_store is None:
            self.state.add_system("/resume is unavailable: persistent session storage is not configured", error=True)
            return
        if arg.strip():
            self._restore_queued_to_editor(self.buffer)
            await self._switch_with_wait(arg.strip())
            return
        sessions = self._sessions_with_content(limit=50)
        if not sessions:
            self.state.add_system("No sessions with conversation content.", error=True)
            return
        for item in sessions:
            self.summaries().remember(item)
        options = [
            {
                "value": item.id,
                "label": item.summary or item.id,
                "right_label": item.updated_at.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
            }
            for item in sessions
        ]
        self.dialogs.show_select(
            "Resume session",
            options,
            kind="resume",
            field_id="session",
            label="Session",
            on_finish=self._on_resume_finish,
        )

    def _on_resume_finish(self, _ctrl: Any, res: ModalResult[Any]) -> None:
        if not res.submitted:
            self.set_status("Resume cancelled")
            return
        session_id = str(res.value or "")
        if not session_id:
            self.state.add_system("No session selected", error=True)
            return
        self.begin_switch(session_id)

    def begin_switch(self, session_id: str) -> None:
        try:
            self._restore_queued_to_editor(self.buffer)
            result = self.runner.begin_session_switch(session_id)
        except (KeyError, RuntimeError) as exc:
            self.state.add_system(str(exc), error=True)
            return
        if result.busy:
            self._enter_wait(result.target_id)
            return
        assert result.snapshot is not None
        self.apply_snapshot(result.snapshot)

    def apply_snapshot(self, snapshot: Any) -> None:
        self.summaries().remember(snapshot.info)
        self.reset_session_view()
        self.state.load_transcript(snapshot.transcript)
        if (store := self.runner.tasks.log_store) is not None:
            self.state.restore_task_tree(store, self.runner.thread_id)
        self.state.restore_executions(
            self.runner.executions.snapshots(self.runner.thread_id),
            self.runner.thread_id,
        )
        self.state.load_model_metrics(snapshot.model_metrics_history)
        for notice in snapshot.notices:
            self.state.add_system(notice)
        if not self.interaction_flow()._reopen_pending_interaction(notify_missing=False):
            self.set_status("Ready", transient=False)
        self.state.usage = dict(self.runner.latest_usage())
        self.invalidate()

    def cancel_wait(self) -> None:
        self._wait_cancelled = True
        self.set_status("Cancelling wait…", transient=False)

    def notify_exit(self) -> None:
        self._wait_cancelled = True

    async def _switch_with_wait(self, session_id: str) -> None:
        try:
            result = await self._run_blocking(self.runner.begin_session_switch, session_id)
        except (KeyError, RuntimeError) as exc:
            if not self.lifecycle().exiting:
                self.state.add_system(str(exc), error=True)
            return
        if self.lifecycle().exiting:
            return
        if result.busy:
            self._enter_wait(result.target_id)
            return
        assert result.snapshot is not None
        self.apply_snapshot(result.snapshot)

    def _enter_wait(self, target_id: str) -> None:
        if self.lifecycle().exiting:
            return
        self._wait_target = target_id
        self._wait_cancelled = False
        self.interaction_flow().dismiss_current_dialog(clear_deferred=True)
        self.state.add_system(f"Session {target_id[:8]} is open in another window; waiting for it to be released.")
        self.set_status(self.wait_status(), transient=False)
        self._wait_task = self.lifecycle().spawn(
            self._wait_for_session(target_id), stop=TaskStop.OBSERVE, name="session-wait",
        )
        self.invalidate()

    async def _wait_for_session(self, target_id: str) -> None:
        try:
            try:
                snapshot = await self._run_blocking(
                    self.runner.complete_session_switch, target_id,
                    cancelled=lambda: self._wait_cancelled,
                )
            except (KeyError, RuntimeError) as exc:
                if not self.lifecycle().exiting:
                    self.state.add_system(str(exc), error=True)
                    self.set_status("Session switch failed")
                return
        finally:
            self._wait_target = None
        if self.lifecycle().exiting:
            return
        if snapshot is None:
            self.set_status("Waiting cancelled · pick a session", transient=False)
            await self.resume()
            return
        self.apply_snapshot(snapshot)

    def _sessions_with_content(self, *, limit: int = 50) -> list[Any]:
        if self.runner.session_store is None:
            return []
        return [info for info in self.runner.list_sessions(limit=limit) if self.runner.thread_has_content(info.id)]
