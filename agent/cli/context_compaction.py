"""Terminal context compaction use case."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent.cli.session_controller import SessionController
    from agent.cli.state import CliState
    from agent.cli.view_state import DialogState, RunPresentation
    from agent.runtime.runner import AgentRunner


class ContextCompaction:
    def __init__(
        self,
        *,
        runner: AgentRunner,
        sessions: Callable[[], SessionController],
        dialogs: DialogState,
        run_view: RunPresentation,
        run_blocking: Callable[..., Awaitable[Any]],
        set_status: Callable[..., None],
        state: CliState,
        invalidate: Callable[[], None],
    ) -> None:
        self.runner = runner
        self.sessions = sessions
        self.dialogs = dialogs
        self.run_view = run_view
        self.run_blocking = run_blocking
        self.set_status = set_status
        self.state = state
        self.invalidate = invalidate

    async def compact_command(self, arg: str = "") -> None:
        instructions = arg.strip() or None
        if self.state.running or self.dialogs.current is not None:
            self.set_status("Finish the current run or interaction before compacting")
            return
        if self.sessions().waiting:
            self.set_status(self.sessions().wait_status(), transient=False)
            return
        self.run_view.compacting = True
        self.state.running = True
        self.set_status("Compacting context", transient=False)
        try:
            result = await self.run_blocking(
                lambda: self.runner.compact_context(reason="manual", instructions=instructions, force=True),
            )
        except Exception as exc:  # noqa: BLE001
            self.state.add_system(f"Context compaction failed: {exc}", error=True)
            self.set_status("Compaction failed")
            return
        finally:
            self.run_view.compacting = False
            self.state.running = False
            self.invalidate()
        if result.status == "nothing_to_compact":
            self.state.add_system("There are no messages to compact yet.")
            self.set_status("No context to compact")
        elif result.status == "compacted":
            self.state.usage = dict(self.runner.latest_usage())
            self.state.add_system(result.message)
            self.set_status("Context compacted")
        else:
            self.state.add_system(result.message or "Context compaction failed", error=True)
            self.set_status("Compaction failed")
