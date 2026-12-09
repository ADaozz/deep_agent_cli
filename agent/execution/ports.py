"""Capabilities exposed by execution backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

from deepagents.backends.protocol import ExecuteResponse

from agent.execution.policy import SandboxConfig


class ManagedExecutor(ABC):
    @abstractmethod
    def reconfigure(self, config: SandboxConfig, skills: Path | None, environment: dict[str, str]) -> None:
        """Stop old workers, then publish execution settings; raise before publication on failure."""


@runtime_checkable
class InteractiveExecutionBackend(Protocol):
    """Unified contract for backends that support yielded/interactive command sessions."""

    supports_interactive_execution: bool

    def execute(
        self,
        command: str,
        *,
        timeout: int | None = None,
        yield_time: float | None = None,
        stdin_mode: str = "none",
        secret_refs: Sequence[str] | None = None,
    ) -> ExecuteResponse: ...

    async def aexecute(
        self,
        command: str,
        *,
        timeout: int | None = None,
        yield_time: float | None = None,
        stdin_mode: str = "none",
        secret_refs: Sequence[str] | None = None,
    ) -> ExecuteResponse: ...

    def write_stdin(
        self,
        execution_id: str,
        *,
        chars: str = "",
        yield_time: float = 1.0,
        action: str = "write",
        write_timeout: float = 15.0,
        thread_id: str | None = None,
    ) -> ExecuteResponse: ...

    def execution_info(
        self,
        execution_id: str,
        *,
        thread_id: str | None = None,
    ) -> dict[str, object] | None: ...

    def execution_metadata(
        self,
        execution_id: str,
        *,
        thread_id: str | None = None,
    ) -> dict[str, object] | None: ...

    def execution_snapshots(self, thread_id: str) -> dict[str, dict[str, object]]: ...

    def list_active_executions(self, thread_id: str) -> list[dict[str, object]]: ...

    def send_execution_input(
        self,
        execution_id: str,
        *,
        chars: str = "",
        action: str = "write",
        write_timeout: float = 15.0,
        thread_id: str | None = None,
    ) -> None: ...

    def resize_execution(
        self,
        execution_id: str,
        rows: int,
        cols: int,
        *,
        thread_id: str | None = None,
    ) -> None: ...

    def cleanup_executions(self, thread_id: str, *, join_timeout: float = 2.0) -> int: ...


def interactive_backend(backend: object) -> InteractiveExecutionBackend | None:
    """Single authority for narrowing a backend to ``InteractiveExecutionBackend``."""
    if not bool(getattr(backend, "supports_interactive_execution", False)):
        return None
    if not isinstance(backend, InteractiveExecutionBackend):
        return None
    return backend


def supports_interactive_execution(backend: object) -> bool:
    """Boolean view of ``interactive_backend(backend)``."""
    return interactive_backend(backend) is not None


class PooledExecutionMixin:
    """Shared ``InteractiveExecutionBackend`` session operations backed by ``self.pool``."""

    supports_interactive_execution = True
    pool: Any

    def execute(
        self,
        command: str,
        *,
        timeout: int | None = None,
        yield_time: float | None = None,
        stdin_mode: str = "none",
        secret_refs: Sequence[str] | None = None,
    ) -> ExecuteResponse:
        raise NotImplementedError

    async def aexecute(
        self,
        command: str,
        *,
        timeout: int | None = None,
        yield_time: float | None = None,
        stdin_mode: str = "none",
        secret_refs: Sequence[str] | None = None,
    ) -> ExecuteResponse:
        return await asyncio.to_thread(
            self.execute,
            command,
            timeout=timeout,
            yield_time=yield_time,
            stdin_mode=stdin_mode,
            secret_refs=secret_refs,
        )

    def write_stdin(
        self,
        execution_id: str,
        *,
        chars: str = "",
        yield_time: float = 1.0,
        action: str = "write",
        write_timeout: float = 15.0,
        thread_id: str | None = None,
    ) -> ExecuteResponse:
        from agent.execution.lifecycle import StdinAction, interact

        if yield_time < 0:
            raise ValueError("yield_time must be non-negative")
        if action in {"close", "cancel"} and chars:
            raise ValueError(f"{action} cannot include chars")
        session = self.pool.executions.require(execution_id, thread_id=thread_id)
        return interact(
            session,
            chars=chars,
            yield_time=yield_time,
            action=cast(StdinAction, action),
            write_timeout=write_timeout,
        )

    def _owned_execution(self, execution_id: str, thread_id: str | None) -> Any | None:
        from agent.execution.ownership import execution_thread_id

        if not execution_id:
            return None
        owner = execution_thread_id() if thread_id is None else thread_id
        session = self.pool.executions.get(execution_id)
        return session if (session is not None and session.owns(owner)) else None

    def execution_info(self, execution_id: str, *, thread_id: str | None = None) -> dict[str, object] | None:
        session = self._owned_execution(execution_id, thread_id)
        return session.execution_info() if session is not None else None

    def execution_metadata(self, execution_id: str, *, thread_id: str | None = None) -> dict[str, object] | None:
        session = self._owned_execution(execution_id, thread_id)
        return session.execution_metadata() if session is not None else None

    def execution_snapshots(self, thread_id: str) -> dict[str, dict[str, object]]:
        if not thread_id:
            return {}
        return {
            session.execution_id: session.restore_snapshot()
            for session in self.pool.executions.list_for_thread(thread_id)
        }

    def cleanup_executions(self, thread_id: str, *, join_timeout: float = 2.0) -> int:
        return self.pool.executions.cleanup_owner(thread_id, join_timeout=join_timeout)

    def _active_execution_row(self, session: Any) -> dict[str, object]:
        return {
            "execution_id": session.execution_id,
            "stdin_mode": session.stdin_mode,
            "command": session.command,
            "network": bool(session.network),
            "sandbox_mode": session.sandbox_mode,
        }

    def list_active_executions(self, thread_id: str) -> list[dict[str, object]]:
        if not thread_id:
            return []
        return [
            self._active_execution_row(session)
            for session in self.pool.executions.active_interactive_for_thread(thread_id)
        ]

    def send_execution_input(
        self,
        execution_id: str,
        *,
        chars: str = "",
        action: str = "write",
        write_timeout: float = 15.0,
        thread_id: str | None = None,
    ) -> None:
        from agent.execution.lifecycle import StdinAction

        session = self.pool.executions.require(execution_id, thread_id=thread_id)
        session.apply_stdin(chars=chars, action=cast(StdinAction, action), write_timeout=write_timeout)

    def resize_execution(
        self,
        execution_id: str,
        rows: int,
        cols: int,
        *,
        thread_id: str | None = None,
    ) -> None:
        session = self.pool.executions.require(execution_id, thread_id=thread_id)
        if session.stdin_mode == "pty":
            session.resize(rows, cols)
