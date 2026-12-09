"""Unified command lifecycle for sync execute and yielded write_stdin polls."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import threading
import time
from typing import Any, Callable, Literal

from agent.execution.ownership import execution_thread_id
from agent.execution.pool import RemoteCommand, SandboxPool
from agent.execution.process import (
    KILL_CONFIRM_SECONDS,
    LocalExecuteResponse,
    _OutputCollector,
    execution_metadata_dict,
    format_terminal_output,
)
from agent.runtime.cancellation import ToolCancelContext, ToolOutputEmitter, emit_output_with

LOG = logging.getLogger(__name__)
StdinAction = Literal["write", "close", "cancel"]
DEFAULT_MAX_TERMINAL_RECORDS = 64
DEFAULT_TERMINAL_TTL_SECONDS = 300.0


def format_running_content(output: str, execution_id: str) -> str:
    body = output.rstrip() if output.strip() else "<no new output>"
    return f"{body}\n\n[running execution_id={execution_id}]"


@dataclass
class CommandSession:
    """One RemoteCommand with a single pump-owned event loop and terminal state."""

    handle: RemoteCommand | None
    pool: SandboxPool
    collector: _OutputCollector
    thread_id: str
    timeout: int | None
    deadline: float | None
    network: bool
    tool_call_id: str
    sandbox_mode: str = "restricted"
    command: str = ""
    root_session_id: str = ""
    has_injected_secrets: bool = False
    emit: ToolOutputEmitter | None = None
    cancel_context: ToolCancelContext | None = field(default=None, repr=False)
    on_release_redaction_hold: Callable[[], Any] | None = field(default=None, repr=False)
    _hold_released: bool = field(default=False, repr=False)
    _execution_id: str = field(init=False, default="")
    _stdin_mode: str = field(init=False, default="none")
    _sandbox: Any = field(init=False, default=None, repr=False)
    _sandbox_id: str = field(init=False, default="")
    _cv: threading.Condition = field(default_factory=threading.Condition, repr=False)
    _done: bool = False
    _exit_code: int | None = None
    _cancelled: bool = False
    _timed_out: bool = False
    _failure: str | None = None
    _spawn_error: str | None = None
    _kill_sent_at: float | None = None
    _finished_at: float | None = None
    _pump: threading.Thread | None = field(default=None, repr=False)
    _registry: ExecutionRegistry | None = field(default=None, repr=False)
    _finish_emitted: bool = field(default=False, repr=False)
    _resources_released: bool = field(default=False, repr=False)
    _terminal_confirmed: bool = field(default=False, repr=False)
    _yielded: bool = False
    _result_consumed: bool = False
    _terminal: dict[str, Any] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.handle is None:
            raise ValueError("CommandSession requires an active RemoteCommand handle")
        self._execution_id = self.handle.execution_id
        self._stdin_mode = self.handle.stdin_mode
        self._sandbox = getattr(self.handle, "sandbox", None)
        self._sandbox_id = str(getattr(self._sandbox, "id", "") or "")
        if self.cancel_context is not None:
            self.cancel_context.register_process(self)

    @property
    def execution_id(self) -> str:
        return self._execution_id

    @property
    def stdin_mode(self) -> str:
        return self._stdin_mode

    @property
    def is_done(self) -> bool:
        with self._cv:
            return self._done

    @property
    def terminal_confirmed(self) -> bool:
        with self._cv:
            if self._terminal_confirmed:
                return True
            sandbox = self._sandbox
        return bool(sandbox is not None and getattr(sandbox, "_destroy_confirmed", False))

    @property
    def finished_at(self) -> float | None:
        with self._cv:
            return self._finished_at

    def owns(self, thread_id: str) -> bool:
        return self.thread_id == thread_id

    def _active_handle(self) -> RemoteCommand:
        with self._cv:
            if self._done or self.handle is None:
                raise ValueError("execution has already finished")
            return self.handle

    def detach_cancel_context(self) -> None:
        with self._cv:
            ctx, self.cancel_context = self.cancel_context, None
        if ctx is not None:
            ctx.clear_process(self)

    def start_pump(self, registry: ExecutionRegistry | None = None) -> None:
        if registry is not None:
            self._registry = registry
        if self._pump is not None:
            return
        self._pump = threading.Thread(target=self._pump_loop, name=f"exec-pump-{self.execution_id}", daemon=True)
        self._pump.start()

    def _pump_loop(self) -> None:
        try:
            while True:
                with self._cv:
                    if self._done:
                        break
                if self._drive(wait=0.1):
                    break
        except Exception as exc:  # noqa: BLE001
            with self._cv:
                confirmed = self._terminal_confirmed
                if not self._done and self._failure is None and self._spawn_error is None and not confirmed:
                    self._failure = f"Execution pump error ({type(exc).__name__}): {exc}"
            if not confirmed:
                self._terminate_unconfirmed_process()
        finally:
            with self._cv:
                sandbox = self.handle.sandbox if self.handle is not None else None
            try:
                self._release_resources()
            finally:
                self.detach_cancel_context()
                self._finalize_terminal()
                if self._registry is not None:
                    self._registry.on_finished(self)
                try:
                    self._emit_finished()
                except Exception:  # noqa: BLE001
                    pass
                self._release_redaction_hold(sandbox)

    def _release_redaction_hold(self, sandbox: Any | None = None) -> None:
        with self._cv:
            if self._hold_released:
                return
            self._hold_released = True
            callback, self.on_release_redaction_hold = self.on_release_redaction_hold, None
            confirmed = self._terminal_confirmed or bool(sandbox is not None and getattr(sandbox, "_destroy_confirmed", False))
            defer = bool((self.has_injected_secrets or not confirmed) and sandbox is not None and callable(callback))
        if defer:
            try:
                sandbox.defer_redaction_release(callback)
            except Exception:  # noqa: BLE001
                LOG.warning("defer_redaction_release failed; retaining redaction hold fail-closed")
            return
        if callable(callback):
            try:
                callback()
            except Exception:  # noqa: BLE001
                pass
        if sandbox is not None:
            try:
                sandbox.try_reclaim_secret_taint()
            except Exception:  # noqa: BLE001
                pass

    def _terminate_unconfirmed_process(self) -> None:
        with self._cv:
            handle = self.handle
            if handle is None or self._terminal_confirmed:
                return
            if self._kill_sent_at is None:
                self._kill_sent_at = time.monotonic()
            deadline = self._kill_sent_at + KILL_CONFIRM_SECONDS
        try:
            handle.kill()
        except Exception:  # noqa: BLE001
            pass
        confirmed, lost_reason = False, None
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                event = handle.next_event(min(0.1, remaining))
            except Exception:  # noqa: BLE001
                break
            if event is None or event[0] in {"out", "err"}:
                continue
            if event[0] in {"exit", "spawn_error"}:
                confirmed = True
            else:
                lost_reason = str(event[1] or "sandbox worker lost after pump failure")
            break
        if confirmed:
            with self._cv:
                self._terminal_confirmed = True
            return
        destroyed = False
        try:
            destroyed = bool(
                self.pool.discard(handle.sandbox, lost_reason or "sandbox worker did not confirm a command kill")
            )
        finally:
            with self._cv:
                self._terminal_confirmed = destroyed
                if not destroyed:
                    self._failure = (
                        "Sandbox worker did not confirm termination and sandbox teardown could not be confirmed; "
                        "processes may still be running"
                    )

    def join_pump(self, timeout: float | None = 2.0) -> None:
        if (pump := self._pump) is not None and pump is not threading.current_thread():
            pump.join(timeout=timeout)

    def _emit_output(self, content: str = "", *, stream: str, result: Any = None) -> None:
        emit_output_with(
            self.emit, self.tool_call_id, content, stream=stream, result=result,
            name="execute", thread_id=self.thread_id, execution_id=self.execution_id,
        )

    def _compute_terminal_locked(self) -> dict[str, Any]:
        if self._terminal is not None:
            return dict(self._terminal)
        if self._spawn_error is not None and not (self._cancelled or self._timed_out):
            reason, exit_code = "spawn_error", 1
        elif self._failure is not None:
            reason, exit_code = "sandbox_lost", 125
        elif self._timed_out:
            reason, exit_code = "timeout", 124
        elif self._cancelled:
            reason, exit_code = "cancelled", 130
        else:
            reason, exit_code = None, int(self._exit_code if self._exit_code is not None else 0)
        self._terminal = execution_metadata_dict(
            execution_id=self.execution_id, running=False, exit_code=exit_code,
            termination_reason=reason, **self.collector.log_metadata(),
        )
        return dict(self._terminal)

    def _metadata_locked(self) -> dict[str, Any]:
        if self._done:
            return self._compute_terminal_locked()
        return execution_metadata_dict(execution_id=self.execution_id, running=True, **self.collector.log_metadata())

    def _finalize_terminal(self) -> None:
        now = self._registry.now() if self._registry is not None else time.monotonic()
        with self._cv:
            if not self._done:
                self._compute_terminal_locked()
                self._finished_at, self._done = now, True
            self._cv.notify_all()

    def _emit_finished(self) -> None:
        with self._cv:
            if self._finish_emitted:
                return
            self._finish_emitted = True
            result = self._compute_terminal_locked()
        self._emit_output("", stream="execution_finished", result=result)

    def _cancel_locked(self) -> RemoteCommand | None:
        if self._done:
            return None
        self._cancelled = True
        kill_handle = None
        if self._kill_sent_at is None:
            kill_handle, self._kill_sent_at = self.handle, time.monotonic()
        self._cv.notify_all()
        return kill_handle

    def _drive(self, *, wait: float) -> bool:
        discard_sandbox, kill_handle = None, None
        with self._cv:
            if self._done:
                return True
            now, ctx = time.monotonic(), self.cancel_context
            if self._kill_sent_at is None:
                if ctx is not None and ctx.cancelled:
                    kill_handle = self._cancel_locked()
                elif self.deadline is not None and now >= self.deadline:
                    self._timed_out, kill_handle, self._kill_sent_at = True, self.handle, now
                    self._cv.notify_all()
            elif now - self._kill_sent_at >= KILL_CONFIRM_SECONDS:
                self._failure, self._exit_code = "Sandbox worker did not confirm a command kill", 125
                if self.handle is not None:
                    discard_sandbox = self.handle.sandbox
            handle = self.handle
            if discard_sandbox is None and handle is None:
                return True
            if self._kill_sent_at is None and self.deadline is not None:
                wait = max(0.0, min(wait, self.deadline - now))
        if kill_handle is not None:
            kill_handle.kill()
        if discard_sandbox is not None:
            destroyed = False
            try:
                destroyed = bool(self.pool.discard(discard_sandbox, "sandbox worker did not confirm a command kill"))
            finally:
                with self._cv:
                    self._terminal_confirmed = destroyed
                    if not destroyed:
                        self._failure = (
                            "Sandbox worker did not confirm a command kill and sandbox teardown could not be "
                            "confirmed; processes may still be running"
                        )
            return True
        assert handle is not None
        if (event := handle.next_event(wait)) is None:
            return False
        kind, payload = event
        if kind in {"out", "err"}:
            self.collector.append(payload)
            with self._cv:
                self._cv.notify_all()
            return False
        if kind == "exit":
            with self._cv:
                self._exit_code, self._terminal_confirmed = int(payload), True
            self.collector.flush()
            return True
        if kind == "spawn_error":
            with self._cv:
                self._spawn_error, self._terminal_confirmed = str(payload), True
            return True
        with self._cv:
            self._failure = (
                f"Sandbox worker stopped while this command was running ({payload}). "
                "The command was not retried; the next execute starts a fresh sandbox."
            )
            self._exit_code = 125
        destroyed = False
        try:
            self.collector.flush()
        finally:
            destroyed = bool(self.pool.discard(handle.sandbox, str(payload)))
            with self._cv:
                self._terminal_confirmed = destroyed
                if not destroyed:
                    self._failure = (
                        f"Sandbox worker stopped while this command was running ({payload}) and sandbox teardown "
                        "could not be confirmed; processes may still be running."
                    )
        return True

    def _release_resources(self) -> None:
        with self._cv:
            if self._resources_released:
                return
            self._resources_released = True
            handle, self.handle = self.handle, None
        if handle is not None:
            try:
                handle.release()
            except Exception:  # noqa: BLE001
                pass
        self.collector.close()

    def wait_until(self, yield_deadline: float | None) -> LocalExecuteResponse:
        self.start_pump(self._registry)
        ctx_to_detach: ToolCancelContext | None = None
        try:
            with self._cv:
                while not self._done:
                    if self.cancel_context is not None and self.cancel_context.cancelled:
                        if (kill_handle := self._cancel_locked()) is not None:
                            self._cv.release()
                            try:
                                kill_handle.kill()
                            finally:
                                self._cv.acquire()
                            continue
                    cancelling_via_ctx = self.cancel_context is not None and self._cancelled
                    now = time.monotonic()
                    if yield_deadline is not None and not cancelling_via_ctx and now >= yield_deadline:
                        self._yielded = True
                        ctx_to_detach, self.cancel_context = self.cancel_context, None
                        return self._snapshot_locked(include_pending=True)
                    timeout = 0.1 if (yield_deadline is None or cancelling_via_ctx) else max(0.0, min(0.1, yield_deadline - now))
                    self._cv.wait(timeout=timeout)
                return self._snapshot_locked(include_pending=True)
        finally:
            if ctx_to_detach is not None:
                ctx_to_detach.clear_process(self)

    def write(self, data: str, *, timeout: float = 15.0) -> None:
        self._active_handle().write_stdin(data.encode("utf-8"), timeout=timeout)

    def close_stdin(self) -> None:
        self._active_handle().close_stdin()

    def resize(self, rows: int, cols: int) -> None:
        self._active_handle().resize(rows, cols)

    def cancel(self) -> None:
        with self._cv:
            kill_handle = self._cancel_locked()
        if kill_handle is not None:
            kill_handle.kill()

    cancel_execution = cancel

    def apply_stdin(self, *, chars: str, action: StdinAction, write_timeout: float = 15.0) -> None:
        if action in {"cancel", "close"}:
            if chars:
                raise ValueError(f"{action} cannot include chars")
            (self.cancel if action == "cancel" else self.close_stdin)()
            return
        if action != "write":
            raise ValueError(f"unsupported write_stdin action: {action}")
        if not chars:
            return
        if chars == "\x03" and self.stdin_mode == "pty":
            self._active_handle().interrupt(timeout=write_timeout)
            return
        self.write(chars, timeout=write_timeout)

    def mark_result_consumed(self) -> None:
        with self._cv:
            self._result_consumed = True
        if self._registry is not None:
            self._registry.discard(self.execution_id)

    def execution_metadata(self) -> dict[str, Any]:
        with self._cv:
            return self._metadata_locked()

    def execution_info(self) -> dict[str, object]:
        with self._cv:
            meta = self._metadata_locked()
            return {
                "execution_id": meta["execution_id"], "running": meta["running"],
                "network": bool(self.network), "sandbox_mode": self.sandbox_mode,
                "stdin_mode": self.stdin_mode, "has_injected_secrets": bool(self.has_injected_secrets),
            }

    def restore_snapshot(self) -> dict[str, Any]:
        with self._cv:
            meta = self._metadata_locked()
            return {"running": meta["running"], "artifact": meta, "output": self.collector.tail_text()}

    def to_response(self, *, include_pending: bool = True) -> LocalExecuteResponse:
        with self._cv:
            return self._snapshot_locked(include_pending=include_pending)

    def _snapshot_locked(self, *, include_pending: bool) -> LocalExecuteResponse:
        meta = self._metadata_locked()
        if not meta["running"]:
            unread_only = self._yielded
            body = (self.collector.take_pending() if include_pending else "") if unread_only else self.collector.tail_text()
            output = format_terminal_output(
                body, exit_code=meta["exit_code"], termination_reason=meta["termination_reason"],
                timeout=self.timeout, failure=self._failure, spawn_error=self._spawn_error,
                unread_only=unread_only, truncation_detail=self.collector.truncation_detail(),
            )
            return LocalExecuteResponse.from_metadata(output, meta, output_delta=body)
        pending = self.collector.take_pending() if include_pending else ""
        return LocalExecuteResponse.from_metadata(format_running_content(pending, self.execution_id), meta, output_delta=pending)


class ExecutionRegistry:
    """Per-SandboxPool map of live and bounded retained terminal executions."""

    def __init__(
        self, *, max_terminal: int = DEFAULT_MAX_TERMINAL_RECORDS,
        terminal_ttl_seconds: float = DEFAULT_TERMINAL_TTL_SECONDS, clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lock = threading.RLock()
        self._items: dict[str, CommandSession] = {}
        self._max_terminal = max(0, int(max_terminal))
        self._terminal_ttl = max(0.0, float(terminal_ttl_seconds))
        self._clock = clock

    def now(self) -> float:
        return self._clock()

    def _cleanup_locked(self) -> None:
        now, terminal, drop = self._clock(), [], []
        for eid, session in self._items.items():
            with session._cv:
                done, consumed, finished_at = session._done, session._result_consumed, session._finished_at
            pump_alive = session._pump is not None and session._pump.is_alive()
            if not done or not session.terminal_confirmed or pump_alive:
                continue
            if consumed or (finished_at is not None and (now - finished_at) >= self._terminal_ttl):
                drop.append(eid)
            else:
                terminal.append((finished_at if finished_at is not None else 0.0, eid))
        for eid in drop:
            self._items.pop(eid, None)
        if len(terminal) > self._max_terminal:
            terminal.sort()
            for _, eid in terminal[: len(terminal) - self._max_terminal]:
                self._items.pop(eid, None)

    def has_unconfirmed(self, thread_id: str | None = None) -> bool:
        with self._lock:
            self._cleanup_locked()
            for session in self._items.values():
                if thread_id is not None and not session.owns(thread_id):
                    continue
                pump_alive = session._pump is not None and session._pump.is_alive()
                if not session.is_done or not session.terminal_confirmed or pump_alive:
                    return True
            return False

    def register(self, session: CommandSession) -> CommandSession:
        with self._lock:
            self._cleanup_locked()
            self._items[session.execution_id] = session
        session.start_pump(self)
        return session

    def on_finished(self, _session: CommandSession) -> None:
        with self._lock:
            self._cleanup_locked()

    def get(self, execution_id: str) -> CommandSession | None:
        with self._lock:
            self._cleanup_locked()
            return self._items.get(execution_id)

    def list_for_thread(self, thread_id: str) -> list[CommandSession]:
        with self._lock:
            self._cleanup_locked()
            return [s for s in self._items.values() if s.owns(thread_id)]

    def active_interactive_for_thread(self, thread_id: str) -> list[CommandSession]:
        with self._lock:
            self._cleanup_locked()
            return [s for s in self._items.values() if s.owns(thread_id) and not s.is_done and s.stdin_mode != "none"]

    def has_active_other_root_session(self, sandbox_id: str, root_session_id: str, *, require_secrets: bool = False) -> bool:
        with self._lock:
            self._cleanup_locked()
            for s in self._items.values():
                with s._cv:
                    done = s._done
                    handle = s.handle
                if done and s.terminal_confirmed:
                    continue
                sid = handle.sandbox.id if handle is not None else s._sandbox_id
                if sid != sandbox_id:
                    continue
                if require_secrets and not s.has_injected_secrets:
                    continue
                if (s.root_session_id or s.thread_id) != root_session_id:
                    return True
        return False

    def require(self, execution_id: str, *, thread_id: str | None = None) -> CommandSession:
        owner = execution_thread_id() if thread_id is None else thread_id
        session = self.get(execution_id)
        if session is None or session.execution_id != execution_id:
            raise KeyError(f"Unknown or expired execution_id: {execution_id}")
        with session._cv:
            consumed = session._result_consumed
        if consumed:
            raise KeyError(f"Unknown or expired execution_id: {execution_id}")
        if not session.owns(owner):
            raise PermissionError("execution_id belongs to another session or agent")
        return session

    def discard(self, execution_id: str) -> None:
        with self._lock:
            self._items.pop(execution_id, None)

    def _cancel_and_join(self, sessions: list[CommandSession], *, timeout: float) -> list[CommandSession]:
        for s in sessions:
            if not s.is_done:
                s.cancel()
        deadline = time.monotonic() + max(0.0, timeout)
        for s in sessions:
            s.join_pump(timeout=max(0.0, deadline - time.monotonic()))
        unconfirmed = [
            s for s in sessions
            if not s.is_done or not s.terminal_confirmed or (s._pump is not None and s._pump.is_alive())
        ]
        if unconfirmed:
            LOG.warning(
                "Execution cleanup did not confirm termination for %d command(s): %s",
                len(unconfirmed),
                ", ".join(s.execution_id for s in unconfirmed[:5]),
            )
        return unconfirmed

    def cleanup_owner(self, thread_id: str, *, join_timeout: float = 2.0) -> int:
        with self._lock:
            owned = [s for s in self._items.values() if s.owns(thread_id)]
        unconfirmed = self._cancel_and_join(owned, timeout=join_timeout)
        unconfirmed_ids = {s.execution_id for s in unconfirmed}
        with self._lock:
            for s in owned:
                if s.execution_id not in unconfirmed_ids and self._items.get(s.execution_id) is s:
                    self._items.pop(s.execution_id, None)
        return len(owned) - len(unconfirmed_ids)

    def shutdown(self) -> bool:
        with self._lock:
            items = list(self._items.values())
        unconfirmed = self._cancel_and_join(items, timeout=2.0)
        unconfirmed_ids = {s.execution_id for s in unconfirmed}
        with self._lock:
            for s in items:
                if s.execution_id not in unconfirmed_ids and self._items.get(s.execution_id) is s:
                    self._items.pop(s.execution_id, None)
        return not unconfirmed_ids and not self.has_unconfirmed()


def interact(
    session: CommandSession, *, chars: str = "", yield_time: float = 1.0,
    action: StdinAction = "write", write_timeout: float = 15.0,
) -> LocalExecuteResponse:
    session.apply_stdin(chars=chars, action=action, write_timeout=write_timeout)
    response = session.wait_until(time.monotonic() + max(0.0, yield_time))
    if not response.running:
        session.mark_result_consumed()
    return response
