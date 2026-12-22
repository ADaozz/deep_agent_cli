"""Run-scoped control surface shared by the TUI, graph worker, and tool threads."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import count
import threading
import time
from typing import Any, Callable
from uuid import uuid4

from langgraph.runtime import RunControl

from agent.runtime.cancellation import ToolCancelContext, clear_cancel_context, set_cancel_context

EventEmitter = Callable[[str, dict[str, Any]], None]


@dataclass
class QueuedMessage:
    text: str
    mode: str
    order: int
    id: str = field(default_factory=lambda: str(uuid4()))


@dataclass(eq=False)
class _RunScope:
    generation: int
    cancel_event: threading.Event = field(default_factory=threading.Event)
    run_control: RunControl | None = None
    model_streams: set[Any] = field(default_factory=set)


class RunController:
    """Thread-safe steering / follow-up queues, cancel state, and active tool registry."""

    def __init__(self, *, on_control_event: EventEmitter | None = None) -> None:
        self._lock = threading.RLock()
        self._steering: deque[QueuedMessage] = deque()
        self._follow_ups: deque[QueuedMessage] = deque()
        self._queue_order, self._generations = count(), count(1)
        self._notifications: deque[dict[str, Any]] = deque()
        self._pause_requested = self._defer_steering = False
        self.environment_cache = None
        self._active: _RunScope | None = None
        self._reserved: _RunScope | None = None
        self._last: _RunScope | None = None
        self._stream_scopes: dict[Any, _RunScope] = {}
        self._unclosed_streams: set[Any] = set()
        self._active_tools: dict[str, ToolCancelContext] = {}
        self._on_control_event = on_control_event
        self._children: set[RunController] = set()
        self._pending_config_check: Callable[[], bool] = lambda: False
        self.on_model_streams_idle: Callable[[], None] | None = None
        self.session_id: str = ""

    def register_child(self, child: RunController) -> None:
        with self._lock:
            self._children.add(child)
            cancelled = self.cancel_requested
        if cancelled:
            child.cancel()

    def unregister_child(self, child: RunController) -> None:
        with self._lock:
            self._children.discard(child)

    def set_pending_config_check(self, check: Callable[[], bool]) -> None:
        with self._lock:
            self._pending_config_check = check

    def has_pending_config(self) -> bool:
        with self._lock:
            check = self._pending_config_check
        return check()

    def reserve_run(self) -> int:
        with self._lock:
            if self._reserved is None:
                self._reserved = _RunScope(next(self._generations))
            return self._reserved.generation

    @property
    def reserved_generation(self) -> int | None:
        with self._lock:
            return self._reserved.generation if self._reserved is not None else None

    def release_reservation(self, generation: int) -> None:
        with self._lock:
            if self._reserved is not None and self._reserved.generation == generation:
                self._reserved = None

    def begin_run(self) -> RunControl:
        with self._lock:
            prev = self._active
            if prev is None:
                scope, self._reserved = (self._reserved or _RunScope(next(self._generations))), None
            else:
                scope = _RunScope(next(self._generations))
                if prev.cancel_event.is_set():
                    scope.cancel_event.set()
                self._retire_streams(prev)
            scope.run_control = RunControl()
            self._active = self._last = scope
            self._active_tools.clear()
            cancelled, control = scope.cancel_event.is_set(), scope.run_control
        if cancelled:
            control.request_drain("cancelled")
        return control

    def end_run(self) -> None:
        with self._lock:
            scope, self._active = self._active, None
            self._active_tools.clear()
            if scope is not None:
                self._retire_streams(scope)

    @property
    def run_control(self) -> RunControl | None:
        with self._lock:
            return self._active.run_control if self._active is not None else None

    @property
    def run_generation(self) -> int | None:
        with self._lock:
            return self._active.generation if self._active is not None else None

    def _current_scope(self) -> _RunScope | None:
        return self._active or self._reserved or self._last

    @property
    def cancel_requested(self) -> bool:
        with self._lock:
            return (s := self._current_scope()) is not None and s.cancel_event.is_set()

    @property
    def pause_requested(self) -> bool:
        with self._lock:
            return self._pause_requested

    def request_pause(self) -> None:
        with self._lock:
            self._pause_requested = True

    def clear_pause(self) -> None:
        with self._lock:
            self._pause_requested = False

    def set_event_handler(self, handler: EventEmitter | None) -> None:
        with self._lock:
            self._on_control_event = handler

    def set_defer_steering(self, value: bool) -> None:
        with self._lock:
            self._defer_steering = value

    def _enqueue(self, queue: deque[QueuedMessage], text: str, mode: str) -> QueuedMessage:
        with self._lock:
            msg = QueuedMessage(text=text, mode=mode, order=next(self._queue_order))
            queue.append(msg)
        self._emit("steering_queued", {"content": text, "mode": mode, "id": msg.id})
        return msg

    def steer(self, text: str) -> QueuedMessage:
        return self._enqueue(self._steering, text, "steer")

    def follow_up(self, text: str) -> QueuedMessage:
        return self._enqueue(self._follow_ups, text, "followUp")

    def pop_steering(self) -> str | None:
        with self._lock:
            if self._defer_steering or self.cancel_requested or not self._steering:
                return None
            if self._follow_ups and self._follow_ups[0].order < self._steering[0].order:
                return None
            msg = self._steering.popleft()
        self._emit("steering_applied", {"content": msg.text, "id": msg.id})
        return msg.text

    def pending_steering_count(self) -> int:
        with self._lock:
            return len(self._steering)

    def pending_follow_up_count(self) -> int:
        with self._lock:
            return len(self._follow_ups)

    def pending_message_texts(self) -> list[str]:
        with self._lock:
            return [m.text for m in sorted((*self._steering, *self._follow_ups), key=lambda i: i.order)]

    def pop_next_for_dispatch(self) -> str | None:
        with self._lock:
            if not (qs := [q for q in (self._steering, self._follow_ups) if q]):
                return None
            msg = min(qs, key=lambda q: q[0].order).popleft()
        self._emit("steering_applied", {"content": msg.text, "id": msg.id})
        return msg.text

    def pop_follow_up(self) -> str | None:
        with self._lock:
            if not self._follow_ups:
                return None
            msg = self._follow_ups.popleft()
        self._emit("steering_applied", {"content": msg.text, "id": msg.id})
        return msg.text

    def take_unapplied(self) -> list[QueuedMessage]:
        with self._lock:
            msgs = sorted((*self._steering, *self._follow_ups), key=lambda i: i.order)
            self._steering.clear()
            self._follow_ups.clear()
            return msgs

    def notify(self, item: dict[str, Any]) -> None:
        with self._lock:
            self._notifications.append(item)

    def pop_notifications(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._defer_steering or (self._active is not None and self._active.cancel_event.is_set()):
                return []
            items = list(self._notifications)
            self._notifications.clear()
            return items

    def pending_notification_count(self) -> int:
        with self._lock:
            return len(self._notifications)

    def clear_notifications(self) -> None:
        with self._lock:
            self._notifications.clear()

    def cancel(self) -> None:
        with self._lock:
            scope = self._reserved or self._active or self._last
            if scope is None:
                scope = self._last = _RunScope(next(self._generations))
            self._pause_requested = False
            if scope.cancel_event.is_set():
                return
            scope.cancel_event.set()
            control, streams, tools, children = scope.run_control, list(scope.model_streams), list(self._active_tools.values()), list(self._children)
        for c in children:
            c.cancel()
        for s in streams:
            s.cancel()
        if control is not None:
            control.request_drain("cancelled")
        for ctx in tools:
            ctx.request_cancel()
        self._emit("run_cancelling", {})

    def register_model_stream(self, stream: Any) -> bool:
        with self._lock:
            if (scope := self._active) is None or scope.cancel_event.is_set():
                return False
            stream.on_closed = lambda closed=stream: self._notify_model_stream_closed(closed)
            if getattr(stream, "closed", False):
                return True
            scope.model_streams.add(stream)
            self._stream_scopes[stream] = scope
            return True

    def unregister_model_stream(self, stream: Any) -> None:
        with self._lock:
            if (scope := self._stream_scopes.pop(stream, None)) is not None:
                scope.model_streams.discard(stream)
            if not stream.closed:
                self._unclosed_streams.add(stream)
            else:
                self._unclosed_streams.discard(stream)
        if stream.closed:
            self._maybe_fire_streams_idle()

    def _notify_model_stream_closed(self, stream: Any) -> None:
        with self._lock:
            self._unclosed_streams.discard(stream)
            if (scope := self._stream_scopes.get(stream)) is not None:
                scope.model_streams.discard(stream)
        self._maybe_fire_streams_idle()

    def _maybe_fire_streams_idle(self) -> None:
        if self.unclosed_model_streams() != 0:
            return
        with self._lock:
            if self._active is not None and any(not i.closed for i in self._active.model_streams):
                return
            hook = self.on_model_streams_idle
        if hook is not None:
            hook()

    def unclosed_model_streams(self) -> int:
        with self._lock:
            self._unclosed_streams = {i for i in self._unclosed_streams if not i.closed}
            return len(self._unclosed_streams)

    def wait_model_streams_closed(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        with self._lock:
            streams, children = list(self._unclosed_streams), list(self._children)
        for child in children:
            if not child.wait_model_streams_closed(max(0.0, deadline - time.monotonic())):
                return False
        for stream in streams:
            if not stream.wait_closed(max(0.0, deadline - time.monotonic())):
                return False
        return self.unclosed_model_streams() == 0

    def _retire_streams(self, scope: _RunScope) -> None:
        for s in scope.model_streams:
            self._stream_scopes.pop(s, None)
            if not s.closed:
                self._unclosed_streams.add(s)
        scope.model_streams.clear()

    def register_tool(self, ctx: ToolCancelContext) -> None:
        with self._lock:
            self._active_tools[ctx.tool_call_id or ctx.token] = ctx

    def unregister_tool(self, ctx: ToolCancelContext) -> None:
        with self._lock:
            self._active_tools.pop(ctx.tool_call_id or ctx.token, None)

    def open_tool_context(self, *, tool_name: str, tool_call_id: str) -> ToolCancelContext:
        with self._lock:
            scope = self._current_scope()
            event = scope.cancel_event if scope is not None else threading.Event()
            ctx = ToolCancelContext(tool_name=tool_name, tool_call_id=tool_call_id, cancel_event=event)
            cancelled = scope is not None and scope.cancel_event.is_set()
            self._active_tools[ctx.tool_call_id or ctx.token] = ctx
        if cancelled:
            ctx.request_cancel()
        set_cancel_context(ctx)
        return ctx

    def close_tool_context(self, ctx: ToolCancelContext) -> None:
        self.unregister_tool(ctx)
        clear_cancel_context()

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._on_control_event is not None:
            try:
                self._on_control_event(event_type, payload)
            except Exception:  # noqa: BLE001
                pass
