"""Expose an async model stream as a sync iterator that another thread can cancel."""

from __future__ import annotations

import asyncio
import atexit
from contextvars import ContextVar, Token, copy_context
import os
import queue
import random
import threading
from typing import Any, AsyncIterator, Callable, Generic, Iterator, Protocol, TypeVar

from tenacity import RetryCallState

T = TypeVar("T")
CANCEL_CLOSE_SECONDS = 5.0
MAX_BUFFERED_CHUNKS = 64


class ModelStreamCancelled(Exception):
    def __init__(self, message: str = "Model stream cancelled", *, closed: bool = True) -> None:
        super().__init__(message)
        self.closed = closed


class ModelStreamInterrupted(Exception):
    """Retryable request or body failure within a streaming LLM call."""


class StreamOwner(Protocol):
    def register_model_stream(self, stream: CancellableStreamBridge[Any]) -> bool: ...
    def unregister_model_stream(self, stream: CancellableStreamBridge[Any]) -> None: ...


_OWNER: ContextVar[StreamOwner | None] = ContextVar("deep_agent_model_stream_owner", default=None)


def set_stream_owner(owner: StreamOwner | None) -> Token[StreamOwner | None]:
    return _OWNER.set(owner)


def reset_stream_owner(token: Token[StreamOwner | None]) -> None:
    _OWNER.reset(token)


def current_stream_owner() -> StreamOwner | None:
    return _OWNER.get()


class _StreamLoop:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._pid: int | None = None

    def get(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and self._thread is not None and self._thread.is_alive() and self._pid == os.getpid():
                return self._loop
            loop, ready = asyncio.new_event_loop(), threading.Event()
            thread = threading.Thread(target=self._run, args=(loop, ready), name="deep-agent-model-stream", daemon=True)
            thread.start()
            ready.wait()
            self._loop, self._thread, self._pid = loop, thread, os.getpid()
            return loop

    @staticmethod
    def _run(loop: asyncio.AbstractEventLoop, ready: threading.Event) -> None:
        asyncio.set_event_loop(loop)
        loop.call_soon(ready.set)
        try:
            loop.run_forever()
        finally:
            pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
            for t in pending:
                t.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    def in_loop_thread(self) -> bool:
        return self._thread is not None and self._thread is threading.current_thread()

    def shutdown(self, timeout: float = CANCEL_CLOSE_SECONDS) -> bool:
        with self._lock:
            loop, thread = self._loop, self._thread
            self._loop = self._thread = None
        if loop is None or thread is None or not thread.is_alive():
            return True
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:
            pass
        thread.join(timeout)
        return not thread.is_alive()


_LOOP = _StreamLoop()
atexit.register(_LOOP.shutdown)
_LIVE_LOCK = threading.Lock()
_LIVE: set[CancellableStreamBridge[Any]] = set()
_PENDING_CLOSE_TASKS: set[asyncio.Task[Any]] = set()
_CHUNK, _DONE, _ERROR, _CANCELLED, _WAKE = "chunk", "done", "error", "cancelled", "wake"


def live_stream_count() -> int:
    with _LIVE_LOCK:
        return len(_LIVE)


def in_stream_loop_thread() -> bool:
    return _LOOP.in_loop_thread()


def shutdown_stream_loop(timeout: float = CANCEL_CLOSE_SECONDS) -> bool:
    return _LOOP.shutdown(timeout)


class CancellableStreamBridge(Generic[T]):
    """Run one async iterator on the stream loop and hand its items to one sync consumer."""

    def __init__(
        self, factory: Callable[[], AsyncIterator[T]], *,
        max_buffered: int = MAX_BUFFERED_CHUNKS, close_timeout: float = CANCEL_CLOSE_SECONDS,
    ) -> None:
        if max_buffered < 1:
            raise ValueError("max_buffered must be positive")
        self._factory, self._max_buffered, self._close_timeout = factory, max_buffered, close_timeout
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._lock = threading.RLock()
        self._state = "new"
        self._cancel_requested = False
        self._close_timed_out = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task[None] | None = None
        self._slots: asyncio.Semaphore | None = None
        self._closed = threading.Event()
        self.on_closed: Callable[[], None] | None = None

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    def wait_closed(self, timeout: float) -> bool:
        return self._closed.wait(timeout)

    def cancel(self) -> None:
        with self._lock:
            if self._cancel_requested:
                return
            self._cancel_requested = True
            loop = self._loop if self._state == "running" else None
        self._queue.put((_WAKE, None))
        if loop is not None:
            try:
                loop.call_soon_threadsafe(self._cancel_task)
            except RuntimeError:
                pass

    def close(self) -> bool:
        with self._lock:
            if self._state == "new":
                return True
            if self._closed.is_set():
                return True
            if self._close_timed_out:
                return False
            unfinished = self._state == "running"
        if unfinished:
            self.cancel()
        closed = self._closed.wait(self._close_timeout)
        if not closed:
            with self._lock:
                self._close_timed_out = True
        return closed

    def _wait_closed_once(self) -> bool:
        closed = self._closed.wait(self._close_timeout)
        if not closed:
            with self._lock:
                self._close_timed_out = True
        return closed

    def iter_chunks(self) -> Iterator[T]:
        self._start()
        try:
            while True:
                kind, value = self._queue.get()
                if kind == _DONE:
                    self._wait_closed_once()
                    return
                if kind == _ERROR and not self._cancel_requested:
                    self._wait_closed_once()
                    raise value
                if self._cancel_requested or kind in (_CANCELLED, _ERROR, _WAKE):
                    closed = self._wait_closed_once()
                    msg = "Model stream cancelled" if closed else "Model stream cancelled, but the HTTP request did not confirm it closed"
                    raise ModelStreamCancelled(msg, closed=closed)
                self._release_slot()
                yield value
        finally:
            self.close()

    def _run_close_hook(self) -> None:
        if self.on_closed is not None:
            try:
                self.on_closed()
            except Exception:
                pass

    def _start(self) -> None:
        cancelled_early = False
        with self._lock:
            if self._state != "new":
                raise RuntimeError("A model stream bridge can only be iterated once")
            if self._cancel_requested:
                self._state = "finished"
                self._closed.set()
                cancelled_early = True
            else:
                self._loop = loop = _LOOP.get()
                self._state = "running"
                with _LIVE_LOCK:
                    _LIVE.add(self)
                try:
                    loop.call_soon_threadsafe(self._create_task, copy_context())
                except RuntimeError as exc:
                    self._finish()
                    self._queue.put((_ERROR, exc))
        if cancelled_early:
            self._run_close_hook()
            self._queue.put((_CANCELLED, None))

    def _create_task(self, context: Any) -> None:
        assert self._loop is not None
        if self._cancel_requested:
            self._queue.put((_CANCELLED, None))
            self._finish()
            return
        self._slots = asyncio.Semaphore(self._max_buffered)
        self._task = self._loop.create_task(self._pump(), context=context)
        self._task.add_done_callback(lambda _: self._finish())

    def _cancel_task(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def _release_slot(self) -> None:
        if self._loop is not None and self._slots is not None:
            try:
                self._loop.call_soon_threadsafe(self._slots.release)
            except RuntimeError:
                pass

    def _finish(self) -> None:
        with self._lock:
            self._state = "finished"
        with _LIVE_LOCK:
            _LIVE.discard(self)
        self._closed.set()
        self._run_close_hook()

    async def _pump(self) -> None:
        assert self._slots is not None
        iterator: AsyncIterator[T] | None = None
        outcome: tuple[str, Any] = (_DONE, None)
        try:
            iterator = self._factory()
            async for item in iterator:
                await self._slots.acquire()
                self._queue.put((_CHUNK, item))
        except asyncio.CancelledError:
            outcome = (_CANCELLED, None)
        except BaseException as exc:  # noqa: BLE001
            outcome = (_ERROR, exc)
        finally:
            if (aclose := getattr(iterator, "aclose", None)) is not None:
                try:
                    await asyncio.wait_for(aclose(), timeout=2.0)
                except BaseException:  # noqa: BLE001
                    pass
            self._queue.put(outcome)


def stream_retry_state(error: Exception, attempt: int) -> RetryCallState:
    state = RetryCallState(None, None, (), {})
    state.attempt_number = attempt
    state.set_exception((type(error), error, error.__traceback__))
    return state


def wait_for_stream_retry(attempt: int) -> None:
    async def wait() -> AsyncIterator[None]:
        await asyncio.sleep(stream_retry_delay(attempt))
        yield None

    bridge, owner = CancellableStreamBridge(wait), current_stream_owner()
    if owner is not None and not owner.register_model_stream(bridge):
        raise ModelStreamCancelled()
    try:
        list(bridge.iter_chunks())
    finally:
        if owner is not None:
            owner.unregister_model_stream(bridge)


def stream_retry_delay(attempt: int) -> float:
    return min(0.5 * 2 ** min(attempt, 4), 8.0) * random.uniform(0.8, 1.2)


def _track_close_task(loop: asyncio.AbstractEventLoop, coro: Any) -> None:
    task = loop.create_task(coro)
    _PENDING_CLOSE_TASKS.add(task)
    task.add_done_callback(_PENDING_CLOSE_TASKS.discard)


def close_model_http_clients(model: Any, timeout: float = CANCEL_CLOSE_SECONDS) -> None:
    if (client := getattr(model, "http_client", None)) is not None:
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass
    if (async_client := getattr(model, "http_async_client", None)) is None:
        return
    if getattr(async_client, "is_closed", False):
        return
    if in_stream_loop_thread():
        with _LOOP._lock:
            loop = _LOOP._loop
        if loop is not None and not loop.is_closed():
            _track_close_task(loop, async_client.aclose())
        return
    with _LOOP._lock:
        existing_loop = _LOOP._loop
    if existing_loop is None or existing_loop.is_closed():
        state = getattr(async_client, "_state", None)
        if state is not None and getattr(state, "name", "") == "UNOPENED":
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not None and not running.is_closed():
            _track_close_task(running, async_client.aclose())
            return
    try:
        asyncio.run_coroutine_threadsafe(async_client.aclose(), _LOOP.get()).result(timeout)
    except Exception:  # noqa: BLE001
        pass
