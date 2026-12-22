"""Exclusive thread ownership for one session database (flock or in-process)."""

from __future__ import annotations

import fcntl
import hashlib
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Generic, TypeVar
from weakref import WeakKeyDictionary, ref

from agent.core.io_atomic import open_private_dir


WAIT_POLL_SECONDS = 0.05
_L = TypeVar("_L", "SessionLease", "InProcessSessionLease")


class SessionLockBusyError(RuntimeError):
    """The thread is already owned by another runner or process."""


class SessionLease:
    """Ownership of one persisted thread; ``release`` is idempotent."""

    def __init__(self, thread_id: str, handle: Any, on_release: Callable[["SessionLease"], None]) -> None:
        self._thread_id = thread_id
        self._handle = handle
        self._on_release = on_release
        self._released = False
        self._lock = threading.Lock()

    @property
    def thread_id(self) -> str:
        return self._thread_id

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            try:
                try:
                    fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
                finally:
                    self._handle.close()
            finally:
                self._on_release(self)

    def fileno(self) -> int:
        return self._handle.fileno()


class InProcessSessionLease:
    """Ownership of one in-memory thread; ``release`` is idempotent."""

    def __init__(
        self,
        thread_id: str,
        owners: dict[str, "ref[InProcessSessionLease]"],
        on_release: Callable[["InProcessSessionLease"], None] | None = None,
    ) -> None:
        self._thread_id = thread_id
        self._owners = owners
        self._on_release = on_release
        self._released = False

    @property
    def thread_id(self) -> str:
        return self._thread_id

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        with _IN_PROCESS_GUARD:
            if self._released:
                return
            self._released = True
            held = self._owners.get(self._thread_id)
            if held is not None and held() is self:
                del self._owners[self._thread_id]
        if self._on_release is not None:
            self._on_release(self)


class _BaseLockManager(Generic[_L]):
    def __init__(self) -> None:
        self._mutex = threading.Lock()
        self._leases: dict[str, ref[_L]] = {}
        self._closed = False

    def try_acquire(self, thread_id: str) -> _L | None:
        raise NotImplementedError

    def wait_acquire(
        self,
        thread_id: str,
        *,
        cancelled: Callable[[], bool] | None = None,
        poll_seconds: float = WAIT_POLL_SECONDS,
    ) -> _L | None:
        while True:
            if cancelled is not None and cancelled():
                return None
            lease = self.try_acquire(thread_id)
            if lease is not None:
                if cancelled is not None and cancelled():
                    lease.release()
                    return None
                return lease
            time.sleep(poll_seconds)

    def close(self) -> None:
        """Release every lease acquired through this manager; idempotent."""
        with self._mutex:
            self._closed = True
            leases = [item() for item in self._leases.values()]
            self._leases.clear()
        for lease in leases:
            if lease is not None:
                lease.release()

    def _track(self, lease: _L) -> _L | None:
        with self._mutex:
            if self._closed:
                should_release = True
            else:
                self._leases[lease.thread_id] = ref(lease)
                should_release = False
        if should_release:
            lease.release()
            return None
        return lease

    def _forget(self, lease: _L) -> None:
        with self._mutex:
            held = self._leases.get(lease.thread_id)
            if held is not None and held() is lease:
                del self._leases[lease.thread_id]


class SessionLockManager(_BaseLockManager[SessionLease]):
    """flock-backed thread ownership beside one session database."""

    def __init__(self, database: Path) -> None:
        super().__init__()
        self._root = database.parent / f"{database.name}.locks"
        fd = open_private_dir(self._root, mode=0o700, create=True)
        os.close(fd)

    def lock_path(self, thread_id: str) -> Path:
        return self._root / f"{hashlib.sha256(thread_id.encode('utf-8')).hexdigest()}.lock"

    def try_acquire(self, thread_id: str) -> SessionLease | None:
        with self._mutex:
            if self._closed:
                return None
        fd = os.open(
            self.lock_path(thread_id),
            os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | os.O_CLOEXEC,
            0o600,
        )
        try:
            handle = os.fdopen(fd, "r+b")
        except BaseException:
            os.close(fd)
            raise
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            return None
        except BaseException:
            handle.close()
            raise
        try:
            os.fchmod(handle.fileno(), 0o600)
        except OSError:
            pass
        return self._track(SessionLease(thread_id, handle, self._forget))


_IN_PROCESS_GUARD = threading.Lock()
_IN_PROCESS_OWNERS: "WeakKeyDictionary[Any, dict[str, ref[InProcessSessionLease]]]" = WeakKeyDictionary()


class InProcessSessionLockManager(_BaseLockManager[InProcessSessionLease]):
    """Guards threads shared through one checkpointer object within this process."""

    def __init__(self, checkpointer: Any) -> None:
        super().__init__()
        self._checkpointer = checkpointer

    def try_acquire(self, thread_id: str) -> InProcessSessionLease | None:
        with self._mutex:
            if self._closed:
                return None
        if self._checkpointer is None:
            return InProcessSessionLease(thread_id, {})
        with _IN_PROCESS_GUARD:
            owners = _IN_PROCESS_OWNERS.setdefault(self._checkpointer, {})
            held = owners.get(thread_id)
            if held is not None:
                lease = held()
                if lease is not None and not lease.released:
                    return None
            lease = InProcessSessionLease(thread_id, owners, self._forget)
            owners[thread_id] = ref(lease)
        return self._track(lease)
