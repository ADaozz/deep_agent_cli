"""Admission and lifetime tracking; the parent owns all shared resources."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Literal
from uuid import uuid4

from agent.runtime.control import RunController

TaskStatus = Literal["running", "completed", "failed", "cancelled"]
TaskMode = Literal["sync", "background"]
FINISHED_TASK_LIMIT = 50
STREAM_CLOSE_WAIT = 5.0


@dataclass(eq=False)
class TaskRecord:
    run_id: str
    parent_run_id: str
    tool_call_id: str
    description: str
    depth: int
    mode: TaskMode
    controller: RunController
    status: TaskStatus = "running"
    result: str | None = None
    elapsed_seconds: float | None = None
    discarded: bool = False
    report_cancel: bool = False
    done: threading.Event = field(default_factory=threading.Event, repr=False)
    thread: threading.Thread | None = field(default=None, repr=False)


def _task_snapshot(task: TaskRecord) -> dict[str, Any]:
    return {
        "run_id": task.run_id, "parent_run_id": task.parent_run_id, "tool_call_id": task.tool_call_id,
        "depth": task.depth, "description": task.description, "mode": task.mode,
        "status": task.status, "elapsed_seconds": task.elapsed_seconds, "result": task.result,
    }


class SubAgentManager:
    def __init__(self, parent: RunController, *, max_concurrent: int, max_total: int) -> None:
        self.parent, self.max_concurrent, self.max_total = parent, max_concurrent, max_total
        self._lock = threading.RLock()
        self._active: dict[str, RunController] = {}
        self._closing: dict[str, RunController] = {}
        self._parents: dict[str, str] = {}
        self._owners: dict[str, RunController] = {}
        self._tasks: dict[str, TaskRecord] = {}
        self.log_store: object | None = None

    @property
    def active_count(self) -> int:
        with self._lock:
            return self._occupied()

    def set_limits(self, *, max_concurrent: int, max_total: int) -> None:
        with self._lock:
            self.max_concurrent, self.max_total = max_concurrent, max_total

    def capacity_snapshot(self, parent_id: str) -> dict[str, int]:
        with self._lock:
            direct, occupied = self._occupied_children(parent_id), self._occupied()
            return {
                "direct_children": direct, "max_concurrent": self.max_concurrent,
                "tree_occupied": occupied, "max_total": self.max_total,
                "available": max(0, min(self.max_concurrent - direct, self.max_total - occupied)),
            }

    def active_children(self, parent_id: str) -> int:
        with self._lock:
            return self._occupied_children(parent_id)

    def _occupied(self) -> int:
        return len(self._active) + len(self._closing)

    def _occupied_children(self, parent_id: str) -> int:
        return sum(1 for v in self._parents.values() if v == parent_id)

    def _reclaim_one(self, run_id: str, child: RunController, owner: RunController) -> bool:
        owner.unregister_child(child)
        occupied: int | None = None
        with self._lock:
            if self._closing.pop(run_id, None) is not None:
                self._parents.pop(run_id, None)
                self._owners.pop(run_id, None)
                occupied = self._occupied()
        if occupied is not None:
            self.parent._emit("subagents_changed", {"count": occupied})
            return True
        return False

    def reap_closed(self) -> int:
        with self._lock:
            items = [(rid, self._closing[rid], self._owners.get(rid, self.parent)) for rid in list(self._closing)]
        return sum(1 for rid, child, owner in items if child.wait_model_streams_closed(0.0) and self._reclaim_one(rid, child, owner))

    def admit(self, parent_id: str, owner: RunController | None = None) -> tuple[str, RunController]:
        if not isinstance(parent_id, str) or not parent_id.strip():
            raise ValueError("Subagent parent_id must be a non-empty string")
        owner = owner or self.parent
        self.reap_closed()
        with self._lock:
            if self.parent.cancel_requested:
                raise RuntimeError("Parent run cancelled")
            if owner.cancel_requested:
                raise RuntimeError("Owning agent cancelled")
            if self._occupied() >= self.max_total:
                raise RuntimeError(f"Subagent total concurrency limit ({self.max_total}) reached")
            if self._occupied_children(parent_id) >= self.max_concurrent:
                raise RuntimeError(f"Subagent per-parent concurrency limit ({self.max_concurrent}) reached for parent {parent_id}")
            run_id, child = uuid4().hex, RunController()
            child.session_id = run_id
            child.begin_run()
            child.on_model_streams_idle = self.reap_closed
            owner.register_child(child)
            self._active[run_id], self._parents[run_id], self._owners[run_id] = child, parent_id, owner
            occupied = self._occupied()
        self.parent._emit("subagents_changed", {"count": occupied})
        return run_id, child

    def release(self, run_id: str) -> None:
        with self._lock:
            child, owner = self._active.get(run_id), self._owners.get(run_id, self.parent)
        if child is None:
            self.reap_closed()
            return
        child.cancel()
        child.end_run()
        with self._lock:
            if self._active.pop(run_id, None) is None:
                return
            self._closing[run_id] = child
            occupied = self._occupied()
        self.parent._emit("subagents_changed", {"count": occupied})
        if child.wait_model_streams_closed(STREAM_CLOSE_WAIT):
            self._reclaim_one(run_id, child, owner)
        else:
            self.reap_closed()

    def drop_task(self, run_id: str) -> None:
        with self._lock:
            self._tasks.pop(run_id, None)

    @contextmanager
    def running(self, parent_id: str, owner: RunController | None = None):
        run_id, child = self.admit(parent_id, owner)
        try:
            yield run_id, child
        finally:
            self.release(run_id)

    def track(self, task: TaskRecord) -> None:
        with self._lock:
            self._tasks[task.run_id] = task
            self._prune_finished()

    def open_record(
        self, *, run_id: str, parent_run_id: str, description: str, tool_call_id: str,
        controller: RunController, mode: TaskMode, depth: int,
    ) -> TaskRecord:
        with self._lock:
            if (existing := self._tasks.get(run_id)) is not None:
                return existing
            task = TaskRecord(run_id, parent_run_id, tool_call_id, description, depth, mode, controller)
            self._tasks[run_id] = task
            self._prune_finished()
            return task

    def _prune_finished(self) -> None:
        finished = [t for t in self._tasks.values() if t.status != "running"]
        for item in finished[: max(0, len(finished) - FINISHED_TASK_LIMIT)]:
            del self._tasks[item.run_id]

    def record_terminal(self, run_id: str, status: str, result: str, elapsed_seconds: float | None, *, emit_notify: bool = True) -> dict[str, Any] | None:
        notice: dict[str, Any] | None = None
        with self._lock:
            task = self._tasks.get(run_id)
            if task is None or task.discarded or task.done.is_set():
                return None
            task.status, task.result = status, result  # type: ignore[assignment]
            if elapsed_seconds is not None:
                task.elapsed_seconds = elapsed_seconds
            notify = task.mode == "background" and not task.discarded and (status != "cancelled" or task.report_cancel)
            task.done.set()
            if notify:
                notice = {"run_id": task.run_id, "tool_call_id": task.tool_call_id, "parent_run_id": task.parent_run_id, "status": status, "content": result}
        if notice is not None and emit_notify:
            self.parent.notify(notice)
        return notice

    def task(self, run_id: str, parent: str) -> TaskRecord | None:
        with self._lock:
            found = self._tasks.get(run_id)
        return found if found is not None and found.parent_run_id == parent else None

    def tasks_for(self, parent: str, run_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            return [_task_snapshot(t) for t in self._tasks.values() if t.parent_run_id == parent and (run_id is None or t.run_id == run_id)]

    def background_task(self, run_id: str, parent: str) -> TaskRecord | None:
        found = self.task(run_id, parent)
        return found if found is not None and found.mode == "background" else None

    def background_tasks(self, parent: str | None = None) -> list[TaskRecord]:
        with self._lock:
            return [t for t in self._tasks.values() if t.mode == "background" and (parent is None or t.parent_run_id == parent)]

    @property
    def background_count(self) -> int:
        with self._lock:
            return sum(t.mode == "background" and t.status == "running" for t in self._tasks.values())

    def cancel(self, run_id: str, parent: str) -> TaskRecord | None:
        to_cancel: RunController | None = None
        with self._lock:
            found = self._tasks.get(run_id)
            task = found if (found is not None and found.parent_run_id == parent and found.mode == "background") else None
            if task is not None and task.status == "running" and not task.done.is_set():
                task.report_cancel, to_cancel = True, task.controller
        if to_cancel is not None:
            to_cancel.cancel()
        return task

    def cancel_all(self, *, wait: float | None = None, discard: bool = False) -> bool:
        with self._lock:
            tasks = [t for t in self._tasks.values() if t.mode == "background"]
            for t in tasks:
                t.report_cancel = False
                if discard:
                    t.discarded = True
                    self._tasks.pop(t.run_id, None)
        running = [t for t in tasks if t.status == "running"]
        for t in running:
            t.controller.cancel()
        if wait is None:
            return not running
        deadline = time.monotonic() + wait
        for t in running:
            if t.thread is not None and t.thread is not threading.current_thread():
                t.thread.join(max(0.0, deadline - time.monotonic()))
        return not any(t.thread is not None and t.thread.is_alive() for t in running)
