"""Run one delegated task in a fresh Context so child callbacks/state stay isolated."""

from __future__ import annotations

import asyncio
from contextvars import Context
import json
import logging
import threading
from time import monotonic
from typing import Any, Callable

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableConfig

from agent.execution.ownership import reset_root_session_id, root_session_id, set_root_session_id
from agent.models.messages import final_answer, visible_text
from agent.models.stream_lifecycle import set_stream_owner
from agent.runtime.auto_approval import delegating_user_request
from agent.runtime.cancellation import get_cancel_context, set_output_emitter
from agent.runtime.contracts import observation_scope
from agent.runtime.graph_execution import run_segment
from agent.sessions.transcript import classify_tool_result
from agent.subagents.log_store import SubAgentLogStore
from agent.subagents.manager import SubAgentManager, TaskRecord
from agent.tools.catalog import DELEGATION_TOOLS

SUMMARY_LIMIT = 1000
COMMAND_LIMIT = 300
ERROR_LIMIT = 240
REASON_LIMIT = 160
AINVOKE_CANCEL_WAIT = 5.0
LOG = logging.getLogger(__name__)


def _brief(value: str, limit: int) -> str:
    text = " ".join(value.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _error_reason(error: BaseException, redact: Callable[[str], str] | None = None) -> str:
    text = str(error) or type(error).__name__
    return _brief(redact(text) if redact is not None else text, ERROR_LIMIT)


def _active_task_call_id() -> str:
    ctx = get_cancel_context()
    return (ctx.tool_call_id or "") if ctx is not None and ctx.tool_name in DELEGATION_TOOLS else ""


def _task_message(content: str, status: str, *, run_id: str = "", result: str = "") -> AIMessage:
    return AIMessage(content=content, additional_kwargs={"status": status, "run_id": run_id, "result": result})


def _error_category(text: str, exit_code: Any) -> str:
    from agent.core.error_taxonomy import classify_error_category

    return classify_error_category(text if isinstance(text, str) else "", exit_code if type(exit_code) is int else None)


class LogCallback(BaseCallbackHandler):
    """Record tool operations and outcomes, never model or raw output data."""

    def __init__(self, write: Callable[..., None], redact: Callable[[str], str] | None = None) -> None:
        self.write = write
        self._redact = redact or (lambda v: v)
        self._lock = threading.Lock()
        self._tools: dict[Any, tuple[str, float]] = {}
        self.tool_count = 0

    def _brief(self, value: str, limit: int) -> str:
        return _brief(self._redact(value), limit)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        self.write("model_error", reason=_error_reason(error, self._redact))

    def on_tool_start(self, serialized: dict, input_str: str, **kwargs: Any) -> None:
        name = (serialized or {}).get("name") or "tool"
        args = kwargs.get("inputs")
        if not isinstance(args, dict):
            try:
                args = json.loads(input_str)
            except (ValueError, TypeError):
                args = {}
        if not isinstance(args, dict):
            args = {}
        op: dict[str, Any] = {}
        if name == "execute":
            if isinstance(cmd := args.get("command"), str):
                op["command"] = self._brief(cmd, COMMAND_LIMIT)
        else:
            for key in ("file_path", "path", "directory", "query"):
                if isinstance(target := args.get(key), str):
                    op["query" if key == "query" else "target"] = self._brief(target, COMMAND_LIMIT)
                    break
        with self._lock:
            self._tools[kwargs.get("run_id")] = (name, monotonic())
            self.tool_count += 1
        self.write("tool_start", tool_name=name, tool_run_id=str(kwargs.get("run_id") or ""), **op)

    def _finish_tool(self, kwargs: dict) -> dict[str, Any]:
        with self._lock:
            name, started = self._tools.pop(kwargs.get("run_id"), ("tool", monotonic()))
        return {"tool_name": name, "tool_run_id": str(kwargs.get("run_id") or ""), "elapsed_seconds": round(max(0.0, monotonic() - started), 3)}

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        result = self._finish_tool(kwargs)
        artifact = art if isinstance(art := getattr(output, "artifact", None), dict) else {}
        exit_code, termination = artifact.get("exit_code"), artifact.get("termination_reason")
        raw_content = getattr(output, "content", output if isinstance(output, str) else "")
        content = raw_content if isinstance(raw_content, str) else ""
        outcome = classify_tool_result(status=str(getattr(output, "status", "") or ""), content=content, name=str(result["tool_name"] or ""), artifact=artifact)
        failed = outcome != "success"
        result["status"] = {"cancelled": "cancelled", "failed": "failed"}.get(outcome, "completed")
        if type(exit_code) is int:
            result["exit_code"] = exit_code
        if result["tool_name"] == "execute" and isinstance(lp := artifact.get("agent_log_path") or artifact.get("host_log_path"), str):
            result["log_path"] = self._brief(lp, COMMAND_LIMIT)
        result["summary"] = "Tool failed" if failed else "Completed"
        if failed:
            reason = str(termination) if termination else (f"Command exited with code {exit_code}" if type(exit_code) is int else (content.splitlines()[0] if content else "Tool returned an error"))
            result["reason"] = self._brief(reason, ERROR_LIMIT)
            result["error_category"] = _error_category(content, exit_code)
        self.write("tool_finish", **result)

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
        reason = _error_reason(error, self._redact)
        self.write("tool_error", **self._finish_tool(kwargs), status="failed", reason=reason, error_category=_error_category(reason, None))


class SubAgentRuntime(Runnable):
    def __init__(
        self, manager: SubAgentManager, store: SubAgentLogStore, prepare: Callable,
        model_name: str, effort: str = "default", *, child_depth: int = 1, owner_controller: Any | None = None,
    ) -> None:
        self.manager, self.store, self.prepare = manager, store, prepare
        self.model_name, self.effort, self.child_depth = model_name, effort, child_depth
        self.owner_controller = owner_controller if owner_controller is not None else manager.parent

    def _borrow_environment(self) -> Any:
        snapshot = getattr(getattr(self.manager.parent, "environment_cache", None), "snapshot", None)
        if snapshot is None:
            return None
        from agent.execution.environment import EnvironmentCache, set_environment_cache

        return set_environment_cache(EnvironmentCache(snapshot=snapshot))

    def invoke(self, input: dict, config: RunnableConfig | None = None, **kwargs: Any) -> dict:
        return self._invoke_tracked({"cancel": threading.Event()}, input, config, **kwargs)

    def _invoke_tracked(self, call: dict[str, Any], input: dict, config: RunnableConfig | None = None, **kwargs: Any) -> dict:
        parent = str((config or {}).get("configurable", {}).get("thread_id", ""))
        if not parent:
            from langgraph.config import get_config

            parent = str(get_config().get("configurable", {}).get("thread_id", ""))
        if not parent:
            return {"messages": [_task_message("Subagent failed: parent session ID unavailable", "failed")]}
        cancel, tool_call_id, root_sid = call.get("cancel"), _active_task_call_id(), root_session_id() or parent
        try:
            with self.manager.running(parent, self.owner_controller) as (run_id, controller):
                call["controller"] = controller
                if isinstance(cancel, threading.Event) and cancel.is_set():
                    controller.cancel()
                controller.approval_user_request = delegating_user_request.get()
                return Context().run(self._run, input, parent, run_id, controller, observation_scope.get(), tool_call_id, root_sid)
        except Exception as exc:
            return {"messages": [_task_message(f"Subagent failed: {_error_reason(exc, self.store._redact)}", "failed")]}

    async def ainvoke(self, input: dict, config: RunnableConfig | None = None, **kwargs: Any) -> dict:
        call: dict[str, Any] = {"controller": None, "cancel": threading.Event()}
        op = asyncio.create_task(asyncio.to_thread(self._invoke_tracked, call, input, config, **kwargs))
        try:
            return await asyncio.shield(op)
        except asyncio.CancelledError:
            if isinstance(c := call["cancel"], threading.Event):
                c.set()
            loop = asyncio.get_running_loop()
            deadline = loop.time() + AINVOKE_CANCEL_WAIT
            while call["controller"] is None and not op.done() and loop.time() < deadline:
                await asyncio.sleep(0.01)
            if call["controller"] is not None:
                call["controller"].cancel()
            try:
                await asyncio.wait_for(asyncio.shield(op), timeout=max(0.0, deadline - loop.time()))
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
            raise

    def start_background(self, description: str, parent: str, tool_call_id: str) -> TaskRecord:
        run_id, controller = self.manager.admit(parent, self.owner_controller)
        task: TaskRecord | None = None
        try:
            controller.background_leaf = True
            controller.approval_user_request = delegating_user_request.get()
            task = TaskRecord(run_id, parent, tool_call_id, description, self.child_depth, "background", controller)
            scope, root_sid = observation_scope.get(), root_session_id() or parent

            def work() -> None:
                pending_notice: dict[str, Any] | None = None
                try:
                    Context().run(self._run, {"messages": [HumanMessage(content=description)]}, parent, run_id, controller, scope, tool_call_id, root_sid, _deferred_notice=lambda n: None)
                except BaseException as exc:  # noqa: BLE001
                    if not task.done.is_set() and not task.discarded:
                        pending_notice = self.manager.record_terminal(
                            run_id, "cancelled" if controller.cancel_requested else "failed",
                            _error_reason(exc, self.store._redact), None, emit_notify=False,
                        )
                status, content = task.status, task.result
                deferred = getattr(task, "_pending_notice", None)
                if deferred is not None:
                    pending_notice = deferred
                    task._pending_notice = None  # type: ignore[attr-defined]
                try:
                    self.manager.release(run_id)
                finally:
                    if not task.discarded:
                        if pending_notice is not None:
                            self.manager.parent.notify(pending_notice)
                        self.manager.parent._emit("subagent_finished", {"run_id": run_id, "tool_call_id": tool_call_id, "parent_run_id": parent, "status": status, "content": content})

            task.thread = threading.Thread(target=work, name=f"subagent-{run_id[:8]}", daemon=True)
            self.manager.track(task)
            task.thread.start()
        except BaseException:
            if task is not None:
                task.discarded = True
            self.manager.release(run_id)
            if task is not None:
                self.manager.record_terminal(run_id, "failed", "Failed to start background thread", None)
                self.manager.drop_task(run_id)
            raise
        return task

    def _run(self, input: dict, parent: str, run_id: str, controller: Any, scope=None, tool_call_id: str = "", root_sid: str = "", *, _deferred_notice: Any = None) -> dict:
        started = monotonic()
        description = visible_text(input["messages"][-1])
        redacted, published = self.store._redact(description), False
        record = self.manager.open_record(run_id=run_id, parent_run_id=parent, description=description, tool_call_id=tool_call_id, controller=controller, mode="sync", depth=self.child_depth)

        def publish(status: str, *, reason: str = "", result: str = "") -> None:
            if record.discarded:
                return
            payload: dict[str, Any] = {
                "run_id": run_id, "parent_run_id": parent, "depth": self.child_depth, "description": redacted,
                "status": status, "tool_call_id": tool_call_id, "elapsed_seconds": round(max(0.0, monotonic() - started), 3),
            }
            if reason and status in {"failed", "cancelled"}:
                payload["reason"] = _brief(self.store._redact(reason), REASON_LIMIT)
            if result and status in {"completed", "failed", "cancelled"}:
                payload["result"] = self.store._redact(result)
            self.manager.parent._emit("subagent_update", payload)

        def write(event: str, **payload: Any) -> None:
            try:
                self.store.append(parent, run_id, event, model=self.model_name, **payload)
            except Exception:
                LOG.exception("Subagent log write failed")
            if record.discarded:
                return
            if scope and event in {"tool_start", "tool_finish", "tool_error"}:
                fields = {k: payload[k] for k in ("tool_name", "tool_run_id", "status", "elapsed_seconds", "exit_code", "error_category") if k in payload}
                self.manager.parent._emit("companion_tool", dict(scope=scope, phase=event, agent=run_id, model=self.model_name, effort=self.effort, **fields))
            if published and event in {"tool_start", "tool_finish", "tool_error"}:
                publish("running")

        brief = lambda v, lim: _brief(self.store._redact(v), lim)
        set_stream_owner(controller)
        set_output_emitter(None)
        root_token = set_root_session_id(root_sid or parent)
        callback = LogCallback(write, self.store._redact)
        prepared, env_token = None, None
        status, summary, summary_truncated, content, saw_error, messages_seen = "failed", "", False, "", False, []
        try:
            write("start", status="running", description=brief(description, SUMMARY_LIMIT), description_truncated=len(" ".join(description.split())) > SUMMARY_LIMIT, mode=record.mode, parent_run_id=parent, tool_call_id=tool_call_id, depth=record.depth)
            publish("running")
            published = True
            try:
                if controller.cancel_requested:
                    raise RuntimeError("Cancelled by parent")
                prepared = self.prepare(controller)
                if controller.cancel_requested:
                    raise RuntimeError("Cancelled by parent")

                def on_chunk(final: Any) -> None:
                    if not isinstance(final, dict):
                        return
                    for msg in reversed(final.get("messages", [])):
                        if not isinstance(msg, ToolMessage):
                            break
                        if msg.artifact == {"auto_approval": "requires_parent_approval"}:
                            raise RuntimeError(f"{msg.name} ({msg.tool_call_id}): {msg.content}")
                    if final.get("__interrupt__"):
                        raise RuntimeError("Subagents cannot request user interaction")
                    messages_seen[:] = list(final.get("messages") or [])

                env_token = self._borrow_environment()
                stop = run_segment(
                    prepared.graph, {"messages": input["messages"][-1:]},
                    {"configurable": {"thread_id": run_id, "checkpoint_ns": ""}, "callbacks": [callback]},
                    run_control=controller.run_control, stream_mode="values", durability=None,
                    on_chunk=on_chunk, cancel_requested=lambda: controller.cancel_requested,
                )
                if stop.kind == "raised":
                    raise RuntimeError("Cancelled by parent") if (stop.error is None or controller.cancel_requested) else stop.error
                if controller.cancel_requested:
                    raise RuntimeError("Cancelled by parent")
                if not (answer := final_answer(messages_seen)):
                    raise RuntimeError("Subagent did not produce a final answer")
                content, status, summary = answer, "completed", brief(answer, SUMMARY_LIMIT)
                summary_truncated = len(" ".join(answer.split())) > SUMMARY_LIMIT
            except BaseException as exc:  # noqa: BLE001
                status = "cancelled" if controller.cancel_requested else "failed"
                content = summary = "Cancelled by parent" if controller.cancel_requested else _error_reason(exc, self.store._redact)
                saw_error = True
                if not isinstance(exc, Exception):
                    elapsed = round(max(0.0, monotonic() - started), 3)
                    notice = self.manager.record_terminal(run_id, status, content, elapsed, emit_notify=_deferred_notice is None)
                    if _deferred_notice is not None and notice is not None:
                        record._pending_notice = notice  # type: ignore[attr-defined]
                    try:
                        write("error", status=status, reason=summary)
                        write(
                            "finish", status=status, elapsed_seconds=elapsed, tool_count=callback.tool_count,
                            mode=record.mode, parent_run_id=parent, tool_call_id=tool_call_id,
                            depth=record.depth, description=brief(description, SUMMARY_LIMIT), result=content,
                        )
                    except Exception:
                        LOG.exception("Subagent log write failed")
                    raise
            if status != "completed" and controller.cancel_requested:
                status = "cancelled"
                if not content:
                    content = summary = "Cancelled by parent"
            elapsed = round(max(0.0, monotonic() - started), 3)
            notice = self.manager.record_terminal(run_id, status, content, elapsed, emit_notify=_deferred_notice is None)
            if _deferred_notice is not None and notice is not None:
                record._pending_notice = notice  # type: ignore[attr-defined]
            try:
                if saw_error:
                    write("error", status=status, reason=summary)
                fields: dict[str, Any] = {
                    "status": status, "elapsed_seconds": elapsed, "tool_count": callback.tool_count,
                    "mode": record.mode, "parent_run_id": parent, "tool_call_id": tool_call_id,
                    "depth": record.depth, "description": brief(description, SUMMARY_LIMIT),
                }
                if summary_truncated:
                    fields.update(result_summary=summary, summary_truncated=True)
                else:
                    fields["result"] = content
                write("finish", **fields)
            except Exception:
                LOG.exception("Subagent log write failed")
            try:
                publish(status, reason=summary if status in {"failed", "cancelled"} else "", result=content)
            except Exception:
                LOG.exception("Subagent status publish failed")
            published = False
            return {"messages": [_task_message(content, status, run_id=run_id, result=content)]}
        finally:
            for label, fn in (
                ("root session", lambda: reset_root_session_id(root_token)),
                ("execution", lambda: (ib.cleanup_executions(run_id) if (ib := __import__("agent.execution.ports", fromlist=["interactive_backend"]).interactive_backend(getattr(prepared, "backend", None))) is not None else None)),
                ("environment", lambda: (__import__("agent.execution.environment", fromlist=["reset_environment_cache"]).reset_environment_cache(env_token) if env_token is not None else None)),
                ("model client", lambda: (
                    (
                        (
                            __import__("agent.models.stream_lifecycle", fromlist=["close_model_http_clients"]).close_model_http_clients(prepared.model)
                            if getattr(prepared, "owns_model_clients", False)
                            else None
                        ),
                        [
                            __import__("agent.models.stream_lifecycle", fromlist=["close_model_http_clients"]).close_model_http_clients(m)
                            for m in getattr(prepared, "owned_extra_models", ())
                        ],
                    )
                    if prepared is not None
                    else None
                )),
            ):
                try:
                    fn()
                except Exception:
                    LOG.exception("Subagent %s cleanup failed", label)
