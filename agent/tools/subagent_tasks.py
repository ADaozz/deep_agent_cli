"""Subagent tools. The delegated task is the description; there is no subagent type."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain.tools import ToolRuntime
from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel, Field, ValidationError, model_validator
from pydantic_core import InitErrorDetails

from agent.prompts import read_prompt
from agent.subagents.log_store import SubAgentLogStore
from agent.subagents.manager import SubAgentManager
from agent.subagents.runtime import SubAgentRuntime

_INJECTED = frozenset({"runtime"})
_PREVIEW = 200
_PROMPT_DIR = Path(__file__).parent / "prompts"
_CAPACITY = "Call `read_task()` to read the current subagent capacity."
_DESCRIPTION = "Task description for the subagent."
_BACKGROUND = "False: synchronous. True: background."

READ_TASK_DESCRIPTION = (
    "List direct child tasks, inspect execution logs,\n"
    "retrieve historical results, and check available capacity.\n\n"
    "Background results are delivered automatically.\n"
    "Do not use this tool to poll or wait for completion."
)
CANCEL_TASK_DESCRIPTION = (
    "Request cancellation of a background subagent belonging\n"
    "to the current agent.\n\n"
    "Cancellation does not affect other subagents.\n\n"
    "A successful cancellation request does not mean\n"
    "that the task has already stopped."
)


def start_task_description(*, allow_background: bool) -> str:
    mode = "delegation_root.md" if allow_background else "delegation_sync.md"
    return f"{read_prompt(_PROMPT_DIR / 'delegation.md')}\n\n{read_prompt(_PROMPT_DIR / mode)}\n\n{_CAPACITY}"


def _reject_unknown(cls: type[BaseModel], data: object, *, hint: str) -> object:
    if isinstance(data, dict) and (unknown := sorted({str(k) for k in data} - set(cls.model_fields) - _INJECTED)):
        errors: list[InitErrorDetails] = [
            {"type": "value_error", "loc": (k,), "input": data[k], "ctx": {"error": ValueError(f"Unexpected argument {k!r}; {hint}")}}
            for k in unknown
        ]
        raise ValidationError.from_exception_data(cls.__name__, errors)
    return data


def _parent_id(runtime: ToolRuntime) -> str:
    cfg = getattr(runtime, "config", None) or {}
    if (parent := str((cfg.get("configurable") or {}).get("thread_id") or "")):
        return parent
    from langgraph.config import get_config

    return str(get_config().get("configurable", {}).get("thread_id", ""))


def _preview(text: str) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= _PREVIEW else compact[: _PREVIEW - 1] + "…"


def _pack(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return json.dumps(payload, ensure_ascii=False), payload


def _public_task(fields: dict[str, Any], *, with_result: bool) -> dict[str, Any]:
    depth = fields.get("depth")
    item: dict[str, Any] = {
        "run_id": fields.get("run_id") or "", "parent_run_id": fields.get("parent_run_id") or "",
        "tool_call_id": fields.get("tool_call_id") or "",
        "depth": depth if type(depth) is int and not isinstance(depth, bool) and depth > 0 else 1,
        "description": _preview(str(fields.get("description") or "")),
        "mode": fields.get("mode") or "sync", "status": fields.get("status") or "unconfirmed",
        "elapsed_seconds": fields.get("elapsed_seconds"),
    }
    if with_result:
        if fields.get("summary_truncated"):
            item.update(result_summary=fields.get("result_summary") or "", summary_truncated=True)
        elif fields.get("status") != "running" and fields.get("result") is not None:
            item["result"] = fields.get("result")
    return item


class ReadTaskSchema(BaseModel):
    run_id: str | None = Field(default=None, description="Direct child run to inspect. Omit to list direct children.")
    include_logs: bool = Field(default=False, strict=True, description="When true, include one page of that task's execution log. Requires run_id.")
    offset: int = Field(default=0, strict=True, description="Zero-based page start.")
    limit: int = Field(default=100, strict=True, description="Page size, from 1 to 100.")

    @model_validator(mode="before")
    @classmethod
    def _unknown(cls, data: object) -> object:
        return _reject_unknown(cls, data, hint="only run_id, include_logs, offset, and limit are accepted.")


class CancelTaskSchema(BaseModel):
    run_id: str = Field(description="Background run id belonging to this agent.")

    @model_validator(mode="before")
    @classmethod
    def _unknown(cls, data: object) -> object:
        return _reject_unknown(cls, data, hint="only run_id is accepted.")


class StartTaskSchema(BaseModel):
    description: str = Field(description=_DESCRIPTION)
    run_in_background: bool = Field(default=False, strict=True, description=_BACKGROUND)

    @model_validator(mode="before")
    @classmethod
    def _unknown(cls, data: object) -> object:
        return _reject_unknown(cls, data, hint="put all instructions for the subagent in description.")


class StartTaskSyncSchema(BaseModel):
    description: str = Field(description=_DESCRIPTION)

    @model_validator(mode="before")
    @classmethod
    def _unknown(cls, data: object) -> object:
        return _reject_unknown(cls, data, hint="put all instructions for the subagent in description.")


def build_subagent_tools(
    runtime: SubAgentRuntime | None, manager: SubAgentManager | None, store: SubAgentLogStore,
    *, names: frozenset[str], allow_background: bool,
) -> list[StructuredTool]:
    tools: list[StructuredTool] = []
    if "read_task" in names:
        tools.append(_read_tool(manager, store))
    if "cancel_task" in names:
        tools.append(_cancel_tool(manager))
    if "start_task" in names:
        if runtime is None:
            raise ValueError("start_task requires a subagent runtime")
        tools.append(_start_tool(runtime, allow_background=allow_background))
    return tools


def _start_tool(runtime_: SubAgentRuntime, *, allow_background: bool) -> StructuredTool:
    def start_task(description: str, runtime: ToolRuntime, run_in_background: bool = False) -> tuple[str, dict[str, Any]]:
        if not (text := description.strip()):
            raise ToolException("description is required")
        if run_in_background and not allow_background:
            raise ToolException("background delegation is not available to this agent")
        if not (parent := _parent_id(runtime)):
            raise ToolException("parent session ID unavailable")
        if run_in_background:
            try:
                task = runtime_.start_background(text, parent, str(runtime.tool_call_id or ""))
            except Exception as exc:
                raise ToolException(str(exc)) from exc
            return _pack({"run_id": task.run_id, "mode": "background", "status": "running"})
        msg = runtime_.invoke({"messages": [HumanMessage(content=text)]}, config=runtime.config)["messages"][-1]
        recorded, run_id = msg.additional_kwargs.get("status"), str(msg.additional_kwargs.get("run_id") or "")
        if recorded not in {"completed", "failed", "cancelled"} or not run_id:
            raise ToolException(str(msg.content))
        return _pack({"run_id": run_id, "mode": "sync", "status": recorded, "result": msg.additional_kwargs.get("result", msg.content)})

    return StructuredTool.from_function(
        start_task, name="start_task", description=start_task_description(allow_background=allow_background),
        args_schema=StartTaskSchema if allow_background else StartTaskSyncSchema,
        response_format="content_and_artifact", handle_tool_error=True,
    )


def _read_tool(manager: SubAgentManager | None, store: SubAgentLogStore) -> StructuredTool:
    def read_task(runtime: ToolRuntime, run_id: str | None = None, include_logs: bool = False, offset: int = 0, limit: int = 100) -> tuple[str, dict[str, Any]]:
        if not (parent := _parent_id(runtime)):
            raise ToolException("Parent session ID unavailable")
        if include_logs and not run_id:
            raise ToolException("include_logs requires run_id")
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise ToolException("offset must be non-negative and limit must be 1..100")

        def finish(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            if manager is not None:
                payload["capacity"] = manager.capacity_snapshot(parent)
            return _pack(payload)

        try:
            if run_id is None:
                live = manager.tasks_for(parent) if manager is not None else []
                by_id, logged = {t["run_id"]: t for t in live}, store.list_runs(parent)
                logged_ids = set(logged)
                ordered = [t["run_id"] for t in reversed(live) if t["run_id"] not in logged_ids] + logged
                page_ids = ordered[offset : offset + limit]
                page = [_public_task(rec, with_result=False) for rid in page_ids if (rec := by_id.get(rid) or store.task_metadata(parent, rid)) is not None]
                return finish({"tasks": page, "next_offset": offset + len(page_ids)})
            found = manager.tasks_for(parent, run_id) if manager is not None else []
            rec = found[0] if found else store.task_metadata(parent, run_id)
            if rec is None:
                raise ToolException("Subagent log not found in this parent session")
            item = _public_task(rec, with_result=True)
            if include_logs:
                try:
                    item["logs"] = store.read(parent, run_id, offset, limit)
                except FileNotFoundError:
                    item["logs"] = {"entries": [], "next_offset": offset, "has_more": False}
            return finish(item)
        except ToolException:
            raise
        except (ValueError, OSError) as exc:
            raise ToolException(str(exc)) from exc

    return StructuredTool.from_function(read_task, name="read_task", description=READ_TASK_DESCRIPTION, args_schema=ReadTaskSchema, response_format="content_and_artifact", handle_tool_error=True)


def _cancel_tool(manager: SubAgentManager | None) -> StructuredTool:
    def cancel_task(run_id: str, runtime: ToolRuntime) -> tuple[str, dict[str, Any]]:
        if not (parent := _parent_id(runtime)):
            raise ToolException("Parent session ID unavailable")
        if manager is None:
            raise ToolException(f"background task {run_id} not found for this agent")
        task = manager.cancel(run_id, parent)
        if task is None:
            raise ToolException(f"background task {run_id} not found for this agent")
        status = task.status
        if status != "running" and not task.report_cancel:
            return _pack({"run_id": run_id, "status": status, "cancellation": "already_finished"})
        return _pack({"run_id": run_id, "status": status, "cancellation": "requested"})

    return StructuredTool.from_function(cancel_task, name="cancel_task", description=CANCEL_TASK_DESCRIPTION, args_schema=CancelTaskSchema, response_format="content_and_artifact", handle_tool_error=True)
