"""Unified lightweight model & tool middleware hooks."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import datetime
import json
from typing import Any
from zoneinfo import ZoneInfo

from deepagents.backends.protocol import BackendProtocol, LsResult
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt
from pydantic import BaseModel, ValidationError

from agent.execution.mutations import WriteOperation
from agent.models.client import materialize_attachment_refs
from agent.runtime.control import RunController
from agent.sessions.attachments import AttachmentStore
from agent.sessions.contracts import RecoveryContext


def _append_system_text(request: Any, text: str) -> Any:
    original = request.system_message
    if original is None:
        message = SystemMessage(content=text)
    elif isinstance(original.content, str):
        message = original.model_copy(update={"content": f"{original.content}\n\n{text}"})
    else:
        message = original.model_copy(update={"content": [*original.content, {"type": "text", "text": text}]})
    return request.override(system_message=message)


# ---- Pause & Runtime-Config Boundary Gates ----


class PauseGateMiddleware(AgentMiddleware):
    def __init__(self, should_pause: Callable[[], bool]) -> None:
        super().__init__()
        self._should_pause = should_pause

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        if self._should_pause():
            interrupt({"type": "pause"})
        return handler(request)

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return await self.wrap_model_call(request, handler)


class RuntimeConfigGateMiddleware(AgentMiddleware):
    def __init__(self, has_pending: Callable[[], bool]) -> None:
        super().__init__()
        self._has_pending = has_pending

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        if self._has_pending():
            interrupt({"type": "runtime_config_boundary"})
        return handler(request)

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return await self.wrap_model_call(request, handler)


# ---- Current Time, Usage Identity, Attachments, Recovery Context ----


class CurrentTimeMiddleware(AgentMiddleware):
    def __init__(self, timezone_name: str) -> None:
        super().__init__()
        self._timezone = ZoneInfo(timezone_name)

    def _with_current_time(self, request: Any) -> Any:
        date = datetime.now(self._timezone).strftime("%Y-%m-%d")
        return _append_system_text(request, f"## Current date and timezone\nDate: {date}\nTimezone: {self._timezone.key}")

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return handler(self._with_current_time(request))

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return await handler(self._with_current_time(request))


class UsageIdentityMiddleware(AgentMiddleware):
    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        response = handler(request)
        self._tag(response, request.model)
        return response

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        response = await handler(request)
        self._tag(response, request.model)
        return response

    @staticmethod
    def _tag(response: Any, model: Any) -> None:
        model_id = getattr(model, "_deep_agent_model_id", None)
        if model_id is None:
            return
        ordinary = getattr(response, "model_response", response)
        for message in getattr(ordinary, "result", []):
            if isinstance(message, AIMessage):
                message.response_metadata["deep_agent_model_id"] = model_id


_active_store: ContextVar[AttachmentStore | None] = ContextVar("attachment_store", default=None)


def set_attachment_store(store: AttachmentStore) -> Token[AttachmentStore | None]:
    return _active_store.set(store)


def reset_attachment_store(token: Token[AttachmentStore | None]) -> None:
    _active_store.reset(token)


class AttachmentMaterializationMiddleware(AgentMiddleware):
    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        if getattr(request.model, "materializes_attachment_refs", False):
            return handler(request)
        store = _active_store.get()
        if store is None:
            return handler(request)
        messages = materialize_attachment_refs(request.messages, store)
        return handler(request.override(messages=messages)) if messages is not request.messages else handler(request)

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return await self.wrap_model_call(request, handler)


_active_context: ContextVar[RecoveryContext | None] = ContextVar("recovery_context", default=None)


def set_recovery_context(context: RecoveryContext | None) -> Token[RecoveryContext | None]:
    return _active_context.set(context)


def reset_recovery_context(token: Token[RecoveryContext | None]) -> None:
    _active_context.reset(token)


class RecoveryContextMiddleware(AgentMiddleware):
    @staticmethod
    def _request(request: Any, context: RecoveryContext | None) -> Any:
        if context is None or not context.armed or context.text is None:
            return request
        return _append_system_text(request, context.text)

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        context = _active_context.get()
        response = handler(self._request(request, context))
        if context is not None and context.armed:
            context.text = None
        return response

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        context = _active_context.get()
        response = await handler(self._request(request, context))
        if context is not None and context.armed:
            context.text = None
        return response


# ---- Tool Cancel, Write Operation Annotation & Tool Argument Validation Hints ----


class ToolCancelMiddleware(AgentMiddleware):
    """Wrap each tool call with a cancel context bound to the active RunController."""

    def __init__(
        self,
        controller: RunController,
        *,
        is_committed: Callable[[str], bool] | None = None,
    ) -> None:
        super().__init__()
        self._controller = controller
        self._is_committed = is_committed

    @contextmanager
    def _tool_context(self, request: Any):
        tool_call = getattr(request, "tool_call", None) or {}
        tool_name = str(tool_call.get("name") or getattr(getattr(request, "tool", None), "name", "") or "tool")
        tool_call_id = str(tool_call.get("id") or "")
        ctx = self._controller.open_tool_context(tool_name=tool_name, tool_call_id=tool_call_id)
        tool = getattr(request, "tool", None)
        if tool is not None and callable(getattr(tool, "cancel", None)):
            ctx.register_callback(tool.cancel)
        try:
            already_committed = bool(
                tool_call_id and self._is_committed is not None and self._is_committed(tool_call_id)
            )
            if ctx.cancelled and not already_committed:
                yield ToolMessage(
                    content="Cancelled by user.",
                    tool_call_id=tool_call_id or tool_name,
                    name=tool_name,
                    status="error",
                )
            else:
                yield None
        finally:
            self._controller.close_tool_context(ctx)

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        with self._tool_context(request) as blocked:
            return blocked if blocked is not None else handler(request)

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        with self._tool_context(request) as blocked:
            return blocked if blocked is not None else await handler(request)


def _write_operation_from_ls(result: LsResult) -> WriteOperation | None:
    error = result.error or ""
    if error.endswith(": path_not_found"):
        return "create"
    if error.endswith(": not_a_directory"):
        return "overwrite"
    return None


def _write_path(request: Any) -> str | None:
    call = getattr(request, "tool_call", None) or {}
    if call.get("name") != "write":
        return None
    args = call.get("args")
    return args["file_path"] if isinstance(args, dict) and isinstance(args.get("file_path"), str) else None


def _annotate_write(result: Any, operation: WriteOperation | None) -> Any:
    if operation is None or not isinstance(result, ToolMessage) or result.status == "error":
        return result
    artifact = result.artifact if isinstance(result.artifact, dict) else {}
    return result.model_copy(update={"artifact": {**artifact, "operation": operation}})


class WriteOperationMiddleware(AgentMiddleware):
    """Classify a write from the backend state immediately before execution."""

    def __init__(self, backend: BackendProtocol) -> None:
        super().__init__()
        self._backend = backend

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        path = _write_path(request)
        try:
            operation = _write_operation_from_ls(self._backend.ls(path)) if path is not None else None
        except (OSError, RuntimeError, NotImplementedError):
            operation = None
        return _annotate_write(handler(request), operation)

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        path = _write_path(request)
        try:
            operation = _write_operation_from_ls(await self._backend.als(path)) if path is not None else None
        except (OSError, RuntimeError, NotImplementedError):
            operation = None
        return _annotate_write(await handler(request), operation)


_MAX_INPUT_CHARS = 160
_MAX_SCHEMA_CHARS = 2500
_EXPECTATIONS = {
    "list_type": "must be a JSON array, not a serialized string",
    "dict_type": "must be a JSON object, not a serialized string",
    "string_type": "must be a string",
    "bool_type": "must be a boolean true or false",
    "int_type": "must be an integer",
    "float_type": "must be a number",
    "missing": "required; do not omit it",
    "literal_error": "value is outside the allowed enum; see the schema below",
    "enum": "value is outside the allowed enum; see the schema below",
    "string_pattern_mismatch": "string format does not match the schema below",
    "too_short": "value is too short; see the schema below",
    "too_long": "value exceeds the schema maxItems or maxLength; shorten it and call again",
    "model_attributes_type": "structure does not match the parameter schema below",
    "model_type": "must be a JSON object; see the schema below",
}


class ToolArgHintMiddleware(AgentMiddleware):
    """Rewrite argument validation errors so the model fixes the payload instead of resending it."""

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return _rewrite_arg_error(request, handler(request))

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return _rewrite_arg_error(request, await handler(request))


def _rewrite_arg_error(request: Any, result: Any) -> Any:
    if not isinstance(result, ToolMessage) or result.status != "error":
        return result
    tool = getattr(request, "tool", None)
    schema = getattr(tool, "tool_call_schema", None)
    args = (getattr(request, "tool_call", None) or {}).get("args")
    if not isinstance(schema, type) or not issubclass(schema, BaseModel) or not isinstance(args, dict):
        return result
    try:
        schema.model_validate(args)
    except ValidationError as exc:
        content = _describe_validation_error(str(getattr(tool, "name", "") or "tool"), exc, schema)
    else:
        return result
    return ToolMessage(content=content, tool_call_id=result.tool_call_id, name=result.name, status="error")


def _describe_validation_error(tool_name: str, exc: ValidationError, schema: type[BaseModel]) -> str:
    lines = [
        f"Argument validation failed. `{tool_name}` did not run and produced no side effects.",
        "Correct the arguments below and call the tool again. Do not resend the same arguments.",
        "",
        "Errors:",
    ]
    for error in exc.errors():
        loc = ".".join(str(part) for part in error.get("loc") or ()) or "(root)"
        value = error.get("input")
        expectation = _EXPECTATIONS.get(str(error.get("type") or ""))
        detail = f"- {loc}: received {type(value).__name__} ({error.get('msg')})"
        if expectation:
            detail += f" -> {expectation}"
        lines.append(detail)
        try:
            preview = json.dumps(value, ensure_ascii=False, default=str).replace("\n", " ")
        except (TypeError, ValueError):
            preview = str(value).replace("\n", " ")
        if preview:
            lines.append(f"  received: {preview[:_MAX_INPUT_CHARS]}…" if len(preview) > _MAX_INPUT_CHARS else f"  received: {preview}")
    doc = schema.model_json_schema()
    doc.pop("description", None)
    schema_text = json.dumps(_without_titles(doc), ensure_ascii=False, separators=(",", ":"))
    if len(schema_text) > _MAX_SCHEMA_CHARS:
        schema_text = f"{schema_text[:_MAX_SCHEMA_CHARS]}… (schema truncated)"
    lines.extend(["", f"`{tool_name}` parameter schema:", schema_text])
    return "\n".join(lines)


def _without_titles(node: Any) -> Any:
    if isinstance(node, dict):
        kept: dict[str, Any] = {}
        for key, value in node.items():
            if key in ("properties", "$defs", "definitions"):
                kept[key] = {n: _without_titles(v) for n, v in value.items()} if isinstance(value, dict) else value
            elif key != "title":
                kept[key] = _without_titles(value)
        return kept
    return [_without_titles(item) for item in node] if isinstance(node, list) else node


__all__ = [
    "AttachmentMaterializationMiddleware",
    "CurrentTimeMiddleware",
    "PauseGateMiddleware",
    "RecoveryContextMiddleware",
    "RuntimeConfigGateMiddleware",
    "ToolArgHintMiddleware",
    "ToolCancelMiddleware",
    "UsageIdentityMiddleware",
    "WriteOperationMiddleware",
    "reset_attachment_store",
    "reset_recovery_context",
    "set_attachment_store",
    "set_recovery_context",
]
