"""LangChain/LangGraph middleware adapters translating between graph requests and `ContextManager`."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
import logging
from typing import Any

from deepagents.middleware.summarization import (
    SUMMARIZATION_EVENT_KEY,
    SUMMARIZATION_SESSION_ID_KEY,
    SummarizationState,
)
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ExtendedModelResponse, TracePolicy, omit_payload
from langchain.tools import ToolRuntime
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.types import Command
from pydantic import BaseModel, Field

from agent.context.contracts import CompactionOutcome, ModelCallExecution
from agent.context.manager import ContextManager

logger = logging.getLogger(__name__)


def _append_system_text(request: Any, text: str) -> Any:
    if not text:
        return request
    original = getattr(request, "system_message", None)
    if original is None:
        message = SystemMessage(content=text)
    elif isinstance(original.content, str):
        message = original.model_copy(update={"content": f"{original.content}\n\n{text}"})
    else:
        message = original.model_copy(update={"content": [*original.content, {"type": "text", "text": text}]})
    return request.override(system_message=message)


def _extract_thread_key(request: Any, session_id: str | None) -> str:
    runtime = getattr(request, "runtime", None)
    config = getattr(runtime, "config", None) if runtime is not None else None
    if isinstance(config, Mapping):
        configurable = config.get("configurable")
        if isinstance(configurable, Mapping):
            tid = configurable.get("thread_id")
            if isinstance(tid, str) and tid:
                return tid
    return session_id or ""


def _wrap_execution(execution: ModelCallExecution) -> Any:
    if not execution.has_state_update:
        return execution.response
    update: dict[str, Any] = {}
    if execution.event is not None:
        update[SUMMARIZATION_EVENT_KEY] = execution.event
    if execution.session_id is not None:
        update[SUMMARIZATION_SESSION_ID_KEY] = execution.session_id
    if execution.replacements:
        update["messages"] = list(execution.replacements)
    return ExtendedModelResponse(model_response=execution.response, command=Command(update=update))


class CompactConversationArgs(BaseModel):
    """Optional arguments for the `compact_conversation` tool."""

    instructions: str | None = Field(
        default=None,
        description="Optional focus instructions describing what details to prioritize in the summary.",
    )


class ContextManagementMiddleware(AgentMiddleware):
    """LangGraph model-call adapter for Stage 1 pruning, Stage 2 compaction, and overflow recovery."""

    trace_policy = TracePolicy(process_inputs=omit_payload)
    state_schema = SummarizationState

    def __init__(self, manager: ContextManager) -> None:
        super().__init__()
        self.manager = manager

    def _prepare_request(self, request: Any) -> tuple[Any, dict[str, Any]]:
        state = getattr(request, "state", None) or {}
        event = state.get(SUMMARIZATION_EVENT_KEY)
        session_id = state.get(SUMMARIZATION_SESSION_ID_KEY)
        overlay = self.manager.resolve_live_overlay(event)
        request_view = _append_system_text(request, overlay) if overlay else request
        kwargs = {
            "raw_messages": list(getattr(request, "messages", []) or []),
            "event": event,
            "session_id": session_id,
            "system_message": getattr(request_view, "system_message", None),
            "tools": getattr(request, "tools", None),
            "model_settings": getattr(request, "model_settings", None),
            "thread_key": _extract_thread_key(request, session_id),
        }
        return request_view, kwargs

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        request_view, kwargs = self._prepare_request(request)
        execution = self.manager.run_model_call(
            invoke=lambda msgs: handler(request_view.override(messages=msgs)),
            **kwargs,
        )
        return _wrap_execution(execution)

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        request_view, kwargs = self._prepare_request(request)
        execution = await self.manager.arun_model_call(
            ainvoke=lambda msgs: handler(request_view.override(messages=msgs)),
            **kwargs,
        )
        return _wrap_execution(execution)


class WorkspaceSummarizationToolMiddleware(AgentMiddleware):
    """Thin tool adapter exposing `compact_conversation` backed by the shared `ContextManager`."""

    trace_policy = TracePolicy(process_inputs=omit_payload)
    state_schema = SummarizationState

    def __init__(self, manager: ContextManager) -> None:
        super().__init__()
        self.manager = manager
        self.tools: list[BaseTool] = [self._build_tool()]

    def _build_tool(self) -> BaseTool:
        mw = self

        def _sync_compact(runtime: ToolRuntime, instructions: str | None = None) -> Command:
            return mw._run_sync(runtime, instructions=instructions)

        async def _async_compact(runtime: ToolRuntime, instructions: str | None = None) -> Command:
            return await mw._run_async(runtime, instructions=instructions)

        return StructuredTool.from_function(
            name="compact_conversation",
            description=(
                "Compact the conversation by summarizing older messages into a concise summary "
                "while preserving Runtime-authoritative task state. Use proactively when the "
                "conversation is getting long or after completing a major phase. Optionally pass "
                "`instructions` to specify focus areas for the summary."
            ),
            func=_sync_compact,
            coroutine=_async_compact,
            args_schema=CompactConversationArgs,
        )

    @staticmethod
    def _outcome_to_command(tool_call_id: str, outcome: CompactionOutcome) -> Command:
        if outcome.status == "compacted" and outcome.event is not None:
            update: dict[str, Any] = {
                SUMMARIZATION_EVENT_KEY: outcome.event,
                "messages": [ToolMessage(content=outcome.message, tool_call_id=tool_call_id)],
            }
            if outcome.session_id is not None:
                update[SUMMARIZATION_SESSION_ID_KEY] = outcome.session_id
            return Command(update=update)
        if outcome.status in {"ineligible", "nothing_to_compact"}:
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content="Nothing to compact yet — conversation is within the token budget.",
                            tool_call_id=tool_call_id,
                        )
                    ]
                }
            )
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=outcome.message or "Compaction failed.",
                        tool_call_id=tool_call_id,
                        status="error",
                    )
                ]
            }
        )

    def _run_sync(self, runtime: ToolRuntime, *, instructions: str | None = None) -> Command:
        tool_call_id = runtime.tool_call_id or ""
        state = runtime.state or {}
        try:
            outcome = self.manager.compact(
                raw_messages=list(state.get("messages", []) or []),
                previous_event=state.get(SUMMARIZATION_EVENT_KEY),
                session_id=state.get(SUMMARIZATION_SESSION_ID_KEY),
                reason="tool",
                instructions=instructions,
                force=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("compact_conversation tool failed")
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=(
                                f"Compaction failed ({type(exc).__name__}: {exc}). "
                                "The conversation has not been compacted."
                            ),
                            tool_call_id=tool_call_id,
                            status="error",
                        )
                    ]
                }
            )
        return self._outcome_to_command(tool_call_id, outcome)

    async def _run_async(self, runtime: ToolRuntime, *, instructions: str | None = None) -> Command:
        tool_call_id = runtime.tool_call_id or ""
        state = runtime.state or {}
        try:
            outcome = await self.manager.acompact(
                raw_messages=list(state.get("messages", []) or []),
                previous_event=state.get(SUMMARIZATION_EVENT_KEY),
                session_id=state.get(SUMMARIZATION_SESSION_ID_KEY),
                reason="tool",
                instructions=instructions,
                force=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("compact_conversation tool failed")
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=(
                                f"Compaction failed ({type(exc).__name__}: {exc}). "
                                "The conversation has not been compacted."
                            ),
                            tool_call_id=tool_call_id,
                            status="error",
                        )
                    ]
                }
            )
        return self._outcome_to_command(tool_call_id, outcome)


__all__ = [
    "CompactConversationArgs",
    "ContextManagementMiddleware",
    "WorkspaceSummarizationToolMiddleware",
]
