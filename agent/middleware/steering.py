"""Inject steering before the next model or proposed tool call."""

from __future__ import annotations

from typing import Any, Callable, NotRequired

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import (
    AgentState,
    ExtendedModelResponse,
    ModelResponse,
    hook_config,
)
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from agent.runtime.control import RunController
from agent.subagents.notifications import notification_message


class SteeringState(AgentState):
    steering_replan: NotRequired[bool]


_TOOL_USE_BLOCK_TYPES = frozenset({"tool_use", "function_call", "server_tool_use"})


def _strip_tool_proposals(message: AIMessage) -> AIMessage:
    """Remove unexecuted tool proposals from tool_calls, content blocks, and metadata."""
    content = message.content
    if isinstance(content, list):
        content = [
            block for block in content
            if not (isinstance(block, dict) and block.get("type") in _TOOL_USE_BLOCK_TYPES)
        ]
    meta = dict(message.response_metadata)
    if isinstance(meta.get("output"), list):
        meta["output"] = [
            item for item in meta["output"]
            if not (isinstance(item, dict) and item.get("type") in _TOOL_USE_BLOCK_TYPES)
        ]
    return message.model_copy(update={
        "content": content,
        "tool_calls": [],
        "invalid_tool_calls": [],
        "additional_kwargs": {
            key: value for key, value in message.additional_kwargs.items()
            if key != "tool_calls"
        },
        "response_metadata": meta,
    })


class SteeringMiddleware(AgentMiddleware):
    """Apply steering before the next model call or before proposed tools start."""

    state_schema = SteeringState

    def __init__(self, controller: RunController) -> None:
        super().__init__()
        self._controller = controller

    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:  # noqa: ANN401
        return self._consume(state)

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:  # noqa: ANN401
        return self._apply_steering(handler(request))

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return self._apply_steering(await handler(request))

    def _apply_steering(self, response: Any) -> Any:
        text = self._controller.pop_steering()
        if text is None:
            return response
        # A proposed tool call has not reached approval or execution yet. Remove it
        # from the model result (including Responses/Anthropic content blocks) so both
        # paths replan cleanly with the new user message without orphaned tool_call_ids.
        messages = [
            _strip_tool_proposals(message)
            if isinstance(message, AIMessage) and message.tool_calls else message
            for message in response.result
        ]
        return ExtendedModelResponse(
            model_response=ModelResponse(result=messages, structured_response=response.structured_response),
            command=Command(update={"messages": [HumanMessage(content=text)], "steering_replan": True}),
        )

    @hook_config(can_jump_to=["model"])
    def after_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        # jump_to is ephemeral: setting it in wrap_model_call loses it while
        # other after-model hooks run. Route from our own hook instead.
        if state.get("steering_replan"):
            return {"steering_replan": False, "jump_to": "model"}
        return None

    @hook_config(can_jump_to=["model"])
    def after_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:  # noqa: ANN401
        update = self._consume(state)
        if update is None:
            return None
        update["jump_to"] = "model"
        return update

    def _consume(self, state: Any) -> dict[str, Any] | None:  # noqa: ANN401
        text = self._controller.pop_steering()
        if text is not None:
            return {"messages": [HumanMessage(content=text)]}
        # Background results follow user input and never revoke proposed
        # tools: they are only read here, between model calls.
        notices = self._controller.pop_notifications()
        if notices:
            return {"messages": [notification_message(item) for item in notices]}
        return None
