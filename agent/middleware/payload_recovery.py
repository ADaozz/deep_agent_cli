"""Standalone request-level context overflow recovery adapter (HTTP 413 + 400 overflow).

In the assembled agent graph, `ContextManagementMiddleware` delegates to
`agent.context.recovery.ContextOverflowRecovery` for the complete multi-stage
ladder. This thin adapter preserves a standalone middleware for isolated
callers and unit tests while sharing the exact same overflow taxonomy and
non-mutating shrinking primitives.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware

from agent.context.policies.observation_masking import (
    DEFAULT_TOOL_MEDIA_BUDGET,
    limit_tool_media,
    shrink_all_tool_messages,
)
from agent.core.error_taxonomy import is_context_overflow_error

_MEDIA_BUDGET = DEFAULT_TOOL_MEDIA_BUDGET
_MAX_TOOL_TEXT_CHARS = 4096
_limit_tool_media = limit_tool_media


class ContextOverflowRecoveryMiddleware(AgentMiddleware):
    """Bound tool media pre-flight and shrink oversized tool results once on overflow errors."""

    def __init__(self, *, media_budget: int = _MEDIA_BUDGET, max_tool_text_chars: int = _MAX_TOOL_TEXT_CHARS) -> None:
        super().__init__()
        self._media_budget = media_budget
        self._max_tool_text_chars = max_tool_text_chars

    def _prepare(self, request: Any) -> Any:
        messages = (
            _limit_tool_media(request.messages)
            if self._media_budget == _MEDIA_BUDGET
            else _limit_tool_media(request.messages, budget=self._media_budget)
        )
        return request.override(messages=messages) if messages is not request.messages else request

    def _shrink(self, request: Any) -> Any | None:
        reduced, changed = shrink_all_tool_messages(request.messages, max_chars=self._max_tool_text_chars)
        return request.override(messages=reduced) if changed else None

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        prepared = self._prepare(request)
        try:
            return handler(prepared)
        except Exception as exc:  # noqa: BLE001
            if not is_context_overflow_error(exc):
                raise
            smaller = self._shrink(prepared)
            if smaller is None:
                raise
            return handler(smaller)

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        prepared = self._prepare(request)
        try:
            return await handler(prepared)
        except Exception as exc:  # noqa: BLE001
            if not is_context_overflow_error(exc):
                raise
            smaller = self._shrink(prepared)
            if smaller is None:
                raise
            return await handler(smaller)


PayloadRecoveryMiddleware = ContextOverflowRecoveryMiddleware

__all__ = [
    "ContextOverflowRecoveryMiddleware",
    "PayloadRecoveryMiddleware",
    "_limit_tool_media",
]
