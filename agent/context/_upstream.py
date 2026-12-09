"""Single isolation adapter for upstream `deepagents` SummarizationEvent helpers.

Keeping all private `deepagents.middleware.summarization` event/cutoff hooks in
one leaf module prevents upstream protocol coupling from scattering across
`budget.py`, `projection.py`, `recovery.py`, and `manager.py`.
"""

from __future__ import annotations

from collections.abc import Sequence

from deepagents.middleware.summarization import (
    DEEPAGENTS_DEFAULT_SUMMARY_PROMPT,
    SUMMARIZATION_EVENT_KEY,
    SUMMARIZATION_SESSION_ID_KEY,
    SummarizationEvent,
    SummarizationMiddleware as _UpstreamSummarizationMiddleware,
    _cutoff_message_id,
    _drop_bound_reasoning,
    _resolve_cutoff_index,
)
from langchain_core.messages import AnyMessage, HumanMessage


def is_summary_message(message: AnyMessage) -> bool:
    return isinstance(message, HumanMessage) and message.additional_kwargs.get("lc_source") == "summarization"


def apply_event_to_messages(
    messages: Sequence[AnyMessage],
    event: SummarizationEvent | None,
) -> list[AnyMessage]:
    """Reconstruct effective visible messages from raw checkpoint state and compaction event."""
    return _UpstreamSummarizationMiddleware._apply_event_to_messages(list(messages), event)


def compute_state_cutoff(
    event: SummarizationEvent | None,
    effective_cutoff: int,
    messages: Sequence[AnyMessage],
) -> int:
    return _UpstreamSummarizationMiddleware._compute_state_cutoff(event, effective_cutoff, list(messages))


def resolve_cutoff_index(
    messages: Sequence[AnyMessage],
    event: SummarizationEvent,
) -> int:
    return _resolve_cutoff_index(list(messages), event)


def cutoff_message_id(messages: Sequence[AnyMessage], cutoff: int) -> str | None:
    return _cutoff_message_id(list(messages), cutoff)


def drop_bound_reasoning(message: AnyMessage) -> AnyMessage:
    return _drop_bound_reasoning(message)


def build_summarization_event(
    raw_messages: Sequence[AnyMessage],
    *,
    state_cutoff: int,
    summary_message: HumanMessage,
    file_path: str | None,
) -> SummarizationEvent:
    return {
        "cutoff_index": state_cutoff,
        "cutoff_message_id": cutoff_message_id(raw_messages, state_cutoff),
        "summary_message": summary_message,
        "file_path": file_path,
        "created_at_index": len(raw_messages),
    }


__all__ = [
    "DEEPAGENTS_DEFAULT_SUMMARY_PROMPT",
    "SUMMARIZATION_EVENT_KEY",
    "SUMMARIZATION_SESSION_ID_KEY",
    "SummarizationEvent",
    "apply_event_to_messages",
    "build_summarization_event",
    "compute_state_cutoff",
    "cutoff_message_id",
    "drop_bound_reasoning",
    "is_summary_message",
    "resolve_cutoff_index",
]
