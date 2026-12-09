"""Project raw checkpoint history into the current model-visible message view.

This module is the single adapter isolating upstream `deepagents`
`SummarizationEvent` projection semantics from the rest of `agent.context`, and
maintains per-thread/conversation monotonic Stage-1 pruning watermarks in a
bounded LRU so pruned prefixes stay prompt-cache friendly without bleeding
across threads sharing one compiled graph.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
import hashlib
from threading import Lock

from langchain_core.messages import AnyMessage

from agent.context._upstream import (
    SUMMARIZATION_EVENT_KEY,
    SUMMARIZATION_SESSION_ID_KEY,
    SummarizationEvent,
    apply_event_to_messages,
    build_summarization_event,
    compute_state_cutoff,
    cutoff_message_id,
    drop_bound_reasoning,
    is_summary_message,
    resolve_cutoff_index,
)
from agent.context.contracts import ContextThresholds, PruneStats, estimate_text_tokens
from agent.context.policies.observation_masking import DEFAULT_TOOL_MEDIA_BUDGET, limit_tool_media
from agent.context.policies.tool_compaction import (
    determine_keep_cutoff,
    find_safe_cutoff_point,
    prune_historical_context,
)

TokenCounter = Callable[[Sequence[AnyMessage]], int]
_MAX_WATERMARK_SCOPES = 64


def _default_token_counter(messages: Sequence[AnyMessage]) -> int:
    return sum(4 + estimate_text_tokens(str(getattr(m, "content", "") or "")) for m in messages)


def _anchor_fingerprint(messages: Sequence[AnyMessage]) -> str:
    if not messages:
        return ""
    first = messages[0]
    msg_id = getattr(first, "id", None)
    if isinstance(msg_id, str) and msg_id:
        return f"id:{msg_id}"
    kind = type(first).__name__
    snippet = str(getattr(first, "content", "") or "")[:256]
    digest = hashlib.sha256(f"{kind}:{snippet}".encode("utf-8", errors="ignore")).hexdigest()[:16]
    return f"h:{digest}"


class ContextProjector:
    """Projects raw state messages into model-facing messages with Stage 1 deterministic pruning."""

    def __init__(
        self,
        *,
        thresholds: ContextThresholds,
        context_window: int,
        media_budget: int = DEFAULT_TOOL_MEDIA_BUDGET,
        token_counter: TokenCounter | None = None,
        max_scopes: int = _MAX_WATERMARK_SCOPES,
    ) -> None:
        self.thresholds = thresholds
        self.context_window = context_window
        self.media_budget = media_budget
        self._token_counter: TokenCounter = token_counter or _default_token_counter
        self._max_scopes = max(1, int(max_scopes))
        self._lock = Lock()
        self._watermarks: OrderedDict[tuple[str, tuple[int, int], str], int] = OrderedDict()

    @staticmethod
    def _epoch_key(event: SummarizationEvent | None) -> tuple[int, int]:
        if event is None:
            return (0, 0)
        return (int(event.get("cutoff_index", 0)), int(event.get("created_at_index", 0)))

    def _scope_key(
        self,
        *,
        thread_key: str,
        event: SummarizationEvent | None,
        effective_messages: Sequence[AnyMessage],
    ) -> tuple[str, tuple[int, int], str]:
        return (thread_key, self._epoch_key(event), _anchor_fingerprint(effective_messages))

    def _get_watermark(self, key: tuple[str, tuple[int, int], str]) -> int:
        with self._lock:
            val = self._watermarks.get(key, 0)
            if key in self._watermarks:
                self._watermarks.move_to_end(key)
            return val

    def _update_watermark(self, key: tuple[str, tuple[int, int], str], cutoff: int) -> None:
        with self._lock:
            prev = self._watermarks.get(key, 0)
            self._watermarks[key] = max(prev, cutoff)
            self._watermarks.move_to_end(key)
            while len(self._watermarks) > self._max_scopes:
                self._watermarks.popitem(last=False)

    def visible_messages(
        self,
        raw_messages: Sequence[AnyMessage],
        event: SummarizationEvent | None,
    ) -> list[AnyMessage]:
        """Apply compaction boundary + 2 MiB tool-media budget without mutating raw history."""
        effective = apply_event_to_messages(raw_messages, event)
        return limit_tool_media(effective, budget=self.media_budget)

    def prune_stage1(
        self,
        effective_messages: Sequence[AnyMessage],
        event: SummarizationEvent | None,
        *,
        thread_key: str = "",
    ) -> tuple[list[AnyMessage], int, PruneStats]:
        """Run cache-friendly Stage 1 pruning isolated per thread/conversation epoch."""
        working = list(effective_messages)
        if not working:
            return working, 0, PruneStats()
        before = self._token_counter(working)
        scope = self._scope_key(thread_key=thread_key, event=event, effective_messages=working)
        cutoff = determine_keep_cutoff(
            working,
            self.thresholds.prune_keep,
            context_window=self.context_window,
        )
        prev_watermark = self._get_watermark(scope)
        if prev_watermark > 0:
            cutoff = min(len(working), max(cutoff, prev_watermark))
            cutoff = find_safe_cutoff_point(working, cutoff)
        if cutoff <= 0:
            return working, 0, PruneStats()
        pruned, stats = prune_historical_context(
            working,
            cutoff_index=cutoff,
            max_arg_length=self.thresholds.max_arg_length,
            truncation_text=self.thresholds.truncation_text,
            aggressive=False,
        )
        self._update_watermark(scope, cutoff)
        if not stats.modified:
            return working, 0, stats
        after = self._token_counter(pruned)
        return pruned, max(0, before - after), stats


__all__ = [
    "ContextProjector",
    "SUMMARIZATION_EVENT_KEY",
    "SUMMARIZATION_SESSION_ID_KEY",
    "SummarizationEvent",
    "TokenCounter",
    "apply_event_to_messages",
    "build_summarization_event",
    "compute_state_cutoff",
    "cutoff_message_id",
    "drop_bound_reasoning",
    "is_summary_message",
    "resolve_cutoff_index",
]
