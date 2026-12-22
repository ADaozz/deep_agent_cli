"""Unified ContextOverflowRecovery pipeline (HTTP 413, HTTP 400 overflow, and budget fitting)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage

from agent.context.archive import ContextArchive
from agent.context.budget import estimate_messages_tokens
from agent.context.contracts import ContextThresholds
from agent.context.policies.observation_masking import limit_tool_media, shrink_all_tool_messages
from agent.context.policies.tool_compaction import prune_historical_context
from agent.context.projection import SummarizationEvent, cutoff_message_id, is_summary_message, resolve_cutoff_index

OVERFLOW_TERMINAL_MSG = (
    "Model input still exceeds the context window after deterministic pruning, "
    "compaction, and tail clipping; reduce input size, active tools, or configured output tokens."
)


class ContextOverflowRecovery:
    """Bounded, strictly-monotonic overflow recovery ladder shared across sync and async model calls."""

    def __init__(
        self,
        *,
        archive: ContextArchive,
        thresholds: ContextThresholds,
    ) -> None:
        self.archive = archive
        self.thresholds = thresholds

    def escalation1_shrink(self, messages: Sequence[AnyMessage]) -> list[AnyMessage]:
        """Escalation 1 (zero-LLM): strip tool media, aggressively prune history, and clip oversized tools."""
        shrunk = limit_tool_media(messages, budget=0)
        shrunk, _ = prune_historical_context(
            shrunk,
            cutoff_index=len(shrunk),
            max_arg_length=400,
            truncation_text=self.thresholds.truncation_text,
            aggressive=True,
        )
        shrunk, _ = self.archive.clip_overflow_tail(
            shrunk,
            max_chars_per_tool=4_000,
            persist_offload=False,
        )
        shrunk, _ = shrink_all_tool_messages(shrunk, max_chars=4_096)
        return shrunk

    @staticmethod
    def _fits(
        msgs: Sequence[AnyMessage],
        *,
        system_message: SystemMessage | str | None,
        tools: Sequence[Any] | None,
        rejected_tokens: int | None,
        input_budget: int | None,
    ) -> bool:
        tok = estimate_messages_tokens(msgs, system_message=system_message, tools=tools)
        if rejected_tokens is not None and tok >= rejected_tokens:
            return False
        if input_budget is not None and tok > input_budget:
            return False
        return True

    @staticmethod
    def _drop_oldest_turn(
        working: list[AnyMessage],
        current_event: dict[str, Any] | None,
        raw_messages: Sequence[AnyMessage],
    ) -> list[AnyMessage] | None:
        """Drop the oldest droppable turn along safe AI/Tool boundaries.

        When a compaction summary sits at index 0 (`current_event is not None` or
        `is_summary_message(working[0])`), keep the summary and advance the
        cutoff past the oldest preserved turn. Otherwise (compaction produced no
        summary), drop from the front so the newest user/tool turn is preserved.
        """
        if len(working) <= 1:
            return None
        if current_event is not None or is_summary_message(working[0]):
            drop_end = 2
            while drop_end < len(working) and isinstance(working[drop_end], ToolMessage):
                drop_end += 1
            dropped_count = drop_end - 1
            reduced = [working[0], *working[drop_end:]]
            if current_event is not None:
                base_cutoff = resolve_cutoff_index(raw_messages, current_event)  # type: ignore[arg-type]
                new_cutoff = min(len(raw_messages), base_cutoff + dropped_count)
                current_event["cutoff_index"] = new_cutoff
                current_event["cutoff_message_id"] = cutoff_message_id(raw_messages, new_cutoff)
            return reduced

        drop_end = 1
        while drop_end < len(working) and isinstance(working[drop_end], ToolMessage):
            drop_end += 1
        if drop_end >= len(working):
            return None
        return list(working[drop_end:])

    def _finish_post_compaction(
        self,
        working: list[AnyMessage],
        current_event: dict[str, Any] | None,
        raw_messages: Sequence[AnyMessage],
        replacements: list[ToolMessage],
        *,
        system_message: SystemMessage | str | None,
        tools: Sequence[Any] | None,
        rejected_tokens: int | None,
        input_budget: int | None,
    ) -> tuple[list[AnyMessage], SummarizationEvent | None, list[ToolMessage]]:
        """Shared synchronous Steps B & C + terminal fit verification."""
        if self._fits(
            working,
            system_message=system_message,
            tools=tools,
            rejected_tokens=rejected_tokens,
            input_budget=input_budget,
        ):
            return working, current_event, replacements  # type: ignore[return-value]

        # Step B: Progressive in-memory shrink of all remaining ToolMessages.
        for cap in (2_048, 1_024, 400):
            shrunk, changed = shrink_all_tool_messages(working, max_chars=cap)
            if changed:
                working = shrunk
                if self._fits(
                    working,
                    system_message=system_message,
                    tools=tools,
                    rejected_tokens=rejected_tokens,
                    input_budget=input_budget,
                ):
                    return working, current_event, replacements  # type: ignore[return-value]

        # Step C: Drop oldest turns along safe AI/Tool boundaries until fitting or irreducible.
        while len(working) > 1 and not self._fits(
            working,
            system_message=system_message,
            tools=tools,
            rejected_tokens=rejected_tokens,
            input_budget=input_budget,
        ):
            reduced = self._drop_oldest_turn(working, current_event, raw_messages)
            if reduced is None:
                break
            working = reduced

        if not self._fits(
            working,
            system_message=system_message,
            tools=tools,
            rejected_tokens=rejected_tokens,
            input_budget=input_budget,
        ):
            raise ContextOverflowError(OVERFLOW_TERMINAL_MSG)
        return working, current_event, replacements  # type: ignore[return-value]

    def fit_post_compaction(
        self,
        messages: list[AnyMessage],
        event: SummarizationEvent | None,
        raw_messages: Sequence[AnyMessage],
        *,
        system_message: SystemMessage | str | None,
        tools: Sequence[Any] | None,
        rejected_tokens: int | None,
        input_budget: int | None,
    ) -> tuple[list[AnyMessage], SummarizationEvent | None, list[ToolMessage]]:
        """Escalation 3: verify post-compaction budget & shrink tail/keep-window until strictly valid."""
        working = list(messages)
        replacements: list[ToolMessage] = []
        current_event = dict(event) if event is not None else None

        if self._fits(
            working,
            system_message=system_message,
            tools=tools,
            rejected_tokens=rejected_tokens,
            input_budget=input_budget,
        ):
            return working, current_event, replacements  # type: ignore[return-value]

        # Step A: Tool-aware tail offload/clip (recognizing both `read` and `read_file`).
        working, tail_repl = self.archive.clip_overflow_tail(
            working,
            max_chars_per_tool=4_000,
            persist_offload=True,
        )
        replacements.extend(tail_repl)
        return self._finish_post_compaction(
            working,
            current_event,
            raw_messages,
            replacements,
            system_message=system_message,
            tools=tools,
            rejected_tokens=rejected_tokens,
            input_budget=input_budget,
        )

    async def afit_post_compaction(
        self,
        messages: list[AnyMessage],
        event: SummarizationEvent | None,
        raw_messages: Sequence[AnyMessage],
        *,
        system_message: SystemMessage | str | None,
        tools: Sequence[Any] | None,
        rejected_tokens: int | None,
        input_budget: int | None,
    ) -> tuple[list[AnyMessage], SummarizationEvent | None, list[ToolMessage]]:
        """Async twin of `fit_post_compaction`."""
        working = list(messages)
        replacements: list[ToolMessage] = []
        current_event = dict(event) if event is not None else None

        if self._fits(
            working,
            system_message=system_message,
            tools=tools,
            rejected_tokens=rejected_tokens,
            input_budget=input_budget,
        ):
            return working, current_event, replacements  # type: ignore[return-value]

        working, tail_repl = await self.archive.aclip_overflow_tail(
            working,
            max_chars_per_tool=4_000,
            persist_offload=True,
        )
        replacements.extend(tail_repl)
        return self._finish_post_compaction(
            working,
            current_event,
            raw_messages,
            replacements,
            system_message=system_message,
            tools=tools,
            rejected_tokens=rejected_tokens,
            input_budget=input_budget,
        )


__all__ = [
    "ContextOverflowRecovery",
    "OVERFLOW_TERMINAL_MSG",
]
