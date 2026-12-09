"""Bounded-input LLM summary compactor with overflow-safe shrinkage and fallback."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
import logging
import time
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, get_buffer_string

from agent.context.compactors.base import (
    SUMMARY_PROMPT_TEMPLATE,
    CompactionDraft,
    fallback_deterministic_summary,
)
from agent.context.contracts import CompactionConfig, ContextThresholds, estimate_text_tokens
from agent.context.policies.tool_compaction import prune_historical_context
from agent.core.error_taxonomy import is_context_overflow_error
from agent.core.usage import normalize_usage

logger = logging.getLogger(__name__)

_TRANSIENT_RETRIES = 2
_MAX_OVERFLOW_SHRINKS = 2
_DEFAULT_RUNNABLE_TAGS = ("nostream",)


def _extract_response_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if isinstance(text, str):
        return text.strip()
    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            b.get("text", "") if isinstance(b, dict) else str(b)
            for b in content
            if (isinstance(b, dict) and b.get("type") == "text") or isinstance(b, str)
        ]
        return "\n".join(p for p in parts if p).strip()
    return str(content or "").strip()


def _is_transient_error(exc: BaseException) -> bool:
    if is_context_overflow_error(exc):
        return False
    status = getattr(exc, "status_code", None)
    if type(status) is int:
        return status in {408, 409, 429} or status >= 500
    return type(exc).__name__ in {
        "ModelStreamInterrupted",
        "APIConnectionError",
        "APITimeoutError",
        "TimeoutError",
        "ReadTimeout",
        "ConnectError",
    }


def _backoff_seconds(attempt: int) -> float:
    return min(2.0, 0.4 * (2 ** attempt))


def _cut_middle_to_budget(formatted: str, budget_tokens: int, *, file_path: str | None) -> str:
    est = estimate_text_tokens(formatted)
    if est <= budget_tokens or budget_tokens <= 0:
        return formatted
    keep_chars = max(512, int(len(formatted) * (budget_tokens / max(est, 1)) * 0.92))
    if keep_chars >= len(formatted):
        return formatted
    head_chars = max(256, keep_chars // 4)
    tail_chars = max(256, keep_chars - head_chars)
    ref = f" Full history archived at {file_path}." if file_path else ""
    marker = f"\n\n[... middle of conversation omitted to fit summary window.{ref} ...]\n\n"
    return f"{formatted[:head_chars].rstrip()}{marker}{formatted[-tail_chars:].lstrip()}"


class LLMSummaryCompactor:
    """Summarize older messages within an explicit token budget, never blindly retrying overflows."""

    name = "llm_summary"

    def __init__(
        self,
        *,
        summary_model: BaseChatModel,
        config: CompactionConfig,
        thresholds: ContextThresholds,
        call_kwargs: Mapping[str, Any] | None = None,
        runnable_tags: Sequence[str] = _DEFAULT_RUNNABLE_TAGS,
    ) -> None:
        self.summary_model = summary_model
        self.config = config
        self.thresholds = thresholds
        self._call_kwargs_map: dict[str, Any] = dict(call_kwargs or {})
        self._runnable_tags: list[str] = list(runnable_tags)

    @property
    def _model_label(self) -> str:
        return str(
            getattr(self.summary_model, "_deep_agent_model_id", None)
            or getattr(self.summary_model, "model_name", None)
            or type(self.summary_model).__name__
        )

    def _runnable_config(self) -> dict[str, Any]:
        return {
            "metadata": {"lc_source": "summarization"},
            "tags": list(self._runnable_tags),
        }

    def _build_prompt(
        self,
        formatted_history: str,
        *,
        instructions: str | None,
        has_task_state: bool,
    ) -> str:
        prompt = SUMMARY_PROMPT_TEMPLATE
        addenda: list[str] = []
        if has_task_state:
            addenda.append(
                "<runtime_state_note>\n"
                "An authoritative Runtime-maintained structured task state block (tracking files touched, "
                "git status, tests, failures, running processes, subagents, and approvals) will be attached "
                "verbatim alongside your summary. Focus on design reasoning, user intent nuances, findings, "
                "and next steps without contradicting or fabricating runtime statuses.\n"
                "</runtime_state_note>"
            )
        if instructions and instructions.strip():
            addenda.append(f"<focus_instructions>\n{instructions.strip()}\n</focus_instructions>")
        if addenda:
            extra = "\n\n".join(addenda)
            prompt = prompt.replace("\n<messages>\n", f"\n{extra}\n\n<messages>\n", 1)
        return prompt.format(messages=formatted_history).rstrip()

    def _prepare_history_text(self, messages: Sequence[AnyMessage], *, file_path: str | None) -> str:
        pruned, _ = prune_historical_context(
            messages,
            cutoff_index=len(messages),
            max_arg_length=self.thresholds.max_arg_length,
            truncation_text=self.thresholds.truncation_text,
            aggressive=False,
        )
        formatted = get_buffer_string(pruned, format="xml")
        budget = self.thresholds.summary_input_budget
        if estimate_text_tokens(formatted) <= budget:
            return formatted
        aggressive, _ = prune_historical_context(
            messages,
            cutoff_index=len(messages),
            max_arg_length=400,
            truncation_text=self.thresholds.truncation_text,
            aggressive=True,
        )
        formatted = get_buffer_string(aggressive, format="xml")
        if estimate_text_tokens(formatted) <= budget:
            return formatted
        return _cut_middle_to_budget(formatted, budget, file_path=file_path)

    def _initial_shrink_state(
        self,
        messages: Sequence[AnyMessage],
        *,
        file_path: str | None,
    ) -> tuple[str, int]:
        formatted = self._prepare_history_text(messages, file_path=file_path)
        budget = min(self.thresholds.summary_input_budget, max(1_024, estimate_text_tokens(formatted)))
        return formatted, budget

    def _fallback_draft(
        self,
        messages: Sequence[AnyMessage],
        *,
        file_path: str | None,
        reason: str,
    ) -> CompactionDraft:
        return CompactionDraft(
            summary=fallback_deterministic_summary(messages, file_path=file_path, reason=reason),
            compactor_name=self.name,
            model_name=self._model_label,
            fallback_used=True,
        )

    def _shrink_or_fallback(
        self,
        exc: Exception,
        *,
        shrink_attempt: int,
        formatted: str,
        current_budget: int,
        messages: Sequence[AnyMessage],
        file_path: str | None,
    ) -> tuple[str, int, CompactionDraft | None]:
        if not is_context_overflow_error(exc):
            raise exc
        if shrink_attempt >= _MAX_OVERFLOW_SHRINKS:
            logger.warning("Summary model overflowed after %d shrinks; using deterministic fallback", shrink_attempt)
            return formatted, current_budget, self._fallback_draft(
                messages,
                file_path=file_path,
                reason="summary prompt exceeded summarizer context window",
            )
        next_budget = max(512, current_budget // 2)
        return _cut_middle_to_budget(formatted, next_budget, file_path=file_path), next_budget, None

    def _invoke_sync(self, prompt: str) -> Any:
        last_exc: Exception | None = None
        for attempt in range(_TRANSIENT_RETRIES + 1):
            try:
                return self.summary_model.invoke(prompt, config=self._runnable_config(), **self._call_kwargs_map)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if not _is_transient_error(exc) or attempt >= _TRANSIENT_RETRIES:
                    raise
                time.sleep(_backoff_seconds(attempt))
        assert last_exc is not None
        raise last_exc

    async def _invoke_async(self, prompt: str) -> Any:
        last_exc: Exception | None = None
        for attempt in range(_TRANSIENT_RETRIES + 1):
            try:
                return await self.summary_model.ainvoke(
                    prompt,
                    config=self._runnable_config(),
                    **self._call_kwargs_map,
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if not _is_transient_error(exc) or attempt >= _TRANSIENT_RETRIES:
                    raise
                await asyncio.sleep(_backoff_seconds(attempt))
        assert last_exc is not None
        raise last_exc

    def _draft_from_response(self, response: Any) -> CompactionDraft:
        usage = normalize_usage(getattr(response, "usage_metadata", None))
        return CompactionDraft(
            summary=_extract_response_text(response) or "Conversation summarized.",
            compactor_name=self.name,
            model_name=self._model_label,
            fallback_used=False,
            summary_input_tokens=usage.get("input_tokens"),
            summary_output_tokens=usage.get("output_tokens"),
        )

    def summarize(
        self,
        messages: Sequence[AnyMessage],
        *,
        file_path: str | None,
        instructions: str | None = None,
        has_task_state: bool = False,
    ) -> CompactionDraft:
        if not messages:
            return CompactionDraft(
                summary="No previous conversation history.",
                compactor_name=self.name,
                model_name=self._model_label,
            )
        formatted, current_budget = self._initial_shrink_state(messages, file_path=file_path)
        for shrink_attempt in range(_MAX_OVERFLOW_SHRINKS + 1):
            prompt = self._build_prompt(formatted, instructions=instructions, has_task_state=has_task_state)
            try:
                return self._draft_from_response(self._invoke_sync(prompt))
            except Exception as exc:  # noqa: BLE001
                formatted, current_budget, fallback = self._shrink_or_fallback(
                    exc,
                    shrink_attempt=shrink_attempt,
                    formatted=formatted,
                    current_budget=current_budget,
                    messages=messages,
                    file_path=file_path,
                )
                if fallback is not None:
                    return fallback
        return self._fallback_draft(messages, file_path=file_path, reason="summary budget exhausted")

    async def asummarize(
        self,
        messages: Sequence[AnyMessage],
        *,
        file_path: str | None,
        instructions: str | None = None,
        has_task_state: bool = False,
    ) -> CompactionDraft:
        if not messages:
            return CompactionDraft(
                summary="No previous conversation history.",
                compactor_name=self.name,
                model_name=self._model_label,
            )
        formatted, current_budget = self._initial_shrink_state(messages, file_path=file_path)
        for shrink_attempt in range(_MAX_OVERFLOW_SHRINKS + 1):
            prompt = self._build_prompt(formatted, instructions=instructions, has_task_state=has_task_state)
            try:
                return self._draft_from_response(await self._invoke_async(prompt))
            except Exception as exc:  # noqa: BLE001
                formatted, current_budget, fallback = self._shrink_or_fallback(
                    exc,
                    shrink_attempt=shrink_attempt,
                    formatted=formatted,
                    current_budget=current_budget,
                    messages=messages,
                    file_path=file_path,
                )
                if fallback is not None:
                    return fallback
        return self._fallback_draft(messages, file_path=file_path, reason="summary budget exhausted")


__all__ = ["LLMSummaryCompactor"]
