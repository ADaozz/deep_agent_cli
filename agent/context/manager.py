"""Unified ContextManager entry point for auto, manual, tool, and overflow compaction.

Framework-neutral Application Layer: orchestrates budgeting, Stage 1 pruning,
Stage 2 compaction, and ContextOverflowRecovery without importing LangGraph
middleware envelopes (`ExtendedModelResponse` / `Command`) or vendor SDK classes.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
import asyncio
from dataclasses import dataclass
import logging
import time
from typing import Any

from deepagents.backends.protocol import BackendProtocol
from langchain_core.exceptions import ContextOverflowError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage

from agent.context.archive import ContextArchive
from agent.context.budget import (
    configured_max_output_tokens,
    estimate_messages_tokens,
    estimate_request_budget,
    model_context_window,
)
from agent.context.compactors.base import Compactor, CompactionDraft, build_summary_message
from agent.context.compactors.provider_native import ProviderNativeCompactor
from agent.context.compactors.summary import LLMSummaryCompactor
from agent.context.contracts import (
    CompactionConfig,
    CompactionMetricsRecord,
    CompactionOutcome,
    CompactionReason,
    ContextBudget,
    ContextThresholds,
    ModelCallExecution,
    StructuredTaskState,
    derive_context_thresholds,
)
from agent.context.metrics import CompactionMetricsTracker
from agent.context.policies.observation_masking import DEFAULT_TOOL_MEDIA_BUDGET
from agent.context.policies.tool_compaction import determine_keep_cutoff, find_safe_cutoff_point
from agent.context.projection import (
    SUMMARIZATION_EVENT_KEY,
    SUMMARIZATION_SESSION_ID_KEY,
    ContextProjector,
    SummarizationEvent,
    apply_event_to_messages,
    build_summarization_event,
    compute_state_cutoff,
    drop_bound_reasoning,
    is_summary_message,
)
from agent.context.recovery import OVERFLOW_TERMINAL_MSG, ContextOverflowRecovery
from agent.core.error_taxonomy import is_context_overflow_error

logger = logging.getLogger(__name__)

TaskStateProvider = Callable[[Sequence[AnyMessage]], StructuredTaskState | None]
LiveOverlayProvider = Callable[[], str]


@dataclass(frozen=True)
class _CompactionPlan:
    to_summarize: list[AnyMessage]
    archive_messages: list[AnyMessage]
    preserved: list[AnyMessage]
    session_id: str
    task_state: StructuredTaskState | None
    before_tokens: int
    cutoff: int
    started: float


@dataclass(frozen=True)
class _PreflightState:
    working: list[AnyMessage]
    budget: ContextBudget
    sent_tokens: int
    needs_auto_compact: bool


class ContextManager:
    """Single orchestration entry point shared by middleware adapters, tool, and Runtime."""

    def __init__(
        self,
        *,
        model: BaseChatModel,
        backend: BackendProtocol,
        config: CompactionConfig | None = None,
        summary_model: BaseChatModel | None = None,
        context_window: int = 0,
        summary_context_window: int | None = None,
        task_state_provider: TaskStateProvider | None = None,
        live_overlay_provider: LiveOverlayProvider | None = None,
        compactor: Compactor | None = None,
        media_budget: int = DEFAULT_TOOL_MEDIA_BUDGET,
        summary_call_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.summary_model = summary_model or model
        self.backend = backend
        self.config = config or CompactionConfig()
        self.context_window = context_window if context_window > 0 else model_context_window(model)
        resolved_summary_window = (
            summary_context_window
            if (summary_context_window is not None and summary_context_window > 0)
            else model_context_window(self.summary_model)
        )
        self.summary_context_window = resolved_summary_window or self.context_window
        self.thresholds: ContextThresholds = derive_context_thresholds(
            self.config,
            context_window=self.context_window,
            summary_context_window=self.summary_context_window,
        )
        self.task_state_provider = task_state_provider
        self.live_overlay_provider = live_overlay_provider
        self.archive = ContextArchive(model=model, backend=backend)
        self.projector = ContextProjector(
            thresholds=self.thresholds,
            context_window=self.context_window,
            media_budget=media_budget,
            token_counter=estimate_messages_tokens,
        )
        self.recovery = ContextOverflowRecovery(archive=self.archive, thresholds=self.thresholds)
        self.metrics = CompactionMetricsTracker()
        if compactor is not None:
            self.compactor: Compactor = compactor
        elif ProviderNativeCompactor.is_supported(self.summary_model):
            self.compactor = ProviderNativeCompactor(self.summary_model)
        else:
            self.compactor = LLMSummaryCompactor(
                summary_model=self.summary_model,
                config=self.config,
                thresholds=self.thresholds,
                call_kwargs=summary_call_kwargs,
            )

    def compute_budget(
        self,
        raw_messages: Sequence[AnyMessage],
        *,
        event: SummarizationEvent | None = None,
        effective_messages: Sequence[AnyMessage] | None = None,
        model_id: str | None = None,
        system_message: SystemMessage | str | None = None,
        tools: Sequence[Any] | None = None,
        model_settings: Mapping[str, Any] | None = None,
        reclaimed_tokens: int = 0,
    ) -> ContextBudget:
        return estimate_request_budget(
            raw_messages,
            event=event,
            effective_messages=effective_messages,
            context_window=self.context_window,
            model_id=model_id if model_id is not None else getattr(self.model, "_deep_agent_model_id", None),
            system_message=system_message,
            tools=tools,
            configured_max_output=configured_max_output_tokens(self.model, model_settings),
            reclaimed_tokens=reclaimed_tokens,
        )

    def should_prune(self, effective_messages: Sequence[AnyMessage], budget: ContextBudget) -> bool:
        if not effective_messages:
            return False
        if budget.over_budget:
            return True
        kind, value = self.thresholds.prune_trigger
        if kind == "messages":
            return len(effective_messages) >= int(value)
        limit = self.thresholds.prune_trigger_tokens(self.context_window)
        return limit is not None and budget.estimated_input_tokens >= limit

    def should_auto_summarize(self, effective_messages: Sequence[AnyMessage], budget: ContextBudget) -> bool:
        if not effective_messages:
            return False
        if budget.over_budget:
            return True
        kind, value = self.thresholds.auto_trigger
        if kind == "messages":
            return len(effective_messages) >= int(value)
        limit = self.thresholds.auto_trigger_tokens(self.context_window)
        return limit is not None and budget.estimated_input_tokens >= limit

    def is_tool_eligible(self, effective_messages: Sequence[AnyMessage], budget: ContextBudget) -> bool:
        if not effective_messages:
            return False
        kind, value = self.thresholds.auto_trigger
        if kind == "messages":
            return len(effective_messages) >= max(1, int(int(value) * 0.5))
        limit = self.thresholds.tool_eligibility_tokens(self.context_window)
        return limit is not None and budget.estimated_input_tokens >= limit

    def determine_cutoff(
        self,
        effective_messages: Sequence[AnyMessage],
        *,
        reason: CompactionReason,
        force: bool,
    ) -> int:
        if not effective_messages:
            return 0
        # Manual force=True compresses ALL completed messages into summary + task state.
        if reason == "manual" and force:
            if len(effective_messages) == 1 and is_summary_message(effective_messages[0]):
                return 0
            return len(effective_messages)
        cutoff = determine_keep_cutoff(
            effective_messages,
            self.thresholds.auto_keep,
            context_window=self.context_window,
        )
        if cutoff == 0 and reason == "overflow" and len(effective_messages) > 1:
            candidate = find_safe_cutoff_point(effective_messages, max(1, len(effective_messages) - 1))
            if candidate == 1 and is_summary_message(effective_messages[0]):
                return 0
            return candidate if 0 < candidate <= len(effective_messages) else 0
        return cutoff

    def resolve_live_overlay(self, event: SummarizationEvent | None) -> str:
        """Return compact live runtime-state overlay text when post-compaction volatile state exists."""
        if event is None or self.live_overlay_provider is None:
            return ""
        try:
            return self.live_overlay_provider() or ""
        except Exception:  # noqa: BLE001
            return ""

    def _resolve_task_state(
        self,
        raw_messages: Sequence[AnyMessage],
        explicit: StructuredTaskState | None,
    ) -> StructuredTaskState | None:
        if explicit is not None:
            return explicit
        if self.task_state_provider is None:
            return None
        try:
            return self.task_state_provider(raw_messages)
        except Exception:  # noqa: BLE001
            logger.debug("Task state collection failed during compaction", exc_info=True)
            return None

    # ------------------------------------------------------------------
    # Shared compaction planning & finalization (used by compact/acompact)
    # ------------------------------------------------------------------

    def _prepare_compaction(
        self,
        *,
        raw_messages: Sequence[AnyMessage],
        previous_event: SummarizationEvent | None,
        session_id: str | None,
        reason: CompactionReason,
        force: bool,
        task_state: StructuredTaskState | None,
        system_message: SystemMessage | str | None,
        tools: Sequence[Any] | None,
        effective_override: Sequence[AnyMessage] | None,
    ) -> _CompactionPlan | CompactionOutcome:
        started = time.perf_counter()
        effective = (
            list(effective_override)
            if effective_override is not None
            else apply_event_to_messages(raw_messages, previous_event)
        )
        budget = self.compute_budget(
            raw_messages,
            event=previous_event,
            effective_messages=effective,
            system_message=system_message,
            tools=tools,
        )
        before_tokens = budget.estimated_input_tokens
        if not force and reason in {"manual", "tool"} and not self.is_tool_eligible(effective, budget):
            return CompactionOutcome(
                status="ineligible",
                before_tokens=before_tokens,
                window_tokens=self.context_window,
            )
        cutoff = self.determine_cutoff(effective, reason=reason, force=force)
        if cutoff <= 0:
            return CompactionOutcome(
                status="nothing_to_compact",
                before_tokens=before_tokens,
                window_tokens=self.context_window,
            )
        unpruned_effective = apply_event_to_messages(raw_messages, previous_event)
        archive_slice = list(unpruned_effective[:cutoff]) if len(unpruned_effective) >= cutoff else list(effective[:cutoff])
        return _CompactionPlan(
            to_summarize=list(effective[:cutoff]),
            archive_messages=archive_slice,
            preserved=list(effective[cutoff:]),
            session_id=self.archive.resolve_session_id(session_id),
            task_state=self._resolve_task_state(raw_messages, task_state),
            before_tokens=before_tokens,
            cutoff=cutoff,
            started=started,
        )

    def _finalize_compaction(
        self,
        plan: _CompactionPlan,
        draft: CompactionDraft,
        *,
        file_path: str | None,
        files_update: dict[str, Any],
        raw_messages: Sequence[AnyMessage],
        previous_event: SummarizationEvent | None,
        reason: CompactionReason,
        system_message: SystemMessage | str | None,
        tools: Sequence[Any] | None,
    ) -> CompactionOutcome:
        summary_msg = build_summary_message(draft.summary, file_path=file_path, task_state=plan.task_state)
        state_cutoff = compute_state_cutoff(previous_event, plan.cutoff, raw_messages)
        new_event = build_summarization_event(
            raw_messages,
            state_cutoff=state_cutoff,
            summary_message=summary_msg,
            file_path=file_path,
        )
        post_messages = [summary_msg, *(drop_bound_reasoning(m) for m in plan.preserved)]
        after_tokens = estimate_messages_tokens(post_messages, system_message=system_message, tools=tools)
        duration_ms = (time.perf_counter() - plan.started) * 1000.0
        rec = CompactionMetricsRecord(
            reason=reason,
            compactor=draft.compactor_name,
            status="compacted",
            before_tokens=plan.before_tokens,
            after_tokens=after_tokens,
            summarized_count=len(plan.to_summarize),
            duration_ms=duration_ms,
            summary_model=draft.model_name,
            fallback_used=draft.fallback_used,
            summary_input_tokens=draft.summary_input_tokens,
            summary_output_tokens=draft.summary_output_tokens,
        )
        self.metrics.record_compaction(rec)
        logger.info(
            "Context compacted: reason=%s compactor=%s model=%s messages=%d tokens=%d->%d saved=%d duration_ms=%.1f fallback=%s",
            rec.reason,
            rec.compactor,
            rec.summary_model,
            rec.summarized_count,
            rec.before_tokens,
            rec.after_tokens,
            rec.saved_tokens,
            rec.duration_ms,
            rec.fallback_used,
        )
        msg = (
            f"Conversation compacted. Summarized {len(plan.to_summarize)} messages "
            f"(~{plan.before_tokens:,} → ~{after_tokens:,} est. tokens)."
        )
        return CompactionOutcome(
            status="compacted",
            event=new_event,
            session_id=plan.session_id,
            before_tokens=plan.before_tokens,
            after_tokens=after_tokens,
            window_tokens=self.context_window,
            summarized_count=len(plan.to_summarize),
            file_path=file_path,
            files_update=files_update,
            message=msg,
            preserved_messages=tuple(plan.preserved),
            effective_cutoff=plan.cutoff,
            metrics=rec,
        )

    def _compact_args(
        self,
        *,
        raw_messages: Sequence[AnyMessage],
        previous_event: SummarizationEvent | None,
        session_id: str | None,
        reason: CompactionReason,
        instructions: str | None,
        force: bool,
        task_state: StructuredTaskState | None,
        system_message: SystemMessage | str | None,
        tools: Sequence[Any] | None,
        effective_override: Sequence[AnyMessage] | None,
    ) -> dict[str, Any]:
        return {
            "raw_messages": raw_messages,
            "previous_event": previous_event,
            "session_id": session_id,
            "reason": reason,
            "force": force,
            "task_state": task_state,
            "system_message": system_message,
            "tools": tools,
            "effective_override": effective_override,
        }

    def _finalize_prepared(
        self,
        prepared: _CompactionPlan,
        file_path: str,
        files_update: Mapping[str, Any] | None,
        draft: Any,
        *,
        raw_messages: Sequence[AnyMessage],
        previous_event: SummarizationEvent | None,
        reason: CompactionReason,
        system_message: SystemMessage | str | None,
        tools: Sequence[Any] | None,
    ) -> CompactionOutcome:
        return self._finalize_compaction(
            prepared,
            draft,
            file_path=file_path,
            files_update=files_update,
            raw_messages=raw_messages,
            previous_event=previous_event,
            reason=reason,
            system_message=system_message,
            tools=tools,
        )

    def compact(
        self,
        *,
        raw_messages: Sequence[AnyMessage],
        previous_event: SummarizationEvent | None = None,
        session_id: str | None = None,
        reason: CompactionReason = "manual",
        instructions: str | None = None,
        force: bool = False,
        task_state: StructuredTaskState | None = None,
        state_files: Mapping[str, Any] | None = None,
        system_message: SystemMessage | str | None = None,
        tools: Sequence[Any] | None = None,
        effective_override: Sequence[AnyMessage] | None = None,
    ) -> CompactionOutcome:
        """Synchronously execute compaction and return a typed `CompactionOutcome`."""
        prep_kw = self._compact_args(
            raw_messages=raw_messages, previous_event=previous_event, session_id=session_id,
            reason=reason, instructions=instructions, force=force, task_state=task_state,
            system_message=system_message, tools=tools, effective_override=effective_override,
        )
        prepared = self._prepare_compaction(**prep_kw)
        if isinstance(prepared, CompactionOutcome):
            return prepared
        _, file_path, files_update = self.archive.offload_history(
            prepared.archive_messages, session_id=prepared.session_id, state_files=state_files,
        )
        draft = self.compactor.summarize(
            prepared.to_summarize, file_path=file_path, instructions=instructions,
            has_task_state=bool(prepared.task_state and prepared.task_state.has_content()),
        )
        return self._finalize_prepared(
            prepared, file_path, files_update, draft,
            raw_messages=raw_messages, previous_event=previous_event, reason=reason,
            system_message=system_message, tools=tools,
        )

    async def acompact(
        self,
        *,
        raw_messages: Sequence[AnyMessage],
        previous_event: SummarizationEvent | None = None,
        session_id: str | None = None,
        reason: CompactionReason = "manual",
        instructions: str | None = None,
        force: bool = False,
        task_state: StructuredTaskState | None = None,
        state_files: Mapping[str, Any] | None = None,
        system_message: SystemMessage | str | None = None,
        tools: Sequence[Any] | None = None,
        effective_override: Sequence[AnyMessage] | None = None,
    ) -> CompactionOutcome:
        """Asynchronously execute compaction and return a typed `CompactionOutcome`."""
        prep_kw = self._compact_args(
            raw_messages=raw_messages, previous_event=previous_event, session_id=session_id,
            reason=reason, instructions=instructions, force=force, task_state=task_state,
            system_message=system_message, tools=tools, effective_override=effective_override,
        )
        prepared = await asyncio.to_thread(self._prepare_compaction, **prep_kw)
        if isinstance(prepared, CompactionOutcome):
            return prepared
        _, file_path, files_update = await self.archive.aoffload_history(
            prepared.archive_messages, session_id=prepared.session_id, state_files=state_files,
        )
        draft = await self.compactor.asummarize(
            prepared.to_summarize, file_path=file_path, instructions=instructions,
            has_task_state=bool(prepared.task_state and prepared.task_state.has_content()),
        )
        return self._finalize_prepared(
            prepared, file_path, files_update, draft,
            raw_messages=raw_messages, previous_event=previous_event, reason=reason,
            system_message=system_message, tools=tools,
        )

    # ------------------------------------------------------------------
    # Shared model-call preflight & recovery helpers
    # ------------------------------------------------------------------

    def _preflight_model_call(
        self,
        *,
        raw_messages: Sequence[AnyMessage],
        event: SummarizationEvent | None,
        system_message: SystemMessage | str | None,
        tools: Sequence[Any] | None,
        model_settings: Mapping[str, Any] | None,
        thread_key: str,
    ) -> _PreflightState:
        working = self.projector.visible_messages(raw_messages, event)
        budget = self.compute_budget(
            raw_messages,
            event=event,
            effective_messages=working,
            system_message=system_message,
            tools=tools,
            model_settings=model_settings,
        )
        if self.should_prune(working, budget):
            working, reclaimed, _ = self.projector.prune_stage1(working, event, thread_key=thread_key)
            if reclaimed > 0:
                self.metrics.record_prune(reclaimed)
                budget = self.compute_budget(
                    raw_messages,
                    event=event,
                    effective_messages=working,
                    system_message=system_message,
                    tools=tools,
                    model_settings=model_settings,
                    reclaimed_tokens=reclaimed,
                )
        sent_tokens = estimate_messages_tokens(working, system_message=system_message, tools=tools)
        return _PreflightState(
            working=working,
            budget=budget,
            sent_tokens=sent_tokens,
            needs_auto_compact=self.should_auto_summarize(working, budget),
        )

    def _try_escalation1(
        self,
        working: Sequence[AnyMessage],
        *,
        sent_tokens: int,
        budget: ContextBudget,
        system_message: SystemMessage | str | None,
        tools: Sequence[Any] | None,
    ) -> tuple[list[AnyMessage], int] | None:
        self.metrics.record_overflow_recovery()
        esc1 = self.recovery.escalation1_shrink(working)
        esc1_tokens = estimate_messages_tokens(esc1, system_message=system_message, tools=tools)
        if esc1_tokens < sent_tokens and (budget.input_budget is None or esc1_tokens <= budget.input_budget):
            return esc1, esc1_tokens
        return None

    @staticmethod
    def _select_compacted_view(
        outcome: CompactionOutcome,
        fallback_messages: list[AnyMessage],
    ) -> tuple[list[AnyMessage], SummarizationEvent | None, str | None]:
        if outcome.status == "compacted" and outcome.event is not None:
            compacted = [outcome.event["summary_message"], *(drop_bound_reasoning(m) for m in outcome.preserved_messages)]
            return compacted, outcome.event, outcome.session_id
        return fallback_messages, None, None

    @staticmethod
    def _wrap_fit_error(fit_err: ContextOverflowError, overflow_error: Exception | None) -> ContextOverflowError:
        if overflow_error is not None:
            return ContextOverflowError(OVERFLOW_TERMINAL_MSG)
        return fit_err

    def _prepare_post_overflow_retry(
        self,
        exc: Exception,
        overflow_error: Exception | None,
        final_msgs: Sequence[AnyMessage],
        *,
        system_message: SystemMessage | str | None,
        tools: Sequence[Any] | None,
    ) -> int:
        if not is_context_overflow_error(exc):
            raise exc
        if overflow_error is not None:
            raise ContextOverflowError(OVERFLOW_TERMINAL_MSG) from exc
        self.metrics.record_overflow_recovery()
        return estimate_messages_tokens(final_msgs, system_message=system_message, tools=tools)

    def run_model_call(
        self,
        *,
        raw_messages: Sequence[AnyMessage],
        invoke: Callable[[list[AnyMessage]], Any],
        event: SummarizationEvent | None = None,
        session_id: str | None = None,
        system_message: SystemMessage | str | None = None,
        tools: Sequence[Any] | None = None,
        model_settings: Mapping[str, Any] | None = None,
        thread_key: str = "",
    ) -> ModelCallExecution:
        """Execute Stage 0 -> Stage 1 -> Stage 2 + ContextOverflowRecovery synchronously."""
        pre = self._preflight_model_call(
            raw_messages=raw_messages, event=event, system_message=system_message,
            tools=tools, model_settings=model_settings, thread_key=thread_key,
        )
        working, sent_tokens, overflow_error = pre.working, pre.sent_tokens, None

        if not pre.needs_auto_compact:
            try:
                return ModelCallExecution(response=invoke(working))
            except Exception as exc:  # noqa: BLE001
                if not is_context_overflow_error(exc):
                    raise
                overflow_error = exc
                if (esc1 := self._try_escalation1(working, sent_tokens=sent_tokens, budget=pre.budget, system_message=system_message, tools=tools)) is not None:
                    esc1_msgs, esc1_tokens = esc1
                    try:
                        return ModelCallExecution(response=invoke(esc1_msgs))
                    except Exception as exc2:  # noqa: BLE001
                        if not is_context_overflow_error(exc2):
                            raise
                        overflow_error, working, sent_tokens = exc2, esc1_msgs, esc1_tokens

        outcome = self.compact(
            raw_messages=raw_messages, previous_event=event, session_id=session_id,
            reason="overflow" if overflow_error is not None else "auto",
            force=False, system_message=system_message, tools=tools, effective_override=working,
        )
        compacted_msgs, new_event, new_sid = self._select_compacted_view(outcome, working)
        try:
            final_msgs, new_event, replacements = self.recovery.fit_post_compaction(
                compacted_msgs, new_event, raw_messages, system_message=system_message,
                tools=tools, rejected_tokens=sent_tokens if overflow_error is not None else None,
                input_budget=pre.budget.input_budget,
            )
        except ContextOverflowError as fit_err:
            raise self._wrap_fit_error(fit_err, overflow_error) from (overflow_error or fit_err)

        try:
            response = invoke(final_msgs)
        except Exception as exc:  # noqa: BLE001
            rejected = self._prepare_post_overflow_retry(exc, overflow_error, final_msgs, system_message=system_message, tools=tools)
            try:
                retry_msgs, new_event, extra_repl = self.recovery.fit_post_compaction(
                    final_msgs, new_event, raw_messages, system_message=system_message,
                    tools=tools, rejected_tokens=rejected, input_budget=pre.budget.input_budget,
                )
            except ContextOverflowError:
                raise ContextOverflowError(OVERFLOW_TERMINAL_MSG) from exc
            replacements.extend(extra_repl)
            try:
                response = invoke(retry_msgs)
            except Exception as final_exc:  # noqa: BLE001
                if is_context_overflow_error(final_exc):
                    raise ContextOverflowError(OVERFLOW_TERMINAL_MSG) from final_exc
                raise
        return ModelCallExecution(response=response, event=new_event, session_id=new_sid, replacements=tuple(replacements))

    async def arun_model_call(
        self,
        *,
        raw_messages: Sequence[AnyMessage],
        ainvoke: Callable[[list[AnyMessage]], Awaitable[Any]],
        event: SummarizationEvent | None = None,
        session_id: str | None = None,
        system_message: SystemMessage | str | None = None,
        tools: Sequence[Any] | None = None,
        model_settings: Mapping[str, Any] | None = None,
        thread_key: str = "",
    ) -> ModelCallExecution:
        """Async twin of `run_model_call` sharing the identical preflight and recovery contract."""
        pre = self._preflight_model_call(
            raw_messages=raw_messages, event=event, system_message=system_message,
            tools=tools, model_settings=model_settings, thread_key=thread_key,
        )
        working, sent_tokens, overflow_error = pre.working, pre.sent_tokens, None

        if not pre.needs_auto_compact:
            try:
                return ModelCallExecution(response=await ainvoke(working))
            except Exception as exc:  # noqa: BLE001
                if not is_context_overflow_error(exc):
                    raise
                overflow_error = exc
                if (esc1 := self._try_escalation1(working, sent_tokens=sent_tokens, budget=pre.budget, system_message=system_message, tools=tools)) is not None:
                    esc1_msgs, esc1_tokens = esc1
                    try:
                        return ModelCallExecution(response=await ainvoke(esc1_msgs))
                    except Exception as exc2:  # noqa: BLE001
                        if not is_context_overflow_error(exc2):
                            raise
                        overflow_error, working, sent_tokens = exc2, esc1_msgs, esc1_tokens

        outcome = await self.acompact(
            raw_messages=raw_messages, previous_event=event, session_id=session_id,
            reason="overflow" if overflow_error is not None else "auto",
            force=False, system_message=system_message, tools=tools, effective_override=working,
        )
        compacted_msgs, new_event, new_sid = self._select_compacted_view(outcome, working)
        try:
            final_msgs, new_event, replacements = await self.recovery.afit_post_compaction(
                compacted_msgs, new_event, raw_messages, system_message=system_message,
                tools=tools, rejected_tokens=sent_tokens if overflow_error is not None else None,
                input_budget=pre.budget.input_budget,
            )
        except ContextOverflowError as fit_err:
            raise self._wrap_fit_error(fit_err, overflow_error) from (overflow_error or fit_err)

        try:
            response = await ainvoke(final_msgs)
        except Exception as exc:  # noqa: BLE001
            rejected = self._prepare_post_overflow_retry(exc, overflow_error, final_msgs, system_message=system_message, tools=tools)
            try:
                retry_msgs, new_event, extra_repl = await self.recovery.afit_post_compaction(
                    final_msgs, new_event, raw_messages, system_message=system_message,
                    tools=tools, rejected_tokens=rejected, input_budget=pre.budget.input_budget,
                )
            except ContextOverflowError:
                raise ContextOverflowError(OVERFLOW_TERMINAL_MSG) from exc
            replacements.extend(extra_repl)
            try:
                response = await ainvoke(retry_msgs)
            except Exception as final_exc:  # noqa: BLE001
                if is_context_overflow_error(final_exc):
                    raise ContextOverflowError(OVERFLOW_TERMINAL_MSG) from final_exc
                raise
        return ModelCallExecution(response=response, event=new_event, session_id=new_sid, replacements=tuple(replacements))


__all__ = [
    "ContextManager",
    "LiveOverlayProvider",
    "SUMMARIZATION_EVENT_KEY",
    "SUMMARIZATION_SESSION_ID_KEY",
    "TaskStateProvider",
]
