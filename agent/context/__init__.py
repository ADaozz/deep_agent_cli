"""Unified context management domain package.

Keep top-level imports pure/lightweight so cold CLI startup never pulls in
LangChain/LangGraph eagerly. Import heavy adapters from their submodules
(e.g. ``agent.context.manager``) when constructing an agent.
"""

from agent.context.contracts import (
    CompactionConfig,
    CompactionMetricsRecord,
    CompactionReason,
    ContextBudget,
    ContextThresholds,
    DEFAULT_COMPACTION_THRESHOLD,
    DEFAULT_MAX_SUMMARY_TOKENS,
    PruneStats,
    StructuredTaskState,
    compute_reserved_output_tokens,
    derive_context_thresholds,
    estimate_text_tokens,
    render_task_state,
)

__all__ = [
    "CompactionConfig",
    "CompactionMetricsRecord",
    "CompactionReason",
    "ContextBudget",
    "ContextThresholds",
    "DEFAULT_COMPACTION_THRESHOLD",
    "DEFAULT_MAX_SUMMARY_TOKENS",
    "PruneStats",
    "StructuredTaskState",
    "compute_reserved_output_tokens",
    "derive_context_thresholds",
    "estimate_text_tokens",
    "render_task_state",
]
