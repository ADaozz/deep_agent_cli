"""Pure domain contracts for context budgeting, compaction policies, and task state.

Stdlib-only module so bootstrap, context, middleware, runtime, and CLI layers
can depend inward on one authoritative contract set without framework coupling.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import re
from typing import Any, Literal

DEFAULT_COMPACTION_THRESHOLD = 0.85
DEFAULT_MAX_SUMMARY_TOKENS = 6000
MIN_SUMMARY_TOKENS = 256
MAX_SUMMARY_TOKENS = 65_536
DEFAULT_UNKNOWN_WINDOW_TRIGGER_TOKENS = 170_000
DEFAULT_UNKNOWN_WINDOW_PRUNE_TOKENS = 119_000
DEFAULT_UNKNOWN_SUMMARY_INPUT_BUDGET = 48_000
DEFAULT_SUMMARY_PROMPT_OVERHEAD = 1_600
MEDIA_BLOCK_TOKEN_ESTIMATE = 1_200

CompactionReason = Literal["auto", "manual", "tool", "overflow"]
ThresholdSpec = tuple[Literal["fraction", "tokens", "messages"], float | int]


@dataclass(frozen=True)
class CompactionConfig:
    """Typed ``agent.compaction`` settings.

    Defaults:
    - ``threshold = 0.85``
    - ``model = None`` (inherit active main model)
    - ``reasoning_effort = None`` (inherit active main model's reasoning effort)
    - ``max_summary_tokens = 6000``
    """

    threshold: float = DEFAULT_COMPACTION_THRESHOLD
    model: str | None = None
    reasoning_effort: str | None = None
    max_summary_tokens: int = DEFAULT_MAX_SUMMARY_TOKENS

    def __post_init__(self) -> None:
        th = self.threshold
        if isinstance(th, bool) or not isinstance(th, (int, float)) or not (0 < float(th) <= 1):
            raise ValueError("agent.compaction.threshold must be a number greater than 0 and at most 1")
        object.__setattr__(self, "threshold", float(th))
        if self.model is not None:
            if not isinstance(self.model, str) or not self.model.strip():
                raise ValueError("agent.compaction.model must be a non-empty model ID or null")
            object.__setattr__(self, "model", self.model.strip())
        if self.reasoning_effort is not None:
            if not isinstance(self.reasoning_effort, str) or not self.reasoning_effort.strip():
                raise ValueError("agent.compaction.reasoning_effort must be a non-empty string or null")
            object.__setattr__(self, "reasoning_effort", self.reasoning_effort.strip())
        mst = self.max_summary_tokens
        if isinstance(mst, bool) or not isinstance(mst, int) or not (MIN_SUMMARY_TOKENS <= mst <= MAX_SUMMARY_TOKENS):
            raise ValueError(
                f"agent.compaction.max_summary_tokens must be an integer between {MIN_SUMMARY_TOKENS} and {MAX_SUMMARY_TOKENS}"
            )

    def effective_trigger_fraction(self, model_fraction: float | None = None) -> float:
        configured = float(self.threshold)
        return configured if model_fraction is None else min(float(model_fraction), configured)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> CompactionConfig:
        if not data:
            return cls()
        if not isinstance(data, Mapping):
            raise ValueError("agent.compaction must be a mapping")
        allowed = {"threshold", "model", "reasoning_effort", "max_summary_tokens"}
        if unknown := set(data) - allowed:
            raise ValueError(f"agent.compaction has unsupported fields: {', '.join(sorted(unknown))}")
        return cls(
            threshold=data.get("threshold", DEFAULT_COMPACTION_THRESHOLD),
            model=data.get("model"),
            reasoning_effort=data.get("reasoning_effort"),
            max_summary_tokens=data.get("max_summary_tokens", DEFAULT_MAX_SUMMARY_TOKENS),
        )


@dataclass(frozen=True)
class ContextBudget:
    """Unified request-level context budget snapshot."""

    last_input_tokens: int | None
    estimated_input_tokens: int
    cached_input_tokens: int | None
    effective_context_limit: int
    reserved_output_tokens: int
    available_input_tokens: int | None
    last_output_tokens: int | None = None
    pending_delta_tokens: int = 0
    usage_valid: bool = False

    @property
    def input_budget(self) -> int | None:
        if self.effective_context_limit <= 0:
            return None
        return max(1, self.effective_context_limit - self.reserved_output_tokens)

    @property
    def estimated_percent(self) -> float | None:
        if self.effective_context_limit <= 0:
            return None
        return self.estimated_input_tokens / self.effective_context_limit * 100.0

    @property
    def last_percent(self) -> float | None:
        if self.effective_context_limit <= 0 or self.last_input_tokens is None:
            return None
        return self.last_input_tokens / self.effective_context_limit * 100.0

    @property
    def over_budget(self) -> bool:
        budget = self.input_budget
        return budget is not None and self.estimated_input_tokens > budget

    def as_usage_dict(self) -> dict[str, int]:
        """Compatibility dict view for legacy callers expecting usage_metadata-shaped keys."""
        if self.last_input_tokens is None:
            return {}
        out: dict[str, int] = {"input_tokens": self.last_input_tokens}
        if self.last_output_tokens is not None:
            out["output_tokens"] = self.last_output_tokens
            out["total_tokens"] = self.last_input_tokens + self.last_output_tokens
        if self.cached_input_tokens is not None:
            out["cached_input_tokens"] = self.cached_input_tokens
        return out


@dataclass(frozen=True)
class ContextThresholds:
    """Coordinated thresholds for Stage 1 deterministic pruning and Stage 2 LLM compaction."""

    prune_trigger: ThresholdSpec
    prune_keep: ThresholdSpec
    auto_trigger: ThresholdSpec
    auto_keep: ThresholdSpec
    summary_input_budget: int
    max_arg_length: int = 2_000
    truncation_text: str = "...(argument truncated)"

    def prune_trigger_tokens(self, context_window: int) -> int | None:
        kind, value = self.prune_trigger
        if kind == "tokens":
            return int(value)
        if kind == "fraction" and context_window > 0:
            return max(1, int(context_window * float(value)))
        return None

    def auto_trigger_tokens(self, context_window: int) -> int | None:
        kind, value = self.auto_trigger
        if kind == "tokens":
            return int(value)
        if kind == "fraction" and context_window > 0:
            return max(1, int(context_window * float(value)))
        return None

    def tool_eligibility_tokens(self, context_window: int) -> int | None:
        auto = self.auto_trigger_tokens(context_window)
        return max(1, int(auto * 0.5)) if auto is not None else None


@dataclass(frozen=True)
class PruneStats:
    """Diagnostic summary for one deterministic Stage 1 pruning pass."""

    modified: bool = False
    superseded_reads: int = 0
    duplicate_execs: int = 0
    pruned_tool_results: int = 0
    truncated_tool_calls: int = 0
    omitted_media_blocks: int = 0


@dataclass(frozen=True)
class CompactionMetricsRecord:
    """Measured telemetry for one compaction or overflow-recovery event."""

    reason: CompactionReason
    compactor: str
    status: str
    before_tokens: int
    after_tokens: int
    summarized_count: int
    duration_ms: float
    summary_model: str = ""
    fallback_used: bool = False
    summary_input_tokens: int | None = None
    summary_output_tokens: int | None = None

    @property
    def saved_tokens(self) -> int:
        return max(0, self.before_tokens - self.after_tokens)

    @property
    def compression_ratio(self) -> float:
        if self.before_tokens <= 0:
            return 1.0
        return self.after_tokens / self.before_tokens


@dataclass(frozen=True)
class CompactionOutcome:
    """Typed result returned by `ContextManager.compact()` / `acompact()`."""

    status: Literal["compacted", "ineligible", "nothing_to_compact", "failed"]
    event: Any = None
    session_id: str | None = None
    before_tokens: int | None = None
    after_tokens: int | None = None
    window_tokens: int = 0
    summarized_count: int = 0
    file_path: str | None = None
    files_update: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    preserved_messages: tuple[Any, ...] = ()
    effective_cutoff: int = 0
    metrics: CompactionMetricsRecord | None = None


def compute_reserved_output_tokens(
    context_window: int,
    *,
    configured_max_output: int | None = None,
) -> int:
    """Reserve explicit output tokens or conservative headroom for the next model response."""
    if context_window <= 0:
        return configured_max_output if isinstance(configured_max_output, int) and configured_max_output > 0 else 0
    if isinstance(configured_max_output, int) and not isinstance(configured_max_output, bool) and configured_max_output > 0:
        return min(configured_max_output, max(1, context_window // 2))
    return min(16_384, max(256, int(context_window * 0.08)))


def derive_context_thresholds(
    config: CompactionConfig,
    *,
    context_window: int,
    summary_context_window: int | None = None,
    model_default_fraction: float = DEFAULT_COMPACTION_THRESHOLD,
) -> ContextThresholds:
    """Derive unified Stage 1 pruning and Stage 2 summarization thresholds.

    Invariant: Stage 1 deterministic pruning ALWAYS triggers strictly before
    Stage 2 LLM summarization so cheap context reclamation runs first.
    """
    eff_summary_window = (
        summary_context_window
        if (summary_context_window and summary_context_window > 0)
        else context_window
    )
    if eff_summary_window and eff_summary_window > 0:
        summary_budget = max(
            2_048,
            int(eff_summary_window * 0.65)
            - min(config.max_summary_tokens, eff_summary_window // 3)
            - DEFAULT_SUMMARY_PROMPT_OVERHEAD,
        )
    else:
        summary_budget = DEFAULT_UNKNOWN_SUMMARY_INPUT_BUDGET

    if context_window > 0:
        auto_frac = config.effective_trigger_fraction(model_default_fraction)
        if auto_frac <= 0.02:
            prune_frac = max(0.0001, round(auto_frac * 0.75, 6))
        elif auto_frac <= 0.15:
            prune_frac = max(0.01, round(auto_frac * 0.65, 4))
        else:
            prune_frac = round(max(0.15, min(auto_frac - 0.15, auto_frac * 0.75)), 4)
        if prune_frac >= auto_frac:
            prune_frac = max(0.0001, round(auto_frac * 0.75, 6))
        auto_keep_frac = round(min(0.10, auto_frac / 2.0), 4)
        prune_keep_frac = min(max(auto_keep_frac * 1.5, 0.12), prune_frac * 0.5)
        prune_keep_frac = round(prune_keep_frac, 6 if prune_frac < 0.02 else 4)
        return ContextThresholds(
            prune_trigger=("fraction", prune_frac),
            prune_keep=("fraction", prune_keep_frac),
            auto_trigger=("fraction", auto_frac),
            auto_keep=("fraction", auto_keep_frac),
            summary_input_budget=summary_budget,
        )

    return ContextThresholds(
        prune_trigger=("tokens", DEFAULT_UNKNOWN_WINDOW_PRUNE_TOKENS),
        prune_keep=("messages", 10),
        auto_trigger=("tokens", DEFAULT_UNKNOWN_WINDOW_TRIGGER_TOKENS),
        auto_keep=("messages", 6),
        summary_input_budget=summary_budget,
    )


def estimate_text_tokens(text: str) -> int:
    """Fast CJK/code-aware token estimate (stdlib-only, O(N))."""
    if not text:
        return 0
    total = len(text)
    extra_bytes = len(text.encode("utf-8", errors="ignore")) - total
    non_ascii_est = min(total, (extra_bytes + 1) // 2)
    ascii_est = max(0, total - non_ascii_est)
    tokens = int(ascii_est / 3.5 + non_ascii_est / 1.5)
    return max(1, tokens)


@dataclass(frozen=True)
class StructuredTaskState:
    """Runtime-authoritative coding-agent task snapshot (read-only context projection)."""

    original_request: str = ""
    constraints_and_corrections: tuple[str, ...] = ()
    git_branch: str = ""
    git_base_commit: str = ""
    git_dirty_files: tuple[str, ...] = ()
    files_created: tuple[str, ...] = ()
    files_modified: tuple[str, ...] = ()
    files_deleted: tuple[str, ...] = ()
    files_read: tuple[str, ...] = ()
    failed_attempts: tuple[str, ...] = ()
    executed_tests: tuple[str, ...] = ()
    subagent_tasks: tuple[str, ...] = ()
    running_executions: tuple[str, ...] = ()
    approvals_summary: str = ""
    pending_interaction: str = ""
    runtime_modes: str = ""

    def has_content(self) -> bool:
        return any((
            self.original_request,
            self.constraints_and_corrections,
            self.git_branch,
            self.git_base_commit,
            self.git_dirty_files,
            self.files_created,
            self.files_modified,
            self.files_deleted,
            self.files_read,
            self.failed_attempts,
            self.executed_tests,
            self.subagent_tasks,
            self.running_executions,
            self.approvals_summary,
            self.pending_interaction,
            self.runtime_modes,
        ))


_RUNTIME_TAG_RE = re.compile(r"(?i)(</?runtime_(?:task|live)_state\b[^>]*>)")


def _escape_runtime_tags(text: str) -> str:
    return _RUNTIME_TAG_RE.sub(lambda m: m.group(1).replace("<", "&lt;").replace(">", "&gt;"), text)


def _trim_line(text: str, limit: int) -> str:
    clean = _escape_runtime_tags(" ".join(str(text).split()))
    return clean if len(clean) <= limit else f"{clean[: max(1, limit - 1)]}…"


def _format_list(items: tuple[str, ...], *, max_items: int, item_limit: int) -> list[str]:
    shown = [f"- {_trim_line(item, item_limit)}" for item in items[:max_items]]
    if len(items) > max_items:
        shown.append(f"- … (+{len(items) - max_items} more)")
    return shown


def render_task_state(state: StructuredTaskState, *, max_chars: int = 4_500) -> str:
    """Render a bounded, authoritative read-only task-state block for post-compaction continuity."""
    if not state.has_content():
        return ""
    lines: list[str] = [
        '<runtime_task_state authority="runtime_readonly">',
        "NOTE: Projected by Runtime for continuity only. Do NOT infer permissions, approvals, or execution status beyond live Runtime enforcement.",
    ]
    if state.original_request:
        lines.append(f"Original request: {_trim_line(state.original_request, 400)}")
    if state.constraints_and_corrections:
        lines.append("Constraints & follow-up corrections:")
        lines.extend(_format_list(state.constraints_and_corrections, max_items=8, item_limit=220))
    if state.git_branch or state.git_base_commit or state.git_dirty_files:
        git_head = " ".join(
            part
            for part in (
                f"branch={state.git_branch}" if state.git_branch else "",
                f"head={state.git_base_commit}" if state.git_base_commit else "",
            )
            if part
        )
        lines.append(f"Git workspace: {git_head or 'unknown'}")
        if state.git_dirty_files:
            lines.extend(_format_list(state.git_dirty_files, max_items=12, item_limit=140))
    for label, paths, cap in (
        ("Files created", state.files_created, 12),
        ("Files modified", state.files_modified, 16),
        ("Files deleted", state.files_deleted, 10),
        ("Files read", state.files_read, 16),
    ):
        if paths:
            shown = ", ".join(_trim_line(p, 120) for p in paths[:cap])
            if len(paths) > cap:
                shown += f" (+{len(paths) - cap} more)"
            lines.append(f"{label}: {shown}")
    if state.executed_tests:
        lines.append("Executed tests:")
        lines.extend(_format_list(state.executed_tests, max_items=8, item_limit=180))
    if state.failed_attempts:
        lines.append("Failed attempts:")
        lines.extend(_format_list(state.failed_attempts, max_items=8, item_limit=200))
    if state.subagent_tasks:
        lines.append("Subagent tasks (live Runtime state):")
        lines.extend(_format_list(state.subagent_tasks, max_items=8, item_limit=180))
    if state.running_executions:
        lines.append("Running processes (live Runtime state):")
        lines.extend(_format_list(state.running_executions, max_items=8, item_limit=180))
    if state.runtime_modes:
        lines.append(f"Runtime modes: {_trim_line(state.runtime_modes, 180)}")
    if state.approvals_summary:
        lines.append(f"Approvals journal: {_trim_line(state.approvals_summary, 200)}")
    if state.pending_interaction:
        lines.append(f"Pending interaction: {_trim_line(state.pending_interaction, 200)}")
    lines.append("</runtime_task_state>")
    rendered = "\n".join(lines)
    if len(rendered) <= max_chars:
        return rendered
    closing = "\n[truncated]\n</runtime_task_state>"
    return rendered[: max(64, max_chars - len(closing))].rstrip() + closing


@dataclass(frozen=True)
class ModelCallExecution:
    """Framework-neutral outcome of a managed model call returned to middleware adapters."""

    response: Any
    event: Any = None
    session_id: str | None = None
    replacements: tuple[Any, ...] = ()

    @property
    def has_state_update(self) -> bool:
        return self.event is not None or self.session_id is not None or bool(self.replacements)


__all__ = [
    "CompactionConfig",
    "CompactionMetricsRecord",
    "CompactionOutcome",
    "CompactionReason",
    "ContextBudget",
    "ContextThresholds",
    "DEFAULT_COMPACTION_THRESHOLD",
    "DEFAULT_MAX_SUMMARY_TOKENS",
    "DEFAULT_SUMMARY_PROMPT_OVERHEAD",
    "DEFAULT_UNKNOWN_SUMMARY_INPUT_BUDGET",
    "DEFAULT_UNKNOWN_WINDOW_PRUNE_TOKENS",
    "DEFAULT_UNKNOWN_WINDOW_TRIGGER_TOKENS",
    "MAX_SUMMARY_TOKENS",
    "MEDIA_BLOCK_TOKEN_ESTIMATE",
    "MIN_SUMMARY_TOKENS",
    "ModelCallExecution",
    "PruneStats",
    "StructuredTaskState",
    "ThresholdSpec",
    "compute_reserved_output_tokens",
    "derive_context_thresholds",
    "estimate_text_tokens",
    "render_task_state",
]
