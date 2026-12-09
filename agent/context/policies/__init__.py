"""Deterministic Stage 1 context pruning policies (deduplication, masking, tool-call compaction)."""

from agent.context.policies.deduplicate import (
    HistorySupersedeIndex,
    build_supersede_index,
    norm_command,
    norm_path,
)
from agent.context.policies.observation_masking import (
    DEFAULT_TOOL_MEDIA_BUDGET,
    head_tail_excerpt,
    limit_tool_media,
    mask_tool_observation,
    shrink_all_tool_messages,
    strip_media_blocks,
    tool_media_size,
)
from agent.context.policies.tool_compaction import (
    determine_keep_cutoff,
    find_safe_cutoff_point,
    prune_historical_context,
    truncate_ai_tool_calls,
)

__all__ = [
    "DEFAULT_TOOL_MEDIA_BUDGET",
    "HistorySupersedeIndex",
    "build_supersede_index",
    "determine_keep_cutoff",
    "find_safe_cutoff_point",
    "head_tail_excerpt",
    "limit_tool_media",
    "mask_tool_observation",
    "norm_command",
    "norm_path",
    "prune_historical_context",
    "shrink_all_tool_messages",
    "strip_media_blocks",
    "tool_media_size",
    "truncate_ai_tool_calls",
]
