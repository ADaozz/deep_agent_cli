"""Safe AI/Tool boundary slicing, mutation-arg truncation, and unified Stage 1 pruning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

from agent.context.budget import estimate_message_tokens
from agent.context.contracts import PruneStats, ThresholdSpec
from agent.context.policies.deduplicate import build_supersede_index
from agent.context.policies.observation_masking import mask_tool_observation
from agent.tools.catalog import FILE_MUTATION_TOOLS


def find_safe_cutoff_point(messages: Sequence[AnyMessage], cutoff_index: int) -> int:
    """Ensure cutoff_index never splits an AIMessage from its corresponding ToolMessages."""
    if cutoff_index <= 0:
        return 0
    if cutoff_index >= len(messages):
        return len(messages)
    if not isinstance(messages[cutoff_index], ToolMessage):
        return cutoff_index

    tool_call_ids: set[str] = set()
    idx = cutoff_index
    while idx < len(messages) and isinstance(messages[idx], ToolMessage):
        tcid = messages[idx].tool_call_id
        if tcid:
            tool_call_ids.add(str(tcid))
        idx += 1

    remaining = set(tool_call_ids)
    earliest_match: int | None = None
    for i in range(cutoff_index - 1, -1, -1):
        msg = messages[i]
        if isinstance(msg, AIMessage) and msg.tool_calls:
            ai_ids = {str(tc.get("id") or "") for tc in msg.tool_calls if tc.get("id")}
            if remaining & ai_ids:
                earliest_match = i
                remaining -= ai_ids
                if not remaining:
                    return earliest_match
    return earliest_match if earliest_match is not None else idx


def determine_keep_cutoff(
    messages: Sequence[AnyMessage],
    keep: ThresholdSpec,
    *,
    context_window: int,
) -> int:
    """Compute earliest safe cutoff index leaving the configured recent tail untouched."""
    if not messages:
        return 0
    kind, value = keep
    if kind == "messages":
        keep_count = max(0, int(value))
        if len(messages) <= keep_count:
            return 0
        return find_safe_cutoff_point(messages, len(messages) - keep_count)

    if kind == "fraction":
        if context_window <= 0:
            keep_count = 10
            if len(messages) <= keep_count:
                return 0
            return find_safe_cutoff_point(messages, len(messages) - keep_count)
        target_tokens = max(1, int(context_window * float(value)))
    else:
        target_tokens = max(1, int(value))

    tokens_kept = 0
    cutoff = 0
    for i in range(len(messages) - 1, -1, -1):
        msg_tokens = estimate_message_tokens(messages[i])
        if tokens_kept + msg_tokens > target_tokens:
            cutoff = i + 1
            break
        tokens_kept += msg_tokens
    if cutoff <= 0:
        return 0
    if cutoff >= len(messages):
        cutoff = max(0, len(messages) - 1)
    return find_safe_cutoff_point(messages, cutoff)


def truncate_ai_tool_calls(
    message: AIMessage,
    *,
    max_arg_length: int = 2_000,
    truncation_text: str = "...(argument truncated)",
    aggressive: bool = False,
) -> tuple[AIMessage, int]:
    """Clip large tool-call string arguments in older AIMessages (preserving `file_path`)."""
    if not message.tool_calls:
        return message, 0
    limit = min(max_arg_length, 400) if aggressive else max_arg_length
    target_tools = FILE_MUTATION_TOOLS - {"delete"}
    new_calls: list[Any] = []
    changed = 0
    for call in message.tool_calls:
        name = str(call.get("name") or "")
        args = call.get("args")
        if not isinstance(args, Mapping) or (not aggressive and name not in target_tools):
            new_calls.append(call)
            continue
        new_args: dict[str, Any] = {}
        call_modified = False
        for key, value in args.items():
            if key == "file_path":
                new_args[key] = value
                continue
            if isinstance(value, str) and len(value) > limit:
                keep_prefix = min(60 if aggressive else 120, max(20, limit // 4))
                new_args[key] = f"{value[:keep_prefix]}{truncation_text} ({len(value)} chars)"
                call_modified = True
            else:
                new_args[key] = value
        if call_modified:
            changed += 1
            new_calls.append({**call, "args": new_args})
        else:
            new_calls.append(call)
    if not changed:
        return message, 0
    return message.model_copy(update={"tool_calls": new_calls}), changed


def prune_historical_context(
    messages: Sequence[AnyMessage],
    *,
    cutoff_index: int,
    max_arg_length: int = 2_000,
    truncation_text: str = "...(argument truncated)",
    aggressive: bool = False,
) -> tuple[list[AnyMessage], PruneStats]:
    """Run deduplication + observation masking + mutation-arg truncation on messages[:cutoff_index].

    Non-mutating: raw checkpoint messages remain untouched for transcript replay and /resume.
    """
    if cutoff_index <= 0 or not messages:
        return list(messages), PruneStats()
    limit = min(cutoff_index, len(messages))
    supersede = build_supersede_index(messages)

    updated = list(messages)
    superseded_reads = 0
    duplicate_execs = 0
    pruned_tools = 0
    truncated_calls = 0
    omitted_media = 0

    for idx in range(limit):
        msg = updated[idx]
        if isinstance(msg, AIMessage):
            new_ai, count = truncate_ai_tool_calls(
                msg,
                max_arg_length=max_arg_length,
                truncation_text=truncation_text,
                aggressive=aggressive,
            )
            if count:
                updated[idx] = new_ai
                truncated_calls += count
        elif isinstance(msg, ToolMessage):
            new_tm, did_prune, was_superseded, was_dup_exec, media_cnt = mask_tool_observation(
                idx,
                msg,
                supersede=supersede,
                aggressive=aggressive,
            )
            if did_prune or media_cnt:
                updated[idx] = new_tm
                if did_prune:
                    pruned_tools += 1
                if was_superseded:
                    superseded_reads += 1
                if was_dup_exec:
                    duplicate_execs += 1
                omitted_media += media_cnt

    modified = bool(pruned_tools or truncated_calls or omitted_media)
    return (
        updated if modified else list(messages),
        PruneStats(
            modified=modified,
            superseded_reads=superseded_reads,
            duplicate_execs=duplicate_execs,
            pruned_tool_results=pruned_tools,
            truncated_tool_calls=truncated_calls,
            omitted_media_blocks=omitted_media,
        ),
    )


__all__ = [
    "determine_keep_cutoff",
    "find_safe_cutoff_point",
    "prune_historical_context",
    "truncate_ai_tool_calls",
]
