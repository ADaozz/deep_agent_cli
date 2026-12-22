"""Model window capability inspection and unified request-level token budgeting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage

from agent.context.contracts import (
    ContextBudget,
    MEDIA_BLOCK_TOKEN_ESTIMATE,
    compute_reserved_output_tokens,
    estimate_text_tokens,
)
from agent.context._upstream import (
    SummarizationEvent,
    apply_event_to_messages,
    resolve_cutoff_index,
)
from agent.core.usage import extract_cached_input_tokens, normalize_usage

_MEDIA_TYPES = frozenset({"image", "image_url", "file", "audio", "video"})


def is_media_block(block: Any) -> bool:
    if not isinstance(block, dict):
        return False
    btype = block.get("type")
    if btype in _MEDIA_TYPES:
        return True
    if btype == "text":
        return False
    if "image_url" in block or "base64" in block:
        return True
    return "data" in block and (btype is None or "mime_type" in block or "media_type" in block)


def extract_message_text(message: AnyMessage) -> str:
    """Flatten text blocks from a message without expanding binary/base64 media payloads."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if isinstance(text := block.get("text"), str):
                    parts.append(text)
                elif isinstance(val := block.get("content"), str):
                    parts.append(val)
        return "\n".join(parts)
    return str(content or "")


def estimate_message_tokens(message: AnyMessage) -> int:
    """Estimate tokens for one message (CJK/code-aware, bounded media tile cost)."""
    tokens = 4
    content = message.content
    if isinstance(content, str):
        tokens += estimate_text_tokens(content)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                tokens += estimate_text_tokens(block)
            elif isinstance(block, dict):
                if is_media_block(block):
                    tokens += MEDIA_BLOCK_TOKEN_ESTIMATE
                elif isinstance(text := block.get("text"), str):
                    tokens += estimate_text_tokens(text)
                else:
                    try:
                        tokens += estimate_text_tokens(json.dumps(block, ensure_ascii=False, default=str))
                    except Exception:  # noqa: BLE001
                        tokens += estimate_text_tokens(str(block))
    if isinstance(message, AIMessage) and message.tool_calls:
        for call in message.tool_calls:
            try:
                serialized = json.dumps(
                    {"name": call.get("name"), "args": call.get("args", {})},
                    ensure_ascii=False,
                    default=str,
                )
            except Exception:  # noqa: BLE001
                serialized = str(call)
            tokens += estimate_text_tokens(serialized) + 6
    if isinstance(message, ToolMessage) and message.name:
        tokens += 4
    additional = getattr(message, "additional_kwargs", None)
    if isinstance(additional, Mapping):
        if isinstance(reasoning := additional.get("reasoning_content"), str) and reasoning:
            tokens += estimate_text_tokens(reasoning)
        if isinstance(attachments := additional.get("image_attachments"), list) and attachments:
            tokens += MEDIA_BLOCK_TOKEN_ESTIMATE * len(attachments)
    return tokens


def estimate_tools_tokens(tools: Sequence[Any] | None) -> int:
    """Fast approximate token cost of bound tool schemas."""
    if not tools:
        return 0
    total = 0
    for tool in tools:
        if isinstance(tool, Mapping):
            try:
                total += estimate_text_tokens(json.dumps(tool, ensure_ascii=False, default=str))
            except Exception:  # noqa: BLE001
                total += estimate_text_tokens(str(tool))
            continue
        name = getattr(tool, "name", "") or ""
        desc = getattr(tool, "description", "") or ""
        schema = getattr(tool, "args_schema", None)
        schema_text = ""
        if schema is not None:
            if isinstance(schema, Mapping):
                schema_text = json.dumps(schema, ensure_ascii=False, default=str)
            elif callable(fn := getattr(schema, "model_json_schema", None)):
                try:
                    schema_text = json.dumps(fn(), ensure_ascii=False, default=str)
                except Exception:  # noqa: BLE001
                    schema_text = ""
        total += estimate_text_tokens(f"{name}\n{desc}\n{schema_text}") + 12
    return total


def estimate_messages_tokens(
    messages: Sequence[AnyMessage],
    *,
    system_message: SystemMessage | str | None = None,
    tools: Sequence[Any] | None = None,
) -> int:
    """Estimate total tokens for messages plus optional system message and tool schemas."""
    total = 0
    if isinstance(system_message, SystemMessage):
        total += estimate_message_tokens(system_message)
    elif isinstance(system_message, str) and system_message:
        total += estimate_text_tokens(system_message) + 4
    for msg in messages:
        total += estimate_message_tokens(msg)
    total += estimate_tools_tokens(tools)
    return total


def model_context_window(model: BaseChatModel | None) -> int:
    """Read advertised `max_input_tokens` from a model's profile, or 0 when unknown."""
    if model is None:
        return 0
    profile = getattr(model, "profile", None)
    if isinstance(profile, Mapping):
        val = profile.get("max_input_tokens")
        if type(val) is int and val > 0:
            return val
    return 0


def configured_max_output_tokens(
    model: BaseChatModel | None,
    model_settings: Mapping[str, Any] | None = None,
) -> int | None:
    best: int | None = None
    for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        val = (model_settings or {}).get(key)
        if val is None and model is not None:
            val = getattr(model, key, None)
        if type(val) is int and val > 0:
            best = val if best is None else max(best, val)
    return best


def _pre_compaction_count(messages: Sequence[AnyMessage], event: SummarizationEvent | None) -> int:
    if event is None:
        return 0
    stored_cutoff = event.get("cutoff_index")
    if not isinstance(stored_cutoff, int):
        return 0
    cutoff_idx = resolve_cutoff_index(messages, event)
    kept_from = event.get("created_at_index")
    if not isinstance(kept_from, int):
        kept_from = cutoff_idx
    else:
        kept_from += cutoff_idx - stored_cutoff
    return max(0, kept_from - cutoff_idx)


def extract_valid_usage_anchor(
    raw_messages: Sequence[AnyMessage],
    *,
    event: SummarizationEvent | None = None,
    effective_messages: Sequence[AnyMessage] | None = None,
    model_id: str | None = None,
) -> tuple[int | None, dict[str, int], int | None]:
    """Find the most recent post-compaction AIMessage carrying valid provider usage.

    Returns ``(effective_index, normalized_usage, cached_input_tokens)``.
    Any AIMessage predating ``event['created_at_index']`` is ignored so stale
    pre-compaction token counts are never mistaken for current context usage.
    """
    effective = (
        list(effective_messages)
        if effective_messages is not None
        else apply_event_to_messages(raw_messages, event)
    )
    if not effective:
        return None, {}, None
    min_valid_idx = 1 + _pre_compaction_count(raw_messages, event) if event is not None else 0

    for idx in range(len(effective) - 1, -1, -1):
        msg = effective[idx]
        if not isinstance(msg, AIMessage):
            continue
        if idx < min_valid_idx:
            return None, {}, None
        if msg.additional_kwargs.get("manual_compact_completed"):
            return None, {}, None
        if model_id is not None and msg.response_metadata.get("deep_agent_model_id") != model_id:
            return None, {}, None
        raw_usage = getattr(msg, "usage_metadata", None)
        usage = normalize_usage(raw_usage)
        cached = extract_cached_input_tokens(raw_usage)
        if model_id is None or "input_tokens" in usage:
            return idx, usage, cached
    return None, {}, None


def estimate_request_budget(
    raw_messages: Sequence[AnyMessage],
    *,
    event: SummarizationEvent | None = None,
    effective_messages: Sequence[AnyMessage] | None = None,
    context_window: int = 0,
    model_id: str | None = None,
    system_message: SystemMessage | str | None = None,
    tools: Sequence[Any] | None = None,
    configured_max_output: int | None = None,
    reclaimed_tokens: int = 0,
) -> ContextBudget:
    """Compute unified request-level ContextBudget for the next outgoing model call."""
    effective = (
        list(effective_messages)
        if effective_messages is not None
        else apply_event_to_messages(raw_messages, event)
    )
    reserved_output = compute_reserved_output_tokens(context_window, configured_max_output=configured_max_output)
    anchor_idx, usage, cached = extract_valid_usage_anchor(
        raw_messages,
        event=event,
        effective_messages=effective,
        model_id=model_id,
    )
    last_input = usage.get("input_tokens")
    last_output = usage.get("output_tokens")
    direct_estimate = (
        estimate_messages_tokens(effective, system_message=system_message, tools=tools)
        if effective
        else 0
    )

    if last_input is not None and anchor_idx is not None:
        anchor_msg = effective[anchor_idx]
        anchor_out_tokens = last_output if last_output is not None else estimate_message_tokens(anchor_msg)
        trailing_tokens = sum(estimate_message_tokens(m) for m in effective[anchor_idx + 1 :])
        pending_delta = anchor_out_tokens + trailing_tokens
        anchored_estimate = max(0, last_input + pending_delta - max(0, reclaimed_tokens))
        # Direct estimate reflects the already-pruned message view, so never let
        # double-subtracted reclaimed_tokens collapse the budget below it.
        estimated_input = max(anchored_estimate, direct_estimate)
        usage_valid = True
    else:
        pending_delta = direct_estimate
        estimated_input = direct_estimate
        usage_valid = False

    available = (
        max(0, max(1, context_window - reserved_output) - estimated_input)
        if context_window > 0
        else None
    )
    return ContextBudget(
        last_input_tokens=last_input,
        estimated_input_tokens=estimated_input,
        cached_input_tokens=cached,
        effective_context_limit=context_window,
        reserved_output_tokens=reserved_output,
        available_input_tokens=available,
        last_output_tokens=last_output,
        pending_delta_tokens=pending_delta,
        usage_valid=usage_valid,
    )


__all__ = [
    "configured_max_output_tokens",
    "estimate_message_tokens",
    "estimate_messages_tokens",
    "estimate_request_budget",
    "estimate_tools_tokens",
    "extract_message_text",
    "extract_valid_usage_anchor",
    "is_media_block",
    "model_context_window",
]
