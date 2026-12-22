"""Observation masking for bulky historical tool results and inline media budgets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any

from langchain_core.messages import AnyMessage, ToolMessage

from agent.context.budget import extract_message_text, is_media_block
from agent.context.policies.deduplicate import HistorySupersedeIndex, norm_command, norm_path
from agent.execution.types import SKILLS_ROOT
from agent.mcp.contracts import is_external_mcp_tool
from agent.tools.catalog import EXECUTE_TOOL, ROOT_TASK_TOOLS, WEB_TOOLS, WRITE_STDIN_TOOL

DEFAULT_TOOL_MEDIA_BUDGET = 2 * 1024 * 1024
_MEDIA_OMITTED_TEXT = "[工具媒体输出已省略以适配请求上限，原始会话记录仍保存在当前会话中。]"
_MIN_HEAD_CHARS = 120


def _media_block_size(block: Any) -> int:
    if not isinstance(block, dict):
        return 0
    try:
        return len(json.dumps(block, ensure_ascii=False, default=str))
    except Exception:  # noqa: BLE001
        return len(str(block))


def tool_media_size(message: ToolMessage) -> int:
    if not isinstance(message.content, list):
        return 0
    return sum(_media_block_size(b) for b in message.content if is_media_block(b))


def strip_media_blocks(message: ToolMessage) -> tuple[ToolMessage, int]:
    if not isinstance(message.content, list):
        return message, 0
    new_blocks: list[Any] = []
    omitted = 0
    for block in message.content:
        if is_media_block(block):
            omitted += 1
            new_blocks.append({"type": "text", "text": _MEDIA_OMITTED_TEXT})
        else:
            new_blocks.append(block)
    if not omitted:
        return message, 0
    return message.model_copy(update={"content": new_blocks}), omitted


def limit_tool_media(
    messages: Sequence[AnyMessage],
    *,
    budget: int = DEFAULT_TOOL_MEDIA_BUDGET,
) -> list[AnyMessage]:
    """Keep newest tool-result media blocks within the byte budget without mutating originals."""
    result = list(messages)
    used = 0
    changed = False
    for idx in range(len(result) - 1, -1, -1):
        msg = result[idx]
        if not isinstance(msg, ToolMessage):
            continue
        size = tool_media_size(msg)
        if size <= 0:
            continue
        if used + size <= budget:
            used += size
            continue
        stripped, omitted = strip_media_blocks(msg)
        if omitted:
            result[idx] = stripped
            changed = True
    return result if changed else list(messages)


def head_tail_excerpt(text: str, *, head_chars: int, tail_chars: int, marker: str) -> str:
    if len(text) <= head_chars + tail_chars + len(marker) + 16:
        return text
    head = text[:head_chars].rstrip()
    tail = text[-tail_chars:].lstrip() if tail_chars > 0 else ""
    if tail:
        return f"{head}\n\n{marker}\n\n{tail}"
    return f"{head}\n\n{marker}"


def _is_skill_path(path: str) -> bool:
    root = SKILLS_ROOT.rstrip("/")
    return path == root or path.startswith(root + "/")


def _read_range_label(args: Mapping[str, Any]) -> str:
    offset = args.get("offset")
    limit = args.get("limit")
    if isinstance(offset, int) and isinstance(limit, int):
        return f" (lines {offset + 1}-{offset + limit})"
    if isinstance(offset, int):
        return f" (offset={offset})"
    if isinstance(limit, int):
        return f" (limit={limit})"
    return ""


def mask_tool_observation(
    index: int,
    message: ToolMessage,
    *,
    supersede: HistorySupersedeIndex,
    aggressive: bool = False,
) -> tuple[ToolMessage, bool, bool, bool, int]:
    """Deterministically mask a historical ToolMessage outside the keep window.

    Returns ``(updated_msg, pruned, was_superseded_read, was_dup_exec, omitted_media)``.
    """
    omitted_media = 0
    current = message
    if isinstance(current.content, list) and tool_media_size(current) > 0:
        current, omitted_media = strip_media_blocks(current)

    tool_name, args = supersede.call_for(current)
    text = extract_message_text(current)
    orig_len = len(text)
    artifact = current.artifact if isinstance(current.artifact, Mapping) else {}

    # Active background execution handles stay visible; only condense massive output bodies.
    if artifact.get("running") is True:
        cap = 600 if aggressive else 1_600
        if orig_len <= cap:
            return current, omitted_media > 0, False, False, omitted_media
        exec_id = str(artifact.get("execution_id") or "")
        marker = f"[... active process output condensed ({orig_len} chars, execution_id={exec_id}) ...]"
        pruned_text = head_tail_excerpt(text, head_chars=200, tail_chars=300, marker=marker)
        return current.model_copy(update={"content": pruned_text}), True, False, False, omitted_media

    # 1. File reads: skill docs, superseded reads, or stale bulky reads.
    if tool_name in {"read", "read_file"}:
        raw_path = args.get("file_path")
        npath = norm_path(raw_path)
        display_path = str(raw_path) if isinstance(raw_path, str) and raw_path else (npath or "<file>")
        range_label = _read_range_label(args)
        if npath and _is_skill_path(npath) and orig_len > (200 if aggressive else 500):
            stub = (
                f"[Previously read skill document '{display_path}' ({orig_len} chars) omitted "
                f"from older context; call read('{display_path}') if needed again.]"
            )
            return current.model_copy(update={"content": stub}), True, False, False, omitted_media
        if supersede.is_read_superseded_by_mutation(index, npath) and orig_len > 200:
            stub = (
                f"[Superseded read of '{display_path}'{range_label} ({orig_len} chars): "
                "file was subsequently modified in this session. Call read again if you need the current contents.]"
            )
            return current.model_copy(update={"content": stub}), True, True, False, omitted_media
        raw_offset = args.get("offset")
        raw_limit = args.get("limit")
        offset = raw_offset if type(raw_offset) is int else None
        limit = raw_limit if type(raw_limit) is int else None
        if supersede.is_read_superseded_by_reread(index, npath, offset=offset, limit=limit) and orig_len > 200:
            stub = (
                f"[Superseded read of '{display_path}'{range_label} ({orig_len} chars): "
                "file was re-read later in this session.]"
            )
            return current.model_copy(update={"content": stub}), True, True, False, omitted_media
        threshold = 500 if aggressive else 1_500
        if orig_len > threshold:
            head = 260 if aggressive else 500
            omitted = max(0, orig_len - head)
            pruned_text = (
                f"{text[:head].rstrip()}\n\n"
                f"[... omitted {omitted} chars from older read of '{display_path}'{range_label}; "
                f"call read(file_path='{display_path}', offset=..., limit=...) to re-inspect.]"
            )
            return current.model_copy(update={"content": pruned_text}), True, False, False, omitted_media
        return current, omitted_media > 0, False, False, omitted_media

    # 2. Shell command execution & write_stdin logs.
    if tool_name in {EXECUTE_TOOL, WRITE_STDIN_TOOL}:
        cmd_norm = norm_command(args.get("command"))
        cmd_preview = (cmd_norm[:100] + "…") if cmd_norm and len(cmd_norm) > 100 else (cmd_norm or tool_name)
        exit_code = artifact.get("exit_code")
        ec_label = f"exit={exit_code}" if isinstance(exit_code, int) else (current.status or "done")
        if supersede.is_duplicate_older_exec(index, cmd_norm) and orig_len > 500:
            marker = f"[... earlier run of `{cmd_preview}` ({ec_label}, {orig_len} chars) condensed; newer run exists below ...]"
            pruned_text = head_tail_excerpt(text, head_chars=180, tail_chars=280, marker=marker)
            return current.model_copy(update={"content": pruned_text}), True, False, True, omitted_media
        threshold = 600 if aggressive else 1_400
        if orig_len > threshold:
            head = 200 if aggressive else 420
            tail = 320 if aggressive else 780
            omitted = max(0, orig_len - head - tail)
            marker = f"[... omitted {omitted} middle chars of `{cmd_preview}` output ({ec_label}) ...]"
            pruned_text = head_tail_excerpt(text, head_chars=head, tail_chars=tail, marker=marker)
            return current.model_copy(update={"content": pruned_text}), True, False, False, omitted_media
        return current, omitted_media > 0, False, False, omitted_media

    # 3. Web fetch / search & external MCP tools.
    if tool_name in WEB_TOOLS or is_external_mcp_tool(tool_name):
        threshold = 500 if aggressive else 1_400
        if orig_len > threshold:
            target = str(args.get("url") or args.get("query") or "")
            label = f"{tool_name}({target[:80]})" if target else tool_name
            head = 220 if aggressive else 440
            tail = 180 if aggressive else 340
            omitted = max(0, orig_len - head - tail)
            marker = f"[... omitted {omitted} chars from older {label} result ({orig_len} chars total) ...]"
            pruned_text = head_tail_excerpt(text, head_chars=head, tail_chars=tail, marker=marker)
            return current.model_copy(update={"content": pruned_text}), True, False, False, omitted_media
        return current, omitted_media > 0, False, False, omitted_media

    # 4. Subagent task outputs.
    if tool_name in ROOT_TASK_TOOLS:
        threshold = 600 if aggressive else 1_600
        if orig_len > threshold:
            run_id = str(artifact.get("run_id") or args.get("run_id") or "")
            status = str(artifact.get("status") or current.status or "done")
            head = 240 if aggressive else 500
            tail = 240 if aggressive else 600
            omitted = max(0, orig_len - head - tail)
            ref = f" run_id={run_id}" if run_id else ""
            marker = f"[... omitted {omitted} chars from older subagent output ({status}{ref}); use read_task if needed ...]"
            pruned_text = head_tail_excerpt(text, head_chars=head, tail_chars=tail, marker=marker)
            return current.model_copy(update={"content": pruned_text}), True, False, False, omitted_media
        return current, omitted_media > 0, False, False, omitted_media

    # 5. Any other bulky historical tool result.
    threshold = 600 if aggressive else 2_000
    if orig_len > threshold:
        head = 240 if aggressive else 500
        tail = 200 if aggressive else 400
        omitted = max(0, orig_len - head - tail)
        marker = f"[... omitted {omitted} chars from older {tool_name or 'tool'} result ({orig_len} chars total) ...]"
        pruned_text = head_tail_excerpt(text, head_chars=head, tail_chars=tail, marker=marker)
        return current.model_copy(update={"content": pruned_text}), True, False, False, omitted_media

    return current, omitted_media > 0, False, False, omitted_media


def shrink_all_tool_messages(
    messages: Sequence[AnyMessage],
    *,
    max_chars: int = 4_096,
) -> tuple[list[AnyMessage], bool]:
    """Emergency shrink across ALL ToolMessages (strip media + clip long text) without mutating originals."""
    updated = list(messages)
    changed = False
    for idx, msg in enumerate(updated):
        if not isinstance(msg, ToolMessage):
            continue
        cur, omitted = strip_media_blocks(msg)
        if omitted:
            changed = True
        if isinstance(cur.content, str) and len(cur.content) > max_chars:
            head = max(_MIN_HEAD_CHARS, max_chars // 2)
            tail = max(_MIN_HEAD_CHARS, max_chars // 3)
            marker = f"[... 工具输出过长已截断（原长 {len(cur.content)} 字符），原始会话记录仍保存在当前会话中 ...]"
            cur = cur.model_copy(update={"content": head_tail_excerpt(cur.content, head_chars=head, tail_chars=tail, marker=marker)})
            changed = True
        elif isinstance(cur.content, list):
            new_blocks = []
            block_changed = False
            for block in cur.content:
                if isinstance(block, dict) and isinstance(text := block.get("text"), str) and len(text) > max_chars:
                    head = max(_MIN_HEAD_CHARS, max_chars // 2)
                    tail = max(_MIN_HEAD_CHARS, max_chars // 3)
                    marker = f"[... 工具输出过长已截断（原长 {len(text)} 字符），原始会话记录仍保存在当前会话中 ...]"
                    new_blocks.append({**block, "text": head_tail_excerpt(text, head_chars=head, tail_chars=tail, marker=marker)})
                    block_changed = True
                else:
                    new_blocks.append(block)
            if block_changed:
                cur = cur.model_copy(update={"content": new_blocks})
                changed = True
        updated[idx] = cur
    return (updated if changed else list(messages)), changed


__all__ = [
    "DEFAULT_TOOL_MEDIA_BUDGET",
    "head_tail_excerpt",
    "limit_tool_media",
    "mask_tool_observation",
    "shrink_all_tool_messages",
    "strip_media_blocks",
    "tool_media_size",
]
