"""Translate checkpoint messages to presentation-neutral transcript values."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agent.models.messages import message_text, reasoning_text, visible_text
from agent.sessions.contracts import TranscriptBlock
from agent.sessions.images import refs_from_message
from agent.subagents.notifications import is_background_launch, parse_notification
from agent.tools.catalog import ROOT_TASK_TOOLS

_CARD_FROM_STATUS = {"running": "running", "completed": "completed", "failed": "error", "cancelled": "cancelled", "unconfirmed": "unconfirmed"}
_TASK_STATUSES = frozenset({"running", "completed", "failed", "cancelled"})


def task_result_text(*, artifact: object = None, content: str = "", status: str = "") -> str:
    if isinstance(artifact, dict) and isinstance(artifact.get("result"), str):
        return artifact["result"]
    if (artifact.get("status") if isinstance(artifact, dict) else None) == "running" or status == "running":
        return ""
    return content


def subagent_card_status(*, is_error: bool = False, status: str | None = None, artifact: object = None) -> str:
    recorded = artifact.get("status") if isinstance(artifact, dict) else None
    if recorded not in _CARD_FROM_STATUS and status in _CARD_FROM_STATUS:
        recorded = status
    return _CARD_FROM_STATUS[recorded] if recorded in _CARD_FROM_STATUS else ("error" if is_error else "unconfirmed")


def classify_tool_result(*, status: str = "", content: str = "", name: str = "", artifact: object = None) -> str:
    status = str(status or "")
    text = content.lower() if isinstance(content, str) else ""
    payload = artifact if isinstance(artifact, dict) else {}
    if name in ROOT_TASK_TOOLS or (payload.get("mode") in {"sync", "background"} and payload.get("status") in _TASK_STATUSES):
        return "failed" if status == "error" else "success"
    termination = payload.get("termination_reason")
    if name == "execute":
        if payload.get("running") is True:
            return "success"
        if termination == "cancelled":
            return "cancelled"
        exit_code = payload.get("exit_code")
        return "failed" if (status == "error" or termination is not None or (isinstance(exit_code, int) and exit_code != 0)) else "success"
    if name == "write_stdin":
        if status == "error" or payload.get("stdin_error"):
            return "cancelled" if termination == "cancelled" else "failed"
        return "success"
    stripped = text.strip().rstrip(".")
    if termination == "cancelled" or (status == "error" and "cancelled by user" in text) or stripped == "cancelled by user":
        return "cancelled"
    return "failed" if (status == "error" or text.lstrip().startswith("error:")) else "success"


def _execution_output(artifact: object) -> str | None:
    return artifact["output"] if isinstance(artifact, dict) and isinstance(artifact.get("output"), str) else None


def _append_bounded_execution_output(existing: str, delta: str, *, max_output_bytes: int | None) -> tuple[str, bool]:
    if not delta:
        return existing, False
    combined = existing + delta
    if max_output_bytes is None or max_output_bytes <= 0:
        return combined, False
    raw = combined.encode("utf-8")
    if len(raw) <= max_output_bytes:
        return combined, False
    tail = raw[-max_output_bytes:]
    head = 0
    while head < len(tail) and (tail[head] & 0xC0) == 0x80:
        head += 1
    return tail[head:].decode("utf-8", errors="replace"), True


def is_execution_terminal(artifact: object, status: str) -> bool:
    return isinstance(artifact, dict) and artifact.get("running") is not True and status in {"completed", "error"}


def _int_field(artifact: object, key: str) -> int | None:
    if isinstance(artifact, dict) and isinstance(val := artifact.get(key), int) and not isinstance(val, bool):
        return val
    return None


def execution_exit_code(artifact: object) -> int | None:
    return _int_field(artifact, "exit_code")


def execution_max_output_bytes(artifact: object) -> int | None:
    return _int_field(artifact, "max_output_bytes")


def project_execution_update(
    *, current_output: str, current_artifact: object, current_status: str, update_artifact: dict[str, Any],
    output_delta: str | None = None, fallback_output: str = "",
    output_mode: Literal["append", "replace", "replace_if_empty", "keep"] = "keep", event_is_error: bool = False,
) -> tuple[str, dict[str, Any], str, bool, int | None] | None:
    incoming_running = update_artifact.get("running") is True
    if incoming_running and is_execution_terminal(current_artifact, current_status):
        return None
    merged = {**(current_artifact if isinstance(current_artifact, dict) else {}), **update_artifact}
    merged.pop("thread_id", None)
    cap, output, clipped = execution_max_output_bytes(merged), current_output, False
    if output_mode == "append" and output_delta:
        output, clipped = _append_bounded_execution_output(current_output, output_delta, max_output_bytes=cap)
    elif output_mode == "replace" or (output_mode == "replace_if_empty" and not current_output):
        if output_delta is not None:
            output, clipped = _append_bounded_execution_output("", output_delta, max_output_bytes=cap)
        elif fallback_output:
            output = fallback_output
    if clipped:
        merged["truncated"] = True
    if incoming_running:
        merged["running"] = True
        return output, merged, "running", False, None
    if "running" in merged or "execution_id" in merged:
        merged["running"] = False
    is_error = classify_tool_result(status="error" if event_is_error else "", name="execute", artifact=merged) != "success"
    return output, merged, ("error" if is_error else "completed"), is_error, execution_exit_code(merged)


def _apply_transcript_execution(block: TranscriptBlock, projected: tuple[str, dict[str, Any], str, bool, int | None] | None) -> None:
    if projected is not None:
        block.content, block.artifact, block.status, block.is_error, block.exit_code = projected


def tool_message_is_error(message: ToolMessage) -> bool:
    return classify_tool_result(
        status=str(getattr(message, "status", "") or ""), content=message_text(message),
        name=str(getattr(message, "name", "") or ""), artifact=getattr(message, "artifact", None),
    ) != "success"


def messages_to_transcript(
    messages: list[BaseMessage], *, turn_timings: dict[str, tuple[float, datetime]] | None = None, include_thinking: bool = True,
) -> list[TranscriptBlock]:
    blocks: list[TranscriptBlock] = []
    tools: dict[str, TranscriptBlock] = {}
    executions: dict[str, TranscriptBlock] = {}
    for message in messages:
        if isinstance(message, HumanMessage):
            if (notice := parse_notification(message)) is not None:
                marker, result = notice
                if (block := tools.get(str(marker.get("tool_call_id") or ""))) is not None and is_background_launch(block.name, block.arguments):
                    block.content = result
                    block.status = subagent_card_status(status=str(marker.get("status") or ""))
                    block.is_error = block.status in {"error", "cancelled"}
                continue
            blocks.append(TranscriptBlock(kind="user", content=message_text(message), attachments=refs_from_message(message)))
        elif isinstance(message, AIMessage):
            thinking, text = (reasoning_text(message) if include_thinking else ""), visible_text(message)
            if thinking or text:
                blocks.append(TranscriptBlock(kind="assistant", content=text, thinking=thinking))
            for call in message.tool_calls or ():
                if (name := str(call.get("name") or "tool")) == "write_stdin":
                    continue
                block = TranscriptBlock(
                    kind="tool", tool_call_id=str(call.get("id") or ""), name=name,
                    arguments=call.get("args") if isinstance(call.get("args"), dict) else {},
                    status="running", message_id=message.id or "",
                )
                blocks.append(block)
                tools[block.tool_call_id] = block
            if (timing := (turn_timings or {}).get(message.id or "")) is not None:
                blocks.append(TranscriptBlock(kind="turn_summary", elapsed_seconds=timing[0], finished_at=timing[1]))
        elif isinstance(message, ToolMessage):
            artifact, msg_name = getattr(message, "artifact", None), getattr(message, "name", None)
            if msg_name == "write_stdin":
                if isinstance(artifact, dict) and artifact.get("execution_id") and not artifact.get("stdin_error") and not tool_message_is_error(message):
                    if (owner := executions.get(str(artifact["execution_id"]))) is not None:
                        _apply_transcript_execution(owner, project_execution_update(
                            current_output=owner.content, current_artifact=owner.artifact, current_status=owner.status,
                            update_artifact=artifact, output_delta=_execution_output(artifact) or "", output_mode="append",
                        ))
                continue
            content, tool_call_id, is_error = message_text(message), str(getattr(message, "tool_call_id", "") or ""), tool_message_is_error(message)
            block = tools.get(tool_call_id)
            is_task = message.name == "start_task" or (block is not None and block.name == "start_task")
            if msg_name == "execute" and isinstance(artifact, dict):
                if block is None:
                    block = TranscriptBlock(kind="tool", tool_call_id=tool_call_id, name="execute", status="running")
                    blocks.append(block)
                    tools[tool_call_id] = block
                raw_out = _execution_output(artifact)
                _apply_transcript_execution(block, project_execution_update(
                    current_output=block.content, current_artifact=block.artifact, current_status=block.status,
                    update_artifact=artifact, output_delta=content if (artifact.get("running") is True and raw_out is None) else raw_out,
                    fallback_output=content, output_mode="replace", event_is_error=is_error,
                ))
                if (exec_id := str(artifact.get("execution_id") or "")):
                    executions[exec_id] = block
                continue
            status = subagent_card_status(is_error=is_error, artifact=artifact) if is_task else ("error" if is_error else "completed")
            is_error = status in {"error", "cancelled"}
            if block is not None and is_background_launch(block.name, block.arguments):
                card = subagent_card_status(is_error=is_error, artifact=artifact)
                if card == "running":
                    block.content, block.artifact, block.status, block.is_error = content, artifact, "running", False
                    continue
                status, is_error = card, card in {"error", "cancelled"}
            if block is not None:
                block.content, block.is_error, block.status, block.exit_code, block.artifact = content, is_error, status, None, artifact
            else:
                block = TranscriptBlock(
                    kind="tool", tool_call_id=tool_call_id, name="start_task" if is_task else str(msg_name or "tool"),
                    content=content, is_error=is_error, status=status, exit_code=None, artifact=artifact,
                )
                blocks.append(block)
                tools[tool_call_id] = block
    return blocks


def settle_restored_tools(blocks: list[TranscriptBlock], *, waiting_ids: set[str] | None = None, waiting_human: bool = False) -> None:
    pending, seen = waiting_ids or set(), set()
    for block in reversed(blocks):
        if block.kind != "tool" or block.status != "running":
            continue
        key = block.tool_call_id
        block.status = "waiting" if (key not in seen and (key in pending or (waiting_human and block.name == "request_human_input"))) else "interrupted"
        seen.add(key)
