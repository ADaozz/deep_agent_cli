"""Compactor protocol and shared summary-message assembly helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, add_notification_metadata

from agent.context._upstream import DEEPAGENTS_DEFAULT_SUMMARY_PROMPT, is_summary_message
from agent.context.contracts import StructuredTaskState, render_task_state

SUMMARY_PROMPT_TEMPLATE = DEEPAGENTS_DEFAULT_SUMMARY_PROMPT.replace("`read_file`", "`read`")


@dataclass(frozen=True)
class CompactionDraft:
    """Output produced by a `Compactor` implementation."""

    summary: str
    compactor_name: str
    model_name: str = ""
    fallback_used: bool = False
    summary_input_tokens: int | None = None
    summary_output_tokens: int | None = None


class Compactor(Protocol):
    """Strategy interface for condensing older conversation history."""

    name: str

    def summarize(
        self,
        messages: Sequence[AnyMessage],
        *,
        file_path: str | None,
        instructions: str | None = None,
        has_task_state: bool = False,
    ) -> CompactionDraft: ...

    async def asummarize(
        self,
        messages: Sequence[AnyMessage],
        *,
        file_path: str | None,
        instructions: str | None = None,
        has_task_state: bool = False,
    ) -> CompactionDraft: ...


def build_summary_message(
    summary: str,
    *,
    file_path: str | None,
    task_state: StructuredTaskState | None = None,
) -> HumanMessage:
    """Assemble canonical summary HumanMessage with verbatim <runtime_task_state> before <summary>."""
    rendered_state = render_task_state(task_state) if task_state is not None else ""
    parts: list[str] = ["You are in the middle of a conversation that has been summarized."]
    if file_path is not None:
        parts.append(
            f"The full conversation history has been saved to {file_path} "
            "should you need to refer back to it for details."
        )
    if rendered_state:
        parts.append(rendered_state)
    parts.append(f"A condensed summary follows:\n\n<summary>\n{summary}\n</summary>")
    return add_notification_metadata(HumanMessage(content="\n\n".join(parts)), source="summarization")


def fallback_deterministic_summary(
    messages: Sequence[AnyMessage],
    *,
    file_path: str | None,
    reason: str,
) -> str:
    """Deterministic fallback when the summary LLM itself overflows after bounded shrinks."""
    recent_lines: list[str] = []
    for msg in reversed(messages):
        if isinstance(msg, (HumanMessage, AIMessage)) and not is_summary_message(msg):
            text = " ".join(str(getattr(msg, "content", "") or "").split())
            if text:
                role = "User" if isinstance(msg, HumanMessage) else "Assistant"
                recent_lines.append(f"- {role}: {text[:240]}")
            if len(recent_lines) >= 4:
                break
    recent_lines.reverse()
    archive = f" Full conversation history is archived at {file_path}." if file_path else ""
    body = "\n".join(recent_lines) or "- Earlier turns archived."
    return (
        f"Summary model fallback ({reason}).{archive}\n"
        "Refer to the authoritative <runtime_task_state> block above and recent turn excerpts below:\n"
        f"{body}"
    )


__all__ = [
    "SUMMARY_PROMPT_TEMPLATE",
    "CompactionDraft",
    "Compactor",
    "build_summary_message",
    "fallback_deterministic_summary",
]
