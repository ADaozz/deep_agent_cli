"""Compaction strategy interfaces and implementations."""

from agent.context.compactors.base import (
    SUMMARY_PROMPT_TEMPLATE,
    CompactionDraft,
    Compactor,
    build_summary_message,
    fallback_deterministic_summary,
)
from agent.context.compactors.provider_native import ProviderNativeCompactor
from agent.context.compactors.summary import LLMSummaryCompactor

__all__ = [
    "CompactionDraft",
    "Compactor",
    "LLMSummaryCompactor",
    "ProviderNativeCompactor",
    "SUMMARY_PROMPT_TEMPLATE",
    "build_summary_message",
    "fallback_deterministic_summary",
]
