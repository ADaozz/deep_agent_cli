"""Pure stdlib token usage normalization helpers (Layer 0 kernel)."""

from __future__ import annotations

from typing import Any

_USAGE_KEYS = ("input_tokens", "output_tokens", "total_tokens")


def _non_negative_int(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def extract_cached_input_tokens(usage: object) -> int | None:
    """Extract provider cache-hit input tokens from LangChain or raw OpenAI usage dicts."""
    if not isinstance(usage, dict):
        return None
    if (direct := _non_negative_int(usage.get("cached_input_tokens"))) is not None:
        return direct
    details = usage.get("input_token_details")
    if isinstance(details, dict):
        for key in ("cache_read", "cached_tokens", "cached"):
            if (val := _non_negative_int(details.get(key))) is not None:
                return val
    prompt_details = usage.get("prompt_tokens_details")
    if isinstance(prompt_details, dict):
        if (val := _non_negative_int(prompt_details.get("cached_tokens"))) is not None:
            return val
    return None


def normalize_usage(usage: object) -> dict[str, int]:
    """Keep only non-negative integer token counts from a usage dict."""
    if not isinstance(usage, dict):
        return {}
    return {
        key: value
        for key in _USAGE_KEYS
        if type(value := usage.get(key)) is int and value >= 0
    }


__all__ = [
    "extract_cached_input_tokens",
    "normalize_usage",
]
