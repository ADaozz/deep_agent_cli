"""Shared tool/command failure classification taxonomy (stdlib-only)."""

from __future__ import annotations

import re

_ASSERT_RE = re.compile(r"^e\s+assert\b", re.M)
_CATEGORY_TERMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "dependency",
        (
            "modulenotfounderror",
            "no module named",
            "command not found",
            "cannot find module",
        ),
    ),
    ("permission", ("permission denied", "operation not permitted")),
    ("assertion", ("assertionerror", "assertion failed", "assertion failure")),
    ("timeout", ("timeout", "timed out")),
    ("not_found", ("no such file", "not found")),
    ("network", ("connection refused", "connection reset")),
)


def classify_error_category(text: str, exit_code: int | None) -> str:
    """Classify a tool or command error into a coarse diagnostic category."""
    sample = (text[:4096] + ("\n" + text[-2048:] if len(text) > 4096 else "")).lower()
    for label, terms in _CATEGORY_TERMS:
        if any(term in sample for term in terms):
            return label
    if _ASSERT_RE.search(sample):
        return "assertion"
    return "exit_code" if exit_code is not None else "tool_error"
