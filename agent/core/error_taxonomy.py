"""Shared tool/command failure and provider context-overflow taxonomy (stdlib-only)."""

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

_OVERFLOW_MARKERS: tuple[str, ...] = (
    "context_length_exceeded",
    "context_window_exceeded",
    "contextwindowexceedederror",
    "maximum context length",
    "max_context_length",
    "exceeds the context window",
    "exceeds the available context size",
    "exceeds the maximum number of tokens",
    "exceeds maximum input",
    "context window exceeded",
    "context limit exceeded",
    "input tokens exceed",
    "prompt is too long",
    "input is too long",
    "too many tokens",
    "token limit exceeded",
    "reduce the length of the messages",
    "request entity too large",
    "payload too large",
    "request too large",
)

_OVERFLOW_ERROR_CLASSES = frozenset({"ContextOverflowError"})
_OVERFLOW_TEXT_STATUS_CODES = frozenset({400, 413, 422, 500})


def classify_error_category(text: str, exit_code: int | None) -> str:
    """Classify a tool or command error into a coarse diagnostic category."""
    sample = (text[:4096] + ("\n" + text[-2048:] if len(text) > 4096 else "")).lower()
    for label, terms in _CATEGORY_TERMS:
        if any(term in sample for term in terms):
            return label
    if _ASSERT_RE.search(sample):
        return "assertion"
    return "exit_code" if exit_code is not None else "tool_error"


def is_context_overflow_message(text: str) -> bool:
    """True when an error message clearly identifies a context-window or payload-size limit."""
    if not text:
        return False
    lowered = text[:8192].lower()
    return any(marker in lowered for marker in _OVERFLOW_MARKERS)


def _exception_status_code(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if type(status) is int:
        return status
    response = getattr(exc, "response", None)
    if response is not None:
        resp_status = getattr(response, "status_code", None)
        if type(resp_status) is int:
            return resp_status
    return None


def _exception_error_code(exc: BaseException) -> str:
    parts: list[str] = []
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code:
        parts.append(code)
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            for key in ("code", "type", "message"):
                val = err.get(key)
                if isinstance(val, str) and val:
                    parts.append(val)
        elif isinstance(err, str) and err:
            parts.append(err)
        for key in ("code", "message", "detail"):
            val = body.get(key)
            if isinstance(val, str) and val:
                parts.append(val)
    return " ".join(parts)


def is_context_overflow_error(exc: BaseException) -> bool:
    """Recognize HTTP 413, HTTP 400/422 context-length errors, and ContextOverflowError.

    Unrelated client errors (e.g. HTTP 400 invalid JSON or schema errors) return False
    so they are never misclassified as recoverable context overflows.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        for cls in type(cur).__mro__:
            if cls.__name__ in _OVERFLOW_ERROR_CLASSES:
                return True
        status = _exception_status_code(cur)
        if status == 413:
            return True
        if status in _OVERFLOW_TEXT_STATUS_CODES or status is None:
            detail = f"{cur} {_exception_error_code(cur)}"
            if is_context_overflow_message(detail):
                return True
        next_exc = cur.__cause__ if cur.__cause__ is not None else cur.__context__
        cur = next_exc if isinstance(next_exc, BaseException) else None
    return False
