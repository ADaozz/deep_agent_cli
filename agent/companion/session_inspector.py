"""Merge current-session run events, Timeline metadata and checkpoint evidence."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from itertools import chain
import json
from math import isfinite
import re
import sqlite3
from typing import Any, Mapping

from agent.companion.config import PRIVATE_KEY_MARKER, redact_diagnostic_text
from agent.companion.timeline import category
from agent.sessions.transcript import classify_tool_result

RESPONSE_LIMIT = 6000
OUTPUT_EXCERPT = 1400
EXCERPT_SCAN = 16384
CALL_CACHE_LIMIT = 128
_TERMINAL = {"success", "failed", "cancelled"}
_ERROR_LINE = re.compile(
    r"(?im)^.*(?:traceback|assertionerror|permission denied|no module named|command not found|"
    r"(?:^|\s)(?:error|fatal|failed):|(?:^|\s)FAILED |^E\s+assert|exit code: [1-9]).*$"
)


def diagnostic_error(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}, "truncated": False}


def _clean_excerpt(text: str, secrets) -> str:
    return "".join(c for c in redact_diagnostic_text(text, secrets) if c.isprintable() or c in "\n\t")


def _excerpt(text: str, secrets, limit: int) -> tuple[str, bool]:
    if len(text) > EXCERPT_SCAN:
        head = text[:EXCERPT_SCAN].rpartition("\n")[0]
        if "-----BEGIN" in head:
            head = head.split("-----BEGIN", 1)[0]
        head, clipped = head or "[超长内容已省略]", True
    else:
        head, clipped = text, False
    safe = _clean_excerpt(head, secrets)
    return (safe[: limit - 1].rstrip() + "…", True) if (len(safe) > limit or clipped) else (safe, False)


def _arguments(value, secrets):
    budget, truncated, redacted = 1750, False, False

    def _visit(item, depth=0, field_name=""):
        nonlocal budget, truncated, redacted
        if budget <= 0 or depth > 3:
            truncated = True
            return "…"
        budget -= 12
        if isinstance(item, Mapping):
            result = {}
            keys = chain(("command",), (k for k in item if k != "command")) if depth == 0 and "command" in item else item
            for idx, key in enumerate(keys):
                if idx >= 12 or budget <= 0:
                    truncated = True
                    break
                ks = str(key)
                name, clipped = _excerpt(ks, secrets, 64)
                truncated |= clipped
                budget -= len(name)
                result[name] = _visit(item[key], depth + 1, ks)
            return result
        if isinstance(item, (list, tuple)):
            out = []
            for idx, child in enumerate(item):
                if idx >= 8 or budget <= 0:
                    truncated = True
                    break
                out.append(_visit(child, depth + 1))
            return out
        if item is None or isinstance(item, bool) or (isinstance(item, int) and item.bit_length() < 64) or (isinstance(item, float) and isfinite(item)):
            return item
        field_limit = 1200 if depth == 1 and field_name == "command" else 400
        text, clipped = _excerpt(item if isinstance(item, str) else "[未展示]", secrets, max(1, min(budget, field_limit)))
        budget -= len(text)
        truncated |= clipped
        redacted |= not clipped and text != item
        return text

    return _visit(value or {}), truncated, redacted


def result_status(status, *, name, content, artifact, is_error=False):
    if status == "cancelled" or artifact.get("cancelled") or artifact.get("status") == "cancelled" or artifact.get("termination_reason") == "cancelled":
        return "cancelled"
    if is_error or status in {"error", "failed", "completed", "success"}:
        return classify_tool_result(status="error" if is_error or status in {"error", "failed"} else status, name=name, content=content, artifact=artifact)
    return status if status in {"running", "waiting"} else "unknown"


@dataclass(frozen=True)
class CallDetails:
    arguments: dict = field(default_factory=dict)
    output_excerpt: str = ""
    arguments_truncated: bool = False
    output_truncated: bool = False
    arguments_redacted: bool = False

    @property
    def truncated(self) -> bool:
        return self.arguments_truncated or self.output_truncated

    def matches_arguments(self, other: CallDetails) -> bool:
        return bool(self.arguments) and not (self.arguments_truncated or other.arguments_truncated or self.arguments_redacted or other.arguments_redacted) and self.arguments == other.arguments


def call_arguments(arguments, secrets) -> CallDetails:
    data, truncated, redacted = _arguments(arguments, secrets)
    return CallDetails(arguments=data, arguments_truncated=truncated, arguments_redacted=redacted)


def _failure_excerpt(content: str, secrets) -> tuple[str, bool]:
    if len(content) > EXCERPT_SCAN * 2:
        if PRIVATE_KEY_MARKER in content:
            return "[含私钥的超长输出已省略]", True
        head, tail = content[:EXCERPT_SCAN].rpartition("\n")[0], content[-EXCERPT_SCAN:].partition("\n")[2]
        content, sampled = "\n…\n".join(p for p in (head, tail) if p), True
    else:
        sampled = False
    safe = _clean_excerpt(content, secrets)
    if len(safe) <= OUTPUT_EXCERPT:
        return (safe or "[超长行已省略]"), sampled
    prefix, tail_start = 220, len(safe) - (OUTPUT_EXCERPT - 220 - 6)
    marker = None
    for m in _ERROR_LINE.finditer(safe, prefix, tail_start):
        marker = m
    parts = [safe[:prefix].rstrip()]
    if marker:
        start = max(prefix, marker.start() - 80)
        parts.append(safe[start : start + 400].strip())
        tail_start += 400
    parts.append(safe[tail_start:].lstrip())
    return "\n…\n".join(parts), True


def call_result(details: CallDetails, content: str, artifact: Mapping[str, Any], secrets, *, status: str = "success") -> CallDetails:
    excerpt, truncated = _failure_excerpt(content, secrets) if status in {"failed", "cancelled"} and content else _excerpt(content, secrets, OUTPUT_EXCERPT)
    return replace(details, output_excerpt=excerpt, output_truncated=truncated or bool(artifact.get("truncated")))


@dataclass(frozen=True)
class ToolCallView:
    tool_call_id: str
    name: str
    status: str
    source: str
    run_id: str = ""
    turn_id: str = ""
    message_id: str = ""
    agent_id: str = "main"
    started_at: float | None = None
    finished_at: float | None = None
    duration_ms: int | None = None
    exit_code: int | None = None
    error_category: str = ""
    details: CallDetails = field(default_factory=CallDetails)
    retry_of: str | None = None
    resumed_from_checkpoint: bool = False

    def row(self) -> dict[str, Any]:
        return dict(
            tool_call_id=self.tool_call_id, run_id=self.run_id or None, turn_id=self.turn_id or None,
            name=self.name, agent_id=self.agent_id, status=self.status, outcome=self.status,
            started_at=self.started_at, finished_at=self.finished_at, exit_code=self.exit_code,
            error_category=self.error_category, duration_ms=self.duration_ms, source=self.source,
        )

    def detail(self) -> dict[str, Any]:
        return {
            **self.row(), "tool": self.name, "arguments": self.details.arguments,
            "arguments_truncated": self.details.arguments_truncated,
            "result": dict(exit_code=self.exit_code, status=self.status, error_category=self.error_category,
                           output_excerpt=self.details.output_excerpt, truncated=self.details.output_truncated),
            "truncated": self.details.truncated,
        }


_OBS_FIELDS = ("run_id", "turn_id", "message_id", "agent_id", "started_at", "finished_at", "duration_ms", "exit_code", "error_category", "retry_of", "resumed_from_checkpoint")


def _observation(obs, status: str, source: str, details: CallDetails) -> ToolCallView:
    row = obs if isinstance(obs, Mapping) else vars(obs)
    return ToolCallView(row["tool_call_id"], row.get("tool_name") or "tool", status, source, **{k: row[k] for k in _OBS_FIELDS if k in row}, details=details)


def _redact_cached(value: Any, secrets) -> Any:
    if not secrets:
        return value
    if isinstance(value, str):
        return redact_diagnostic_text(value, secrets)
    if isinstance(value, Mapping):
        return {(_redact_cached(k, secrets) if isinstance(k, str) else k): _redact_cached(v, secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_cached(v, secrets) for v in value]
    if isinstance(value, tuple):
        return tuple(_redact_cached(v, secrets) for v in value)
    return value


def _redact_details(details: CallDetails, secrets) -> CallDetails:
    if not secrets:
        return details
    args = _redact_cached(details.arguments, secrets)
    excerpt = redact_diagnostic_text(details.output_excerpt, secrets) if details.output_excerpt else ""
    redacted = details.arguments_redacted or args != details.arguments
    if args == details.arguments and excerpt == details.output_excerpt and redacted == details.arguments_redacted:
        return details
    return replace(details, arguments=args, output_excerpt=excerpt, arguments_redacted=redacted)


def observation_views(timeline, live_calls=None, cache=None, *, secrets=()) -> dict[tuple[str, str], ToolCallView]:
    views: dict[tuple[str, str], ToolCallView] = {}

    def _add(obs, source: str, status: str | None = None) -> None:
        row = obs if isinstance(obs, Mapping) else vars(obs)
        if not row.get("tool_call_id"):
            return
        session = getattr(timeline, "session", None)
        if session is not None and row.get("session_id", session) != session:
            return
        key = row.get("run_id", ""), row["tool_call_id"]
        details = (cache or {}).get(key)
        if details is not None and secrets:
            details = _redact_details(details, secrets)
        views[key] = _observation(obs, status or row.get("outcome") or "unknown", "live" if details is not None else source, details or CallDetails())

    if timeline is not None:
        for obs in getattr(timeline, "diagnostic_calls", getattr(timeline, "recent_tool_calls", ())):
            _add(obs, "timeline")
        for obs in timeline.failures:
            _add(obs, "timeline")
        for obs in getattr(timeline, "interrupted", {}).values():
            _add(obs, "timeline", "unknown")
        for obs in timeline.active.values():
            _add(obs, "live", "waiting" if obs.outcome == "waiting" else "running")
    for obs in (live_calls or {}).values():
        _add(obs, "live", obs.outcome if obs.finished_at is not None or obs.outcome == "waiting" else "running")

    origins: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for key, row in sorted(views.items(), key=lambda i: i[1].started_at or 0):
        if row.agent_id != "main" or not row.message_id:
            continue
        prior = origins[(row.message_id, row.tool_call_id)]
        if not row.resumed_from_checkpoint or len(prior) != 1:
            prior.append(key)
            continue
        first_key = prior[0]
        first = views[first_key]
        if first.status in _TERMINAL and row.status not in _TERMINAL:
            views.pop(key)
            continue
        views[first_key] = replace(
            row, run_id=first.run_id, turn_id=first.turn_id, started_at=first.started_at,
            details=replace(row.details, arguments=row.details.arguments or first.details.arguments,
                            arguments_truncated=row.details.arguments_truncated or first.details.arguments_truncated),
        )
        views.pop(key)
    return views


def _checkpoint(block, secrets, include_details: bool) -> ToolCallView:
    artifact = block.artifact if isinstance(block.artifact, dict) else {}
    name = block.name or "tool"
    status = result_status(block.status, name=name, content=block.content, artifact=artifact, is_error=block.is_error)
    details = CallDetails()
    if include_details:
        details = call_arguments(block.arguments, secrets)
        if status in _TERMINAL:
            details = call_result(details, block.content, artifact, secrets, status=status)
    return ToolCallView(
        block.tool_call_id, name, status, "checkpoint", message_id=block.message_id,
        exit_code=block.exit_code, error_category=category(block.content, block.exit_code) if status == "failed" else "", details=details,
    )


def merge_calls(blocks, observations, secrets, *, detail_id=None) -> list[ToolCallView]:
    remaining = dict(observations)
    checkpoints = [b for b in blocks if b.kind == "tool" and b.tool_call_id]
    counts = Counter(b.tool_call_id for b in checkpoints)
    by_id, by_msg = defaultdict(list), defaultdict(list)
    for key, row in observations.items():
        if row.agent_id == "main":
            by_id[row.tool_call_id].append(key)
            if row.message_id:
                by_msg[row.tool_call_id, row.message_id].append(key)
    calls: list[ToolCallView] = []
    for block in checkpoints:
        cp = _checkpoint(block, secrets, block.tool_call_id == detail_id)
        matches = by_msg[block.tool_call_id, block.message_id]
        if not matches and counts[block.tool_call_id] == 1:
            cand = by_id[block.tool_call_id]
            if len(cand) == 1 and (not block.message_id or not observations[cand[0]].message_id):
                matches = cand
        event = remaining.pop(matches[0], None) if len(matches) == 1 else None
        if event is None:
            calls.append(cp)
            continue
        status, source = event.status, event.source
        if (status == "unknown" and cp.status != "unknown") or (cp.status in _TERMINAL and (source != "live" or status not in _TERMINAL)):
            status, source = cp.status, "checkpoint"
        conflict = event.status in _TERMINAL and cp.status in _TERMINAL and event.status != cp.status
        pref = event if conflict and source == "live" else cp
        output = pref.details.output_excerpt if conflict else (pref.details.output_excerpt or event.details.output_excerpt)
        err = pref.error_category
        if not conflict and event.error_category and err in {"", "exit_code", "tool_error"}:
            err = event.error_category
        code = pref.exit_code if (conflict or pref.exit_code is not None) else event.exit_code
        details = CallDetails(
            arguments=cp.details.arguments or event.details.arguments, output_excerpt=output,
            arguments_truncated=cp.details.arguments_truncated or event.details.arguments_truncated,
            output_truncated=cp.details.output_truncated or event.details.output_truncated,
        )
        calls.append(replace(event, status=status, source=source, details=details, exit_code=code, error_category=err if status == "failed" else ""))
    calls.extend(remaining.values())
    return sorted(calls, key=lambda r: r.started_at if r.started_at is not None else float("-inf"))


def inspect_session_payload(
    blocks, timeline=None, live_calls=None, *, observations=None, secrets=(),
    view="recent_tools", tool_call_id=None, run_id=None, limit=10, status=None, order="asc",
):
    limit = max(1, min(int(limit or 10), 20))
    if view == "recent_messages":
        messages = []
        for b in blocks:
            if b.kind in {"user", "assistant"} and b.content.strip():
                content, trunc = _excerpt(b.content, secrets, 400)
                messages.append(dict(role=b.kind, content=content, truncated=trunc))
            elif b.kind == "tool":
                messages.append(dict(role="tool", tool_call_id=b.tool_call_id, name=b.name, status=b.status or "unknown"))
        return {"view": view, "messages": messages[-limit:], "truncated": len(messages) > limit}
    if view not in {"recent_tools", "tool_detail"}:
        return diagnostic_error("invalid_view", "Unknown inspection view.")
    obs = observation_views(timeline, live_calls) if observations is None else observations
    calls = merge_calls(blocks, obs, secrets, detail_id=tool_call_id if view == "tool_detail" else None)
    if view == "recent_tools":
        matched = [r for r in calls if status is None or r.status == status]
        rows = matched[-limit:]
        if order == "desc":
            rows.reverse()
        return {"view": view, "order": order, "tools": [r.row() for r in rows], "truncated": len(matched) > limit}
    if not tool_call_id:
        return diagnostic_error("missing_tool_call_id", "tool_detail requires tool_call_id.")
    matches = [r for r in calls if r.tool_call_id == tool_call_id and (run_id is None or r.run_id == run_id)]
    if not matches:
        return diagnostic_error("tool_call_not_found", "Tool call was not found in the current session.")
    if len(matches) > 1:
        return {**diagnostic_error("ambiguous_tool_call_id", "Use the run_id from recent_tools."), "run_ids": [r.run_id or None for r in matches[-20:]], "truncated": len(matches) > 20}
    return {"view": view, **matches[0].detail()}


def format_inspect_response(payload: Mapping[str, Any]) -> str:
    def _enc(d):
        return json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    if len((res := _enc(payload)).encode()) <= RESPONSE_LIMIT:
        return res
    data = {**payload, "truncated": True}
    for key in ("tools", "messages", "records"):
        if key not in data:
            continue
        rows = list(data[key])
        data[key] = rows
        while rows:
            rows.pop(0 if key == "messages" or data.get("order") == "asc" else -1)
            if len((res := _enc(data)).encode()) <= RESPONSE_LIMIT:
                return res
    if "result" in data and "arguments" in data:
        details = dict(data["result"])
        data["result"] = details
        excerpt = details["output_excerpt"]
        for length in (700, 350):
            if len(excerpt) > length:
                details["output_excerpt"] = (excerpt[:100] + "\n…\n" + excerpt[-(length - 103) :]) if details["status"] in {"failed", "cancelled"} else (excerpt[: length - 1] + "…")
                details["truncated"] = True
                if len((res := _enc(data)).encode()) <= RESPONSE_LIMIT:
                    return res
        cmd = data["arguments"].get("command")
        data["arguments"] = {"command": cmd if len(cmd) <= 800 else cmd[:799] + "…"} if isinstance(cmd, str) else {}
        data["arguments_truncated"] = True
        if len((res := _enc(data)).encode()) <= RESPONSE_LIMIT:
            return res
    return _enc({**diagnostic_error("response_budget", "Response exceeded the diagnostic budget."), "truncated": True})


def build_session_inspector(*, load_blocks, companion_provider, secrets=()):
    def _prepare(**args):
        companion = companion_provider()
        thread, generation = companion.thread, companion.session_generation
        secret_vals = tuple(secrets() if callable(secrets) else secrets) + companion.secrets
        observations = observation_views(companion.timeline, cache=companion.call_cache, secrets=secret_vals)

        def _inspect(budget=None):
            def _current() -> bool:
                return companion.session() == thread and companion.session_generation == generation

            if not _current():
                return diagnostic_error("request_expired", "The active session changed.")
            try:
                loaded = load_blocks(thread, budget)
            except TimeoutError:
                raise
            except (OSError, ValueError, RuntimeError, sqlite3.Error):
                if budget:
                    budget.check()
                loaded = None
            blocks, truncated = loaded if isinstance(loaded, tuple) else (loaded, False)
            if budget:
                budget.check()
            if not _current():
                return diagnostic_error("request_expired", "The active session changed.")
            payload = inspect_session_payload(blocks or (), observations=observations, secrets=secret_vals, **args)
            if budget:
                budget.check()
            if not _current():
                return diagnostic_error("request_expired", "The active session changed.")
            if blocks is None:
                payload.update(checkpoint_unavailable=True, truncated=True)
            if truncated:
                payload.update(checkpoint_truncated=True, truncated=True)
            return payload

        return _inspect

    return _prepare
