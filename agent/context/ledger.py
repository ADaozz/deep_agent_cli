"""Deterministic Coding-Agent task-state and file-state ledger.

Projects authoritative state from raw checkpoint messages plus live Runtime
sources (executions, subagents, approval journal, interrupts, git workspace).
Strictly read-only: never mutates or bypasses live Runtime security gates.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from agent.context.budget import extract_message_text
from agent.context.contracts import StructuredTaskState, _escape_runtime_tags
from agent.context.policies.deduplicate import norm_path
from agent.context.projection import is_summary_message
from agent.core.error_taxonomy import classify_error_category
from agent.core.repo_search import parse_git_status
from agent.sessions.transcript import classify_tool_result
from agent.subagents.notifications import NOTIFICATION_KEY
from agent.tools.catalog import EXECUTE_TOOL, FILE_MUTATION_TOOLS

_GIT_TIMEOUT_SECONDS = 1.5
_CONSTRAINT_PATTERNS = re.compile(
    r"(不要|禁止|不得|必须|切勿|只能|改为|改成|不要改|别改|不能|务必|注意|"
    r"\bmust\b|\bnever\b|\bdo not\b|\bdon't\b|\bonly\b|\bforbidden\b|\binstead\b|\bkeep\b|\bavoid\b)",
    re.IGNORECASE,
)
_TEST_CMD_RE = re.compile(
    r"(^|[\s;&|])(pytest|python\s+-m\s+pytest|python\s+-m\s+unittest|uv\s+run\s+pytest|"
    r"npm\s+test|pnpm\s+test|yarn\s+test|vitest|jest|cargo\s+test|go\s+test|make\s+test|tox|mvn\s+test|gradle\s+test)\b",
    re.IGNORECASE,
)


def _is_user_turn(msg: AnyMessage) -> bool:
    if not isinstance(msg, HumanMessage):
        return False
    if is_summary_message(msg):
        return False
    kwargs = getattr(msg, "additional_kwargs", None) or {}
    return NOTIFICATION_KEY not in kwargs


def _extract_user_intent_and_constraints(messages: Sequence[AnyMessage]) -> tuple[str, tuple[str, ...]]:
    user_turns = [
        extract_message_text(m).strip()
        for m in messages
        if _is_user_turn(m)
    ]
    user_turns = [t for t in user_turns if t]
    if not user_turns:
        return "", ()

    original = user_turns[0]
    constraints: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        clean = " ".join(item.split())
        if not clean or clean in seen:
            return
        seen.add(clean)
        constraints.append(clean[:220])

    # Extract explicit constraint/prohibition sentences from the initial request.
    for line in original.splitlines():
        stripped = line.strip(" -*\t")
        if stripped and _CONSTRAINT_PATTERNS.search(stripped) and stripped != original.strip():
            _add(stripped)

    # Capture follow-up user turns (corrections, clarifications, new constraints).
    for follow_up in user_turns[1:]:
        matched_lines = [
            ln.strip(" -*\t")
            for ln in follow_up.splitlines()
            if ln.strip() and _CONSTRAINT_PATTERNS.search(ln)
        ]
        if matched_lines:
            for ln in matched_lines[:3]:
                _add(ln)
        else:
            _add(follow_up)

    return original[:400], tuple(constraints[-8:])


def _probe_git_workspace(workspace: Path | None) -> tuple[str, str, tuple[str, ...]]:
    if workspace is None or not workspace.is_dir():
        return "", "", ()
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "LC_ALL": "C"}
    try:
        status_proc = subprocess.run(
            ["git", "status", "--porcelain", "--branch"],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
        if status_proc.returncode != 0:
            return "", "", ()
        summary = parse_git_status(status_proc.stdout)
        branch = summary.branch or ""
        dirty_lines = [
            line.strip()
            for line in status_proc.stdout.splitlines()
            if line and not line.startswith("##")
        ][:16]
        head_proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
        base_commit = head_proc.stdout.strip() if head_proc.returncode == 0 else ""
        return branch, base_commit, tuple(dirty_lines)
    except (OSError, subprocess.SubprocessError):
        return "", "", ()


def _concise_tail_line(text: str, *, max_len: int = 140) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    last = lines[-1]
    return last if len(last) <= max_len else f"{last[: max_len - 1]}…"


def _extract_tool_ledgers(
    messages: Sequence[AnyMessage],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Derive file ops, executed tests, and categorized failures deterministically from checkpoint history."""
    calls: dict[str, tuple[str, Mapping[str, Any]]] = {}
    created: list[str] = []
    modified: list[str] = []
    deleted: list[str] = []
    read_files: list[str] = []
    tests: list[str] = []
    failures: list[str] = []

    def _add_unique(bucket: list[str], item: str) -> None:
        if item in bucket:
            bucket.remove(item)
        bucket.append(item)

    def _remove(bucket: list[str], item: str) -> None:
        if item in bucket:
            bucket.remove(item)

    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                cid = str(call.get("id") or "")
                if cid:
                    args = call.get("args") if isinstance(call.get("args"), Mapping) else {}
                    calls[cid] = (str(call.get("name") or ""), args)
            continue

        if not isinstance(msg, ToolMessage):
            continue
        cid = str(msg.tool_call_id or "")
        tool_name, args = calls.get(cid, (str(msg.name or ""), {}))
        if not tool_name and msg.name:
            tool_name = str(msg.name)
        text = extract_message_text(msg)
        artifact = msg.artifact if isinstance(msg.artifact, Mapping) else {}
        outcome = classify_tool_result(
            status=str(getattr(msg, "status", "") or ""),
            content=text,
            name=tool_name,
            artifact=artifact,
        )

        # File operations ledger (only on successful tool calls).
        if outcome == "success":
            raw_path = args.get("file_path")
            path = norm_path(raw_path)
            if path is not None:
                if tool_name in {"read", "read_file"}:
                    if path not in deleted:
                        _add_unique(read_files, path)
                elif tool_name == "write":
                    op = artifact.get("operation")
                    _remove(deleted, path)
                    if op == "create" and path not in modified:
                        _add_unique(created, path)
                    elif path not in created:
                        _add_unique(modified, path)
                elif tool_name == "edit":
                    _remove(deleted, path)
                    if path not in created:
                        _add_unique(modified, path)
                elif tool_name == "delete":
                    _remove(created, path)
                    _remove(modified, path)
                    _remove(read_files, path)
                    _add_unique(deleted, path)

        # Executed test commands ledger.
        if tool_name == EXECUTE_TOOL:
            cmd = " ".join(str(args.get("command") or "").split())
            if cmd and _TEST_CMD_RE.search(cmd):
                ec = artifact.get("exit_code")
                running = artifact.get("running") is True
                if running:
                    status_lbl = "running"
                elif outcome == "success":
                    status_lbl = f"PASS (exit={ec if isinstance(ec, int) else 0})"
                else:
                    status_lbl = f"FAIL (exit={ec if isinstance(ec, int) else '?'})"
                tail = _concise_tail_line(text, max_len=100)
                cmd_short = cmd if len(cmd) <= 80 else f"{cmd[:79]}…"
                entry = f"`{cmd_short}` -> {status_lbl}" + (f" | {tail}" if tail else "")
                tests.append(entry)

        # Failed attempts ledger (categorized via Layer 0 error_taxonomy).
        if outcome == "failed":
            ec = artifact.get("exit_code") if isinstance(artifact.get("exit_code"), int) else None
            category = classify_error_category(text, ec)
            target = str(args.get("file_path") or args.get("command") or args.get("url") or "")
            target_short = (" ".join(target.split()))[:60]
            tail = _concise_tail_line(text, max_len=110)
            label = f"{tool_name}({target_short})" if target_short else (tool_name or "tool")
            entry = f"{label} [{category}]: {tail or 'failed'}"
            if entry not in failures:
                failures.append(entry)

    return (
        tuple(created[-16:]),
        tuple(modified[-20:]),
        tuple(deleted[-12:]),
        tuple(read_files[-20:]),
        tuple(tests[-10:]),
        tuple(failures[-10:]),
    )


def _format_running_executions(active: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    items: list[str] = []
    for info in active:
        eid = str(info.get("execution_id") or "")
        if not eid:
            continue
        cmd = " ".join(str(info.get("command") or "").split())
        cmd_short = cmd if len(cmd) <= 80 else f"{cmd[:79]}…"
        mode = str(info.get("stdin_mode") or info.get("mode") or "")
        parts = [f"execution_id={eid}"]
        if mode:
            parts.append(f"mode={mode}")
        if cmd_short:
            parts.append(f"cmd=`{cmd_short}`")
        items.append(" ".join(parts))
    return tuple(items[:10])


def _format_subagent_tasks(tasks: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    items: list[str] = []
    for task in tasks:
        rid = str(task.get("run_id") or "")
        if not rid:
            continue
        status = str(task.get("status") or "unknown")
        mode = str(task.get("mode") or "")
        desc = " ".join(str(task.get("description") or "").split())
        desc_short = desc if len(desc) <= 72 else f"{desc[:71]}…"
        prefix = f"run_id={rid} [{status}" + (f"/{mode}]" if mode else "]")
        items.append(f"{prefix} {desc_short}".strip())
    return tuple(items[-10:])


def collect_task_state(
    raw_messages: Sequence[AnyMessage],
    *,
    workspace: Path | None = None,
    probe_git: bool = True,
    active_executions: Sequence[Mapping[str, Any]] = (),
    subagent_tasks: Sequence[Mapping[str, Any]] = (),
    approvals_summary: str = "",
    pending_interaction: str = "",
    runtime_modes: str = "",
) -> StructuredTaskState:
    """Project an immutable, Runtime-authoritative `StructuredTaskState` snapshot."""
    original_request, constraints = _extract_user_intent_and_constraints(raw_messages)
    git_branch, git_head, git_dirty = _probe_git_workspace(workspace) if probe_git else ("", "", ())
    created, modified, deleted, read_files, tests, failures = _extract_tool_ledgers(raw_messages)
    return StructuredTaskState(
        original_request=original_request,
        constraints_and_corrections=constraints,
        git_branch=git_branch,
        git_base_commit=git_head,
        git_dirty_files=git_dirty,
        files_created=created,
        files_modified=modified,
        files_deleted=deleted,
        files_read=read_files,
        failed_attempts=failures,
        executed_tests=tests,
        subagent_tasks=_format_subagent_tasks(subagent_tasks),
        running_executions=_format_running_executions(active_executions),
        approvals_summary=approvals_summary,
        pending_interaction=pending_interaction,
        runtime_modes=runtime_modes,
    )


_TERMINAL_SUBAGENT_STATUSES = frozenset({"completed", "failed", "cancelled"})


def render_live_overlay(
    *,
    active_executions: Sequence[Mapping[str, Any]] = (),
    subagent_tasks: Sequence[Mapping[str, Any]] = (),
    pending_interaction: str = "",
) -> str:
    """Compact live runtime-state refresh injected after compaction only when volatile items exist."""
    execs = _format_running_executions(active_executions)
    # Only include active (non-terminal) subagents so completed tasks never mutate
    # the system prompt on every post-compaction turn and churn prompt caches.
    live_tasks = [
        task for task in subagent_tasks
        if str(task.get("status") or "").strip().lower() not in _TERMINAL_SUBAGENT_STATUSES
    ]
    tasks = _format_subagent_tasks(live_tasks)
    if not execs and not tasks and not pending_interaction:
        return ""
    lines = [
        '<runtime_live_state authority="runtime_readonly">',
        "Live Runtime status (supersedes any older statuses in summary text; read-only):",
    ]
    if execs:
        lines.append("Running processes:")
        lines.extend(f"- {_escape_runtime_tags(item)}" for item in execs)
    if tasks:
        lines.append("Running subagent tasks:")
        lines.extend(f"- {_escape_runtime_tags(item)}" for item in tasks)
    if pending_interaction:
        lines.append(f"Pending interaction: {_escape_runtime_tags(pending_interaction)}")
    lines.append("</runtime_live_state>")
    return "\n".join(lines)


__all__ = [
    "collect_task_state",
    "render_live_overlay",
]
