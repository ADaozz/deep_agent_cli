"""Tool preview IR: tool display semantics live here, rendering stays generic.

ToolBlock → tool-specific Preview Builder → ToolPreview → Generic Renderer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from difflib import unified_diff
from pathlib import PurePosixPath
import re
import shlex
from typing import Any, Literal

from agent.cli.display import DEFAULT_UI_DISPLAY_LIMITS, UiDisplayLimits
from agent.cli.highlighting import code_renderer, iter_diff_lines
from agent.cli.state import ToolBlock
from agent.cli.theme import ActionCategory
from agent.execution.mutations import FileMutationOperation
from agent.subagents.notifications import is_background_launch, is_task_tool
from agent.tools.catalog import is_mutation_tool as catalog_is_mutation_tool
from agent.tools.catalog import tool_preview_group

PreviewStyle = Literal["plain", "dim", "add", "delete", "error", "url"]
PreviewGroup = Literal["explore", "mutation", "command", "web", "other"]
PreviewAction = Literal["none", "expand"]
CommandExecutionStatus = Literal[
    "running", "succeeded", "failed", "timeout", "cancelled", "spawn_error", "interrupted", "waiting",
]

EXPAND_HINT = "Ctrl+O to expand"
REVIEW_HINT = "Ctrl+R to review"
TASK_EXPAND_HINT = "Ctrl+A to expand"
NUMBER_GUTTER = 4
_HUNK_HEADER = re.compile(r"^@@ -(\d+)(,\d+)? \+(\d+)(,\d+)? @@(.*)$")
_MCP_SUMMARY_LIMIT = 120
_MCP_SUMMARY_ARGS = 4


def hidden_output_notice(hidden: int, *, hint: str = EXPAND_HINT, earlier: bool = False) -> str:
    return f"… {hidden} {'earlier ' if earlier else ''}output lines hidden · {hint}"


@dataclass(frozen=True)
class PreviewLine:
    text: str
    style: PreviewStyle = "plain"


@dataclass(frozen=True)
class ToolPreview:
    kind: str
    verb: str
    target: str = ""
    title: str = ""
    omit_status_suffix: bool = False
    detail: str = ""
    summary: str = ""
    lines: tuple[PreviewLine, ...] = ()
    group: PreviewGroup = "other"
    action: PreviewAction = "none"
    syntax: str | None = None
    file_mutation: FileMutationPreview | None = None
    command_execution: CommandExecutionPreview | None = None
    collapsed_lines: tuple[PreviewLine, ...] = ()
    expanded_lines: tuple[PreviewLine, ...] = ()
    display_output: str | None = None
    action_label: str = ""
    action_category: ActionCategory = "agent"


def split_action_heading(heading: str, action_label: str = "") -> tuple[str, str]:
    if not heading:
        return "", ""
    if action_label and heading.startswith(action_label):
        rest = heading[len(action_label):]
        if not rest or rest.startswith((" ", "·")):
            return action_label, rest
    head, sep, tail = heading.partition(" ")
    return head, f"{sep}{tail}" if sep else ""


@dataclass(frozen=True)
class CommandExecutionPreview:
    command: str
    status: CommandExecutionStatus
    exit_code: int | None = None
    termination_reason: str | None = None
    truncated: bool = False
    log_path: str | None = None
    log_error: str | None = None
    execution_id: str | None = None
    interactive: bool = False


@dataclass(frozen=True)
class _ChangedLine:
    text: str
    kind: Literal["add", "delete"]
    number: int


@dataclass(frozen=True)
class DiffPreview:
    path: str
    added: int | None = None
    deleted: int | None = None
    full_diff: str = ""
    changed: tuple[_ChangedLine, ...] = ()


@dataclass(frozen=True)
class FileSection:
    path: str
    added: int = 0
    deleted: int = 0
    lines: tuple[PreviewLine, ...] = ()
    hidden: int = 0
    has_diff: bool = False


@dataclass(frozen=True)
class FileMutationPreview:
    path: str
    operation: FileMutationOperation
    diff: DiffPreview | None = None
    footer: tuple[PreviewLine, ...] = ()
    sections: tuple[FileSection, ...] = ()

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(s.path for s in self.sections) if self.sections else (self.path,)

    @property
    def compact_lines(self) -> tuple[PreviewLine, ...]:
        body = self.sections[0].lines if len(self.sections) == 1 else ()
        return (*body, *self.footer)


PreviewBuilder = Callable[[ToolBlock], ToolPreview]


def _changed_line_sort_key(line: _ChangedLine) -> tuple[int, int]:
    return (line.number, 0 if line.kind == "add" else 1)


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _operand(args: dict[str, Any]) -> str:
    if not isinstance(args, dict):
        return ""
    if path := (args.get("file_path") or args.get("path")):
        label = str(PurePosixPath(str(path)))
        offset, limit = _safe_int(args.get("offset")), _safe_int(args.get("limit"))
        if offset is not None or limit is not None:
            start = offset if offset is not None else 1
            label += f":{start}-{start + limit - 1}" if limit else f":{start}"
        return label
    values: list[str] = []
    for key in ("query", "pattern", "to", "subject"):
        value = args.get(key)
        if isinstance(value, (str, int, float, bool)) and str(value):
            values.append(shlex.quote(str(value))[:80])
            if len(values) == 2:
                break
    return " ".join(values)


def _mutation_path(name: str, args: dict[str, Any]) -> str:
    if not (path := args.get("file_path")):
        return "file"
    label = str(PurePosixPath(str(path)))
    return label.lstrip("/") if name == "write" and label.startswith("/") else label


def _diff_name(side: str, path: str) -> str:
    return f"{side}{path}" if path.startswith("/") else f"{side}/{path}"


def _changed_lines(raw: str) -> list[_ChangedLine]:
    out: list[_ChangedLine] = []
    for kind, old_num, new_num, body in iter_diff_lines(raw):
        if kind == "add":
            out.append(_ChangedLine("+" + body, "add", new_num))
        elif kind == "delete":
            out.append(_ChangedLine("-" + body, "delete", old_num))
    return out


def _shift_hunk_numbers(raw: str, *, old_offset: int, new_offset: int) -> str:
    if not old_offset and not new_offset:
        return raw

    def _sub(m: re.Match[str]) -> str:
        old, new = int(m.group(1)), int(m.group(3))
        old = old + old_offset if old > 0 else old
        new = new + new_offset if new > 0 else new
        return f"@@ -{old}{m.group(2) or ''} +{new}{m.group(4) or ''} @@{m.group(5)}"

    return "\n".join(_HUNK_HEADER.sub(_sub, line) if line.startswith("@@") else line for line in raw.splitlines())


def _select_changed_lines(
    changed: list[_ChangedLine], *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS, full: bool = False,
) -> list[_ChangedLine]:
    ordered = sorted(changed, key=_changed_line_sort_key)
    if full or len(ordered) <= limits.head_lines:
        return ordered
    selected = list(ordered[:limits.head_lines])
    if limits.head_lines >= 2 and len({line.kind for line in ordered}) >= 2:
        kinds = {line.kind for line in selected}
        for missing, other in (("add", "delete"), ("delete", "add")):
            if missing not in kinds:
                replacement = next(line for line in ordered if line.kind == missing)
                for idx in range(len(selected) - 1, -1, -1):
                    if selected[idx].kind == other:
                        selected[idx] = replacement
                        break
                break
    selected.sort(key=_changed_line_sort_key)
    return selected


def _number_gutter(changed: Sequence[_ChangedLine]) -> int:
    return max(NUMBER_GUTTER, max((len(str(line.number)) for line in changed), default=0) + 1)


def format_numbered_change(number: int, unified_line: str, *, gutter: int = NUMBER_GUTTER) -> str:
    label, prefix, content = str(number), unified_line[:1], unified_line[1:]
    if prefix not in "+-":
        return f"{label:>{gutter}} {unified_line}"
    return f"{label:>{gutter}}{prefix} {content}" if content else f"{label:>{gutter}}{prefix}"


def _edit_diff(path: str, old: str, new: str, start_lines: tuple[int, ...]) -> str:
    snippet = "\n".join(unified_diff(
        old.splitlines(), new.splitlines(),
        fromfile=_diff_name("a", path), tofile=_diff_name("b", path), lineterm="",
    ))
    if not snippet or not start_lines:
        return snippet
    blocks: list[str] = []
    shift = 0
    delta = len(new.splitlines()) - len(old.splitlines())
    for start in start_lines:
        blocks.append(_shift_hunk_numbers(snippet, old_offset=start - 1, new_offset=start - 1 + shift))
        shift += delta
    merged = blocks[0]
    for block in blocks[1:]:
        lines = block.splitlines()
        first_hunk = next((i for i, line in enumerate(lines) if line.startswith("@@")), len(lines))
        merged = f"{merged}\n" + "\n".join(lines[first_hunk:])
    return merged


def build_diff_preview(
    name: str, args: dict[str, Any], *, start_lines: tuple[int, ...] = (),
) -> DiffPreview | None:
    if name == "write":
        content = args.get("content")
        if not isinstance(content, str):
            return None
        raw = "\n".join(unified_diff(
            [], content.splitlines(), fromfile="/dev/null",
            tofile=_diff_name("b", str(args.get("file_path") or "file")), lineterm="",
        ))
        if not raw:
            return None
        changed = _changed_lines(raw)
        return DiffPreview(
            path=_mutation_path(name, args), added=sum(1 for l in changed if l.kind == "add"),
            deleted=0, full_diff=raw, changed=tuple(changed),
        )
    if name == "edit":
        old, new = args.get("old_string"), args.get("new_string")
        if not start_lines or not isinstance(old, str) or not isinstance(new, str):
            return None
        raw = _edit_diff(str(args.get("file_path") or "file"), old, new, start_lines)
        if not raw:
            return None
        changed = _changed_lines(raw)
        return DiffPreview(
            path=_mutation_path(name, args),
            added=sum(1 for l in changed if l.kind == "add"),
            deleted=sum(1 for l in changed if l.kind == "delete"),
            full_diff=raw, changed=tuple(changed),
        )
    if name == "delete":
        p = _mutation_path(name, args)
        return DiffPreview(path=p, full_diff=f"delete {p}")
    return None


def _edit_start_lines(artifact: Any) -> tuple[int, ...]:
    if not isinstance(artifact, Mapping):
        return ()
    values = artifact.get("edit_start_lines")
    if not isinstance(values, (list, tuple)) or not values:
        return ()
    starts = tuple(v for v in values if not isinstance(v, bool) and isinstance(v, int) and v >= 1)
    occ = artifact.get("edit_occurrences")
    occ = occ if isinstance(occ, int) and not isinstance(occ, bool) else None
    return () if len(starts) != len(values) or (occ is not None and occ != len(starts)) else starts


def _hidden_footer(sections: Sequence[FileSection], *, expanded: bool) -> tuple[PreviewLine, ...]:
    hidden = sum(s.hidden for s in sections)
    return () if expanded or not hidden else (PreviewLine(f"… {hidden} changed lines hidden · {REVIEW_HINT}", "dim"),)


def _section(
    path: str, diffs: list[DiffPreview], *, limits: UiDisplayLimits, expanded: bool, gutter: int,
) -> FileSection:
    changed = [line for diff in diffs for line in diff.changed]
    selected = _select_changed_lines(changed, limits=limits, full=expanded)
    rows = [PreviewLine(format_numbered_change(l.number, l.text, gutter=gutter), l.kind) for l in selected]
    hidden = len(changed) - len(selected)
    if hidden and not expanded:
        rows.append(PreviewLine(f"{'⋮':>{gutter}}", "dim"))
    return FileSection(
        path=path, added=sum(d.added or 0 for d in diffs), deleted=sum(d.deleted or 0 for d in diffs),
        lines=tuple(rows), hidden=hidden, has_diff=bool(diffs),
    )


def _file_preview(
    path: str, operation: FileMutationOperation, diff: DiffPreview | None, *, limits: UiDisplayLimits, expanded: bool,
) -> FileMutationPreview:
    diffs = [diff] if diff is not None else []
    section = _section(path, diffs, limits=limits, expanded=expanded, gutter=_number_gutter(diff.changed if diff else ()))
    return FileMutationPreview(
        path=path, operation=operation, diff=diff,
        footer=_hidden_footer((section,), expanded=expanded), sections=(section,),
    )


def normalize_file_mutation(
    block: ToolBlock, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS, full: bool = False,
) -> FileMutationPreview | None:
    if block.status != "completed" or block.is_error:
        return None
    if block.name == "edit":
        diff = build_diff_preview("edit", block.arguments, start_lines=_edit_start_lines(block.artifact))
        return _file_preview(diff.path if diff else _operand(block.arguments), "modify", diff, limits=limits, expanded=full)
    if block.name == "write":
        op = block.artifact.get("operation") if isinstance(block.artifact, dict) else None
        if op not in {"create", "overwrite"}:
            return None
        return _file_preview(_operand(block.arguments), op, build_diff_preview("write", block.arguments), limits=limits, expanded=full)
    if block.name == "delete":
        return FileMutationPreview(path=_operand(block.arguments), operation="delete")
    return None


def _mutation_count_detail(diff: DiffPreview | None, operation: FileMutationOperation) -> str:
    if diff is None or operation not in {"create", "modify", "overwrite"}:
        return ""
    added, deleted = diff.added or 0, diff.deleted or 0
    return "" if operation == "create" and added == 0 and deleted == 0 else f"(+{added} -{deleted})"


def file_tool_preview(mutation: FileMutationPreview) -> ToolPreview:
    verb = {"create": "Created", "modify": "Edited", "overwrite": "Wrote", "delete": "Deleted"}[mutation.operation]
    multi = len(mutation.paths) > 1
    target = f"{len(mutation.paths)} files" if multi else mutation.path
    return ToolPreview(
        kind="file_mutation", verb=verb, target=target, title=f"{verb} {target}".strip(),
        detail=_mutation_count_detail(mutation.diff, mutation.operation), lines=mutation.compact_lines,
        group="mutation", action="expand", file_mutation=mutation,
        syntax=None if multi else code_renderer.syntax_for_path(mutation.path),
        action_label=verb, action_category="delete" if mutation.operation == "delete" else "mutation",
    )


def aggregate_file_mutations(
    mutations: list[FileMutationPreview], *, expanded: bool = False, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS,
) -> FileMutationPreview:
    first = mutations[0]
    if first.operation not in {"create", "modify", "overwrite"}:
        raise ValueError("Only create, modify, and overwrite mutations can be grouped")
    by_path: dict[str, list[FileMutationPreview]] = {}
    for m in mutations:
        by_path.setdefault(m.path, []).append(m)
    path_diffs = {
        p: ([m.diff for m in ms if m.diff is not None] if first.operation == "modify" else ([ms[-1].diff] if ms[-1].diff is not None else []))
        for p, ms in by_path.items()
    }
    gutter = _number_gutter([line for diffs in path_diffs.values() for d in diffs for line in d.changed])
    sections = tuple(_section(p, path_diffs[p], limits=limits, expanded=expanded, gutter=gutter) for p in by_path)
    total_diff = (
        DiffPreview(path=first.path, added=sum(s.added for s in sections), deleted=sum(s.deleted for s in sections))
        if any(s.has_diff for s in sections) else None
    )
    return FileMutationPreview(
        path=first.path, operation=first.operation, diff=total_diff,
        footer=_hidden_footer(sections, expanded=expanded), sections=sections,
    )


def build_read_preview(block: ToolBlock) -> ToolPreview:
    target = _operand(block.arguments)
    path = block.arguments.get("file_path") or block.arguments.get("path")
    return ToolPreview(
        kind="read", verb="read", target=target, summary=f"Read {target}",
        group="explore", action="expand", syntax=code_renderer.syntax_for_path(str(path) if path else target),
    )


def build_ls_preview(block: ToolBlock) -> ToolPreview:
    path = block.arguments.get("path")
    return ToolPreview(
        kind="ls", verb="ls", target=_operand(block.arguments),
        summary=f"List {PurePosixPath(str(path))}" if path else "List", group="explore", action="expand",
    )


def build_write_preview(
    block: ToolBlock, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS, full: bool = False,
) -> ToolPreview:
    if (mutation := normalize_file_mutation(block, limits=limits, full=full)) is not None:
        return file_tool_preview(mutation)
    if (diff := build_diff_preview("write", block.arguments)) is None:
        return ToolPreview(kind="write", verb="write", target=_operand(block.arguments), group="mutation")
    return ToolPreview(
        kind="write", verb="write", target=diff.path, detail=_mutation_count_detail(diff, "overwrite"),
        lines=_file_preview(diff.path, "overwrite", diff, limits=limits, expanded=full).compact_lines,
        group="mutation", action="expand", syntax=code_renderer.syntax_for_path(diff.path),
    )


def build_edit_preview(
    block: ToolBlock, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS, full: bool = False,
) -> ToolPreview:
    if (mutation := normalize_file_mutation(block, limits=limits, full=full)) is not None:
        return file_tool_preview(mutation)
    return ToolPreview(kind="edit", verb="edit", target=_operand(block.arguments), group="mutation")


def build_delete_preview(block: ToolBlock) -> ToolPreview:
    if (mutation := normalize_file_mutation(block)) is not None:
        return file_tool_preview(mutation)
    return ToolPreview(kind="delete", verb="delete", target=_operand(block.arguments), group="mutation", action="expand")


def normalize_command_execution(block: ToolBlock) -> CommandExecutionPreview:
    artifact = block.artifact if isinstance(block.artifact, dict) else {}
    raw_code = artifact.get("exit_code")
    exit_code = block.exit_code
    if exit_code is None and isinstance(raw_code, int) and not isinstance(raw_code, bool):
        exit_code = raw_code
    reason = artifact.get("termination_reason") if isinstance(artifact.get("termination_reason"), str) else None
    if block.status in {"waiting", "interrupted"}:
        status: CommandExecutionStatus = block.status  # type: ignore[assignment]
    elif block.status == "running" or artifact.get("running") is True:
        status = "running"
    elif reason in {"cancelled", "timeout", "spawn_error"}:
        status = reason  # type: ignore[assignment]
    elif exit_code not in (None, 0) or block.is_error or block.status == "error":
        status = "failed"
    else:
        status = "succeeded"
    args = block.arguments if isinstance(block.arguments, dict) else {}
    log_path = artifact.get("agent_log_path") or artifact.get("host_log_path")
    return CommandExecutionPreview(
        command=str(args.get("command") or args.get("execution_id") or "…"),
        status=status, exit_code=exit_code, termination_reason=reason,
        truncated=artifact.get("truncated") is True,
        log_path=str(log_path) if log_path else None,
        log_error=str(artifact["log_error"]) if artifact.get("log_error") else None,
        execution_id=str(artifact["execution_id"]) if artifact.get("execution_id") else None,
        interactive=bool(args.get("interactive") or args.get("tty")) or block.name == "write_stdin",
    )


_SIMPLE_PHRASES: dict[str, tuple[str, str, ActionCategory]] = {
    "ls": ("Listed", "Listing", "explore"),
    "read": ("Read", "Reading", "explore"),
    "write": ("write", "Writing", "mutation"),
    "edit": ("Edited", "Editing", "mutation"),
    "delete": ("Deleted", "Deleting", "delete"),
}


def _phrase_parts(
    block: ToolBlock, *, success: bool, target: str | None = None,
) -> tuple[str, str, ActionCategory]:
    name, args = block.name, block.arguments
    operand = target if target else _operand(args)

    def _labeled(verb: str, cat: ActionCategory, value: str = operand) -> tuple[str, str, ActionCategory]:
        return f"{verb} {value}".strip(), verb, cat

    if spec := _SIMPLE_PHRASES.get(name):
        return _labeled(spec[0] if success else spec[1], spec[2])
    if name == "web_search":
        q = operand or f'"{str(args.get("query") or "…").replace(chr(10), " ")[:80]}"'
        return _labeled("Searched Web" if success else "Searching Web", "web_mcp", q)
    if name == "web_fetch":
        return _labeled("Fetched" if success else "Fetching", "web_mcp", operand or str(args.get("url") or "…").replace("\n", " ")[:100])
    if name == "request_human_input":
        return _labeled("Asked" if success else "Asking", "agent", operand or str(args.get("question") or "input required").replace("\n", " ")[:100])
    if name == "mcp_list":
        label = "Listed MCP Servers" if success else "Listing MCP Servers"
        return label, label, "explore"
    if name == "mcp_add":
        return _labeled("Added MCP Server" if success else "Adding MCP Server", "web_mcp", str(args.get("name") or "").strip())
    if name == "mcp_remove":
        return _labeled("Removed MCP Server" if success else "Removing MCP Server", "delete", str(args.get("name") or "").strip())
    if name == "compact_conversation":
        verb = "Compacted" if success else "Compacting"
        return f"{verb} conversation", verb, "agent"
    if name == "read_task":
        return _labeled("Read Task" if success else "Reading Task", "explore", str(args.get("run_id") or "").strip())
    if name == "cancel_task":
        return _labeled("Requested Task Cancellation" if success else "Cancelling Task", "agent", str(args.get("run_id") or "").strip())
    from agent.mcp.contracts import is_external_mcp_tool

    if is_external_mcp_tool(name):
        mcp_title = mcp_preview_title(name, block.artifact)
        return mcp_title, ("MCP" if mcp_title.startswith("MCP · ") else mcp_title), "web_mcp"
    title, verb, category = _labeled(name, "agent")
    return title or name, verb, category


def _failure_heading(phrase: str, *, exit_code: object = None) -> str:
    code = exit_code if type(exit_code) is int else None
    head = f"Failed (exit {code})" if code is not None else "Failed"
    text = str(phrase or "").strip()
    return f"{head} {text}".strip() if text else head


_CMD_PREFIXES: dict[CommandExecutionStatus, tuple[str, ActionCategory]] = {
    "running": ("Running", "command"), "waiting": ("Running", "command"), "interrupted": ("Running", "command"),
    "succeeded": ("Ran", "command"), "timeout": ("Timed out", "error"),
    "cancelled": ("Cancelled", "error"), "spawn_error": ("Failed to start", "error"),
}


def build_execute_preview(block: ToolBlock) -> ToolPreview:
    ex = normalize_command_execution(block)
    if ex.status == "failed":
        code = ex.exit_code if type(ex.exit_code) is int else None
        action_label, action_category = (f"Failed (exit {code})" if code is not None else "Failed"), "error"
        title = _failure_heading(ex.command, exit_code=ex.exit_code)
    else:
        action_label, action_category = _CMD_PREFIXES.get(ex.status, ("Running", "command"))
        suffix = ""
        if ex.execution_id and ex.status in {"running", "waiting", "interrupted"}:
            suffix = f" · {ex.execution_id}{' · interactive' if ex.interactive else ''}"
        title = f"{action_label} {ex.command}{suffix}"
    return ToolPreview(
        kind="execute", verb="execute", target=ex.command, title=title, summary=f"execute {ex.command}",
        group="command", action="expand", command_execution=ex,
        action_label=action_label, action_category=action_category,
    )


def _format_seconds(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, (int, float)):
        return f"{value:g}s"
    text = str(value).strip()
    return f"{text}s" if text else ""


def build_web_search_preview(block: ToolBlock) -> ToolPreview:
    query = str(block.arguments.get("query") or "…").replace("\n", " ")
    stats: list[str] = []
    if block.status == "completed" and isinstance(block.artifact, dict):
        if isinstance(results := block.artifact.get("results"), list):
            stats.append(f"{len(results)} results")
        if seconds := _format_seconds(block.artifact.get("response_time")):
            stats.append(seconds)
    return ToolPreview(
        kind="web_search", verb="web_search", target=f'"{query[:80]}"',
        detail=" · ".join(stats), group="web", action="expand",
    )


def build_web_fetch_preview(block: ToolBlock) -> ToolPreview:
    url = str(block.arguments.get("url") or "…").replace("\n", " ")
    title = str((block.artifact if isinstance(block.artifact, dict) else {}).get("title") or "").replace("\n", " ")
    return ToolPreview(kind="web_fetch", verb="web_fetch", target=url[:100], detail=title[:100], group="web", action="expand")


def build_human_input_preview(block: ToolBlock) -> ToolPreview:
    q = str(block.arguments.get("question") or "input required").replace("\n", " ")[:100]
    return ToolPreview(kind="human_input", verb="ask", target=q, summary=f"ask {q}", action="expand")


def _mcp_clean(value: str) -> str:
    from agent.cli.interactions import mcp_display_text

    return " ".join(mcp_display_text(value).split())


def resolve_mcp_identity(
    name: str, *, artifact: Any = None, lookup: Callable[[str], tuple[str, str] | None] | None = None,
) -> tuple[str | None, str | None]:
    from agent.mcp.contracts import is_external_mcp_tool

    if not isinstance(name, str) or not is_external_mcp_tool(name):
        return None, None
    raw_server = artifact.get("mcp_server_name") if isinstance(artifact, Mapping) else None
    raw_tool = artifact.get("mcp_tool_name") if isinstance(artifact, Mapping) else None
    if (not raw_tool or not raw_server) and callable(lookup) and (resolved := lookup(name)) is not None:
        raw_server = raw_server or resolved[0]
        raw_tool = raw_tool or resolved[1]
    server = _mcp_clean(raw_server) if isinstance(raw_server, str) and raw_server.strip() else None
    tool = _mcp_clean(raw_tool) if isinstance(raw_tool, str) and raw_tool.strip() else None
    return server, tool


def format_mcp_display_name(
    name: str, *, artifact: Any = None, lookup: Callable[[str], tuple[str, str] | None] | None = None,
    include_server: bool = True, prefix: str | None = "MCP",
) -> str:
    if not isinstance(name, str):
        return ""
    server, tool = resolve_mcp_identity(name, artifact=artifact, lookup=lookup)
    if not tool:
        return name
    parts = [p for p in (prefix, server if include_server else None, tool) if p]
    return " · ".join(parts)


def mcp_preview_title(name: str, artifact: Any) -> str:
    return format_mcp_display_name(name, artifact=artifact, include_server=True, prefix="MCP")


def _mcp_argument_summary(args: Any) -> str:
    from agent.cli.interactions import mcp_arguments_preview

    chosen: list[str] = []
    extra = False
    for line in mcp_arguments_preview(args, expanded=False).splitlines():
        if "content omitted" in line or not line.startswith("  ") or line.startswith("    "):
            continue
        if compact := " ".join(line.split()):
            if len(chosen) >= _MCP_SUMMARY_ARGS:
                extra = True
                break
            chosen.append(compact)
    if extra:
        chosen.append("…")
    text = " ".join(chosen)
    return text[: _MCP_SUMMARY_LIMIT - 1].rstrip() + "…" if len(text) > _MCP_SUMMARY_LIMIT else text


def build_mcp_preview(block: ToolBlock) -> ToolPreview:
    from agent.cli.interactions import mcp_arguments_preview, mcp_display_text

    target = mcp_preview_title(block.name, block.artifact)
    summary = _mcp_argument_summary(block.arguments)
    structured = mcp_arguments_preview(block.arguments, expanded=True)
    expanded = [PreviewLine("Host (outside sandbox)", "dim")]
    if structured:
        expanded.extend(PreviewLine(line, "dim") for line in structured.splitlines())
    return ToolPreview(
        kind="mcp", verb="MCP", target=target, title=target, summary=target,
        collapsed_lines=(PreviewLine(summary, "dim"),) if summary else (),
        expanded_lines=tuple(expanded), display_output=mcp_display_text(block.output),
        group="other", action="expand", action_label="MCP" if target.startswith("MCP · ") else target,
        action_category="web_mcp",
    )


def build_generic_preview(block: ToolBlock) -> ToolPreview:
    target = _operand(block.arguments)
    return ToolPreview(
        kind=block.name, verb=block.name, target=target,
        summary=f"{block.name} {target}".strip() or block.name, action="expand",
    )


def build_task_preview(block: ToolBlock) -> ToolPreview:
    desc = str(block.arguments.get("description") or "Delegated task")
    compact = " ".join(desc.split()) or "Delegated task"
    return ToolPreview(
        kind="task", verb="SubAgent", target=desc,
        detail="background" if is_background_launch(block.name, block.arguments) else "",
        summary=f"SubAgent · {compact}", action="expand",
        action_label="Running SubAgent" if block.status == "running" else "SubAgent", action_category="agent",
    )


_PREVIEW_BUILDERS: dict[str, PreviewBuilder] = {
    "start_task": build_task_preview, "ls": build_ls_preview, "read": build_read_preview,
    "delete": build_delete_preview, "execute": build_execute_preview, "write_stdin": build_execute_preview,
    "web_search": build_web_search_preview, "web_fetch": build_web_fetch_preview,
    "request_human_input": build_human_input_preview,
}


def tool_group(name: str) -> PreviewGroup:
    return tool_preview_group(name)  # type: ignore[return-value]


def is_mutation_tool(name: str) -> bool:
    return catalog_is_mutation_tool(name)


def _failure_summary(output: str) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        return ""
    if lines[0].startswith("Argument validation failed"):
        return next((l.removeprefix("- ") for l in lines if l.startswith("- ")), lines[0])
    return next((l for l in lines if not l.startswith("Exit code:")), "")


def _failure_lines(
    block: ToolBlock, group: PreviewGroup, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS, output: str | None = None,
) -> list[str]:
    lines = (block.output if output is None else output).strip().splitlines()
    if lines and lines[0].startswith("Argument validation failed"):
        details = [l.strip().removeprefix("- ") for l in lines if l.startswith("- ")]
        shown = details[:limits.head_lines] or lines[:1]
        hidden = len(lines) - len(shown)
    else:
        content = [l for l in lines if l.strip() and not l.strip().startswith("Exit code:")]
        limit = limits.tail_lines if group == "command" else limits.head_lines
        shown = content[-limit:] if group == "command" else content[:limit]
        hidden = len(content) - len(shown)
    if hidden > 0:
        shown.append(hidden_output_notice(hidden))
    return shown


def _build_base_preview(block: ToolBlock, *, limits: UiDisplayLimits, full: bool = False) -> ToolPreview:
    from agent.mcp.contracts import is_external_mcp_tool

    if block.name == "write":
        return build_write_preview(block, limits=limits, full=full)
    if block.name == "edit":
        return build_edit_preview(block, limits=limits, full=full)
    if is_external_mcp_tool(block.name):
        return build_mcp_preview(block)
    return _PREVIEW_BUILDERS.get(block.name, build_generic_preview)(block)


def build_failure_preview(block: ToolBlock, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS) -> ToolPreview:
    base = _build_base_preview(block, limits=limits)
    group = tool_group(block.name)
    phrase, base_action, _ = _phrase_parts(block, success=False, target=base.target)
    output = block.output if base.display_output is None else base.display_output
    code = block.exit_code if type(block.exit_code) is int else None
    head = f"Failed (exit {code})" if code is not None else "Failed"
    return ToolPreview(
        kind="failure", verb="Failed", target=phrase, title=_failure_heading(phrase, exit_code=block.exit_code),
        detail=_failure_summary(output), summary=base.summary,
        lines=tuple(PreviewLine(l, "dim") for l in _failure_lines(block, group, limits=limits, output=output)),
        group=group, action="expand", collapsed_lines=base.collapsed_lines, expanded_lines=base.expanded_lines,
        display_output=base.display_output,
        action_label=f"{head} {base_action}".strip() if base_action else head, action_category="error",
    )


def _finalize_title(block: ToolBlock, preview: ToolPreview) -> ToolPreview:
    if preview.title:
        return preview
    title, action_label, action_category = _phrase_parts(
        block, success=block.status == "completed" and not block.is_error, target=preview.target,
    )
    return replace(
        preview, title=title,
        action_label=preview.action_label or action_label,
        action_category=preview.action_category if preview.action_label else action_category,
        omit_status_suffix=block.name == "request_human_input" and block.status == "waiting",
    )


def build_tool_preview(
    block: ToolBlock, *, limits: UiDisplayLimits = DEFAULT_UI_DISPLAY_LIMITS, full: bool = False,
) -> ToolPreview:
    if is_task_tool(block.name):
        return _finalize_title(block, build_task_preview(block))
    if block.name == "execute":
        return build_execute_preview(block)
    if block.is_error:
        return build_failure_preview(block, limits=limits)
    return _finalize_title(block, _build_base_preview(block, limits=limits, full=full))
