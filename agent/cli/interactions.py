from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import itertools
import json
import re
import shlex
from typing import Any, Literal

from rich.console import Group
from rich.table import Table
from rich.text import Text

from agent.cli.highlighting import CodeRenderer, code_renderer
from agent.cli.previews import format_mcp_display_name
from agent.cli.theme import DEFAULT_THEME, TuiTheme, to_rich_style
from agent.execution.mutations import group_same_file_edit_calls, normalize_edit_path, parse_edit_op
from agent.mcp.contracts import is_external_mcp_tool
from agent.redaction import SecretRef, replace_known_secrets, sanitize_display_text
from agent.secrets.store import ManagedStorage, SecretMetadata, SecretSubmission
from agent.tools.catalog import FILE_MUTATION_TOOLS, WEB_TOOLS, WRITE_STDIN_TOOL
from agent.tools.human_input import RESERVED_FIELD_ID_PREFIX, ensure_other_option

_Secrets = tuple[SecretRef, ...] | tuple[str, ...]
PanelMode = Literal["human", "approval", "secret", "picker"]
SecretStoragePolicy = Literal["ephemeral", "session", "persistent", "choose", "persistent_confirm"]
SystemStepKind = Literal["secret_storage", "confirm_overwrite"]

_STORAGE_STEP_PREFIX = "__secret_storage__:"
_OVERWRITE_STEP_ID = "__confirm_overwrite__"
_INTERACTION_RENDER_IDS = itertools.count(1)
_SYSTEM_STEP_TOKEN = object()
_SYSTEM_STEP_TOKEN_KEY = "_system_token"
_SYSTEM_STEP_KIND_KEY = "_system_kind"
_GENERIC_FIELD_LABELS = frozenset({"reply", "answer", "text", "input", "value", "response", "回复", "回答", "输入"})


def _norm_copy(text: str) -> str:
    return " ".join(text.strip().lower().rstrip("?:：？.。!！").split())


def _is_duplicate_copy(candidate: str, seen: Sequence[str]) -> bool:
    norm = _norm_copy(candidate)
    return not norm or any(_norm_copy(existing) == norm for existing in seen if existing)


def _is_system_step(item: Mapping[str, Any], kind: SystemStepKind | None = None) -> bool:
    return item.get(_SYSTEM_STEP_TOKEN_KEY) is _SYSTEM_STEP_TOKEN and (kind is None or item.get(_SYSTEM_STEP_KIND_KEY) == kind)


def resolve_secret_storage_policy(
    field: Mapping[str, Any], *, source: str = "agent_input",
    consumers: Mapping[str, Sequence[str]] | None = None, fixed_storage: ManagedStorage | None = None,
) -> SecretStoragePolicy:
    if source == "runtime_auth":
        return "ephemeral"
    if fixed_storage is not None:
        return fixed_storage
    scope = str(field.get("secret_scope") or "sandbox").strip().lower()
    if scope not in {"host", "sandbox"}:
        raise ValueError(f"Unsupported secret_scope: {scope!r}")
    name = str(field.get("secret_name") or "").strip()
    if scope == "host":
        return "persistent_confirm" if (consumers and consumers.get(name)) else "choose"
    return "session"


def _approval_text(value: Any, *, secrets: _Secrets = (), preserve_newlines: bool = True) -> str:
    if value is None or value == "":
        return "<not supplied>"
    sanitized = sanitize_display_text(replace_known_secrets(str(value), secrets), keep_newlines=True)
    return sanitized if preserve_newlines else sanitized.replace("\r", r"\r").replace("\n", r"\n").replace("\t", r"\t")


def mcp_display_text(value: str) -> str:
    return sanitize_display_text(value, keep_newlines=True)


def mcp_arguments_preview(args: Any, *, expanded: bool = False, secrets: _Secrets = ()) -> str:
    max_lines, max_chars, max_depth, string_limit = (80, 8000, 8, 1200) if expanded else (8, 700, 4, 100)
    lines: list[str] = []
    remaining, omitted, ancestors = max_chars, False, set[int]()

    def _text(value: str, limit: int) -> str:
        nonlocal omitted
        v = mcp_display_text(replace_known_secrets(value, secrets)).replace("\n", r"\n").replace("\r", r"\r").replace("\t", r"\t")
        if len(v) > limit:
            omitted = True
            return v[:limit] + "… [omitted]"
        return v

    def _emit(line: str) -> None:
        nonlocal remaining, omitted
        if len(line) > remaining:
            remaining, omitted = 0, True
            return
        if len(lines) >= max_lines:
            omitted = True
            return
        lines.append(line)
        remaining -= len(line) + 1

    def _visit(value: Any, prefix: str, depth: int) -> None:
        nonlocal omitted
        if len(lines) >= max_lines or remaining <= 0:
            omitted = True
            return
        if isinstance(value, (dict, list)):
            if not value:
                _emit(prefix + ("{}" if isinstance(value, dict) else "[]"))
                return
            if depth >= max_depth or id(value) in ancestors:
                _emit(prefix + "[nested content omitted]")
                omitted = True
                return
            if prefix.strip():
                _emit(prefix.rstrip())
            ancestors.add(id(value))
            for key, item in (value.items() if isinstance(value, dict) else enumerate(value)):
                if len(lines) >= max_lines or remaining <= 0:
                    omitted = True
                    break
                if isinstance(value, dict):
                    lbl = _text(str(key), 100)
                    lbl = lbl if re.fullmatch(r"[A-Za-z0-9_.-]+", lbl) else json.dumps(lbl, ensure_ascii=False)
                    child = f"{'  ' * (depth + 1)}{lbl}: "
                else:
                    child = f"{'  ' * (depth + 1)}- "
                _visit(item, child, depth + 1)
            ancestors.remove(id(value))
            return
        if isinstance(value, str):
            rendered = _text(value, string_limit)
        elif value is None:
            rendered = "null"
        elif isinstance(value, bool):
            rendered = "true" if value else "false"
        elif isinstance(value, (int, float)):
            rendered = str(value)
        else:
            rendered = "[unsupported value]"
        _emit(prefix + rendered)

    _visit(args, "", 0)
    if omitted:
        lines.append("  … content omitted (bounded preview)" + ("" if expanded else "; Esc, Ctrl+O for more; F2 to reopen approval"))
    return "\n".join(lines)


def _format_visible_stdin(value: str, *, secrets: _Secrets = ()) -> str:
    return sanitize_display_text(replace_known_secrets(value, secrets), keep_newlines=True).replace("\r", r"\r").replace("\n", r"\n").replace("\t", r"\t")


def _plural_lines(n: int) -> str:
    return f"{n} {'line' if n == 1 else 'lines'}"


def _edit_change_summary(args: Mapping[str, Any]) -> tuple[int, int, str] | None:
    old_s, new_s = args.get("old_string"), args.get("new_string")
    if not isinstance(old_s, str) or not isinstance(new_s, str):
        return None
    old_n = len(old_s.splitlines()) or (1 if old_s else 0)
    new_n = len(new_s.splitlines()) or (1 if new_s else 0)
    suffix = " (all occurrences)" if args.get("replace_all") else ""
    return old_n, new_n, f"replace {_plural_lines(old_n)} with {_plural_lines(new_n)}{suffix}"


def _format_merged_edit_approval(group: Sequence[Mapping[str, Any]], *, secrets: _Secrets = ()) -> list[str]:
    first_args = group[0].get("args") if isinstance(group[0].get("args"), Mapping) else {}
    lines = [f"Edit file: {_approval_text(first_args.get('file_path'), secrets=secrets, preserve_newlines=False)}"]
    total_old = total_new = 0
    per_edit: list[str] = []
    for item in group:
        if (s := _edit_change_summary(item.get("args") if isinstance(item.get("args"), Mapping) else {})) is not None:
            total_old += s[0]
            total_new += s[1]
            per_edit.append(s[2])
    if per_edit:
        lines.append(f"Changes: {len(group)} merged edits (replace {_plural_lines(total_old)} with {_plural_lines(total_new)} total)")
        lines.extend(f"  {i}. {desc}" for i, desc in enumerate(per_edit, 1))
    else:
        lines.append(f"Changes: {len(group)} merged edits")
    return lines


def _format_approval_call(
    call: Mapping[str, Any], *, secrets: _Secrets = (), execution_scope: str | None = None,
    mcp_tool_lookup: Callable[[str], tuple[str, str] | None] | None = None, single_call: bool = True,
) -> list[str]:
    from agent.execution.network import network_requested

    name = " ".join(sanitize_display_text(str(call.get("name") or "tool"), keep_newlines=False).split())[:120] or "tool"
    args: dict[str, Any] = call["args"] if isinstance(call.get("args"), dict) else {}
    clean = lambda v: _approval_text(v, secrets=secrets, preserve_newlines=False)  # noqa: E731

    if name == "execute":
        cmd = _approval_text(args.get("command"), secrets=secrets, preserve_newlines=True)
        lines = ["Command:", *(cmd.splitlines() or [""]), *([""] if single_call else [])]
        lines.append("Network access: internet, localhost and LAN" if network_requested(args) else "Network access: off" + (" (default)" if "network" not in args else ""))
        if isinstance(raw_refs := args.get("secret_refs"), list) and raw_refs:
            safe_refs = ", ".join(clean(r) for r in raw_refs if r)
            if safe_refs:
                lines.append(f"Credentials: {safe_refs}")
        scope = (execution_scope or "Sandbox") + (" · interactive (PTY)" if args.get("tty") else " · interactive (pipe)" if args.get("interactive") else "")
        return [*lines, f"Execution scope: {scope}"]

    if name in FILE_MUTATION_TOOLS:
        target = clean(args.get("file_path"))
        if name == "write":
            lines = [f"Write file: {target}"]
            if isinstance(raw := args.get("content"), str):
                lines.append("Content: empty file" if not raw else f"Content: {_plural_lines(len(raw.splitlines()))} ({len(raw.encode('utf-8'))} bytes)")
            return lines
        if name == "edit":
            lines = [f"Edit file: {target}"]
            if (s := _edit_change_summary(args)) is not None:
                lines.append(f"Change: {s[2]}")
            return lines
        return [f"Delete file: {target}"]

    if name in WEB_TOOLS:
        if name == "web_search":
            lines = [f'Web search: "{clean(args.get("query"))}"']
            if args.get("ori_question"):
                lines.append(f"Original question: {clean(args['ori_question'])}")
            if args.get("localization"):
                lines.append(f"Localization: {clean(args['localization'])}")
        else:
            lines = [f"Fetch URL: {clean(args.get('url'))}"]
        return [*lines, "Network access: DeepSeek API (host)"]

    if name == WRITE_STDIN_TOOL:
        eid, action = clean(args.get("execution_id")), str(args.get("action") or "write").strip().lower()
        if action == "cancel":
            return [f"Cancel running process: {eid}"]
        if action == "close":
            return [f"Close stdin (EOF) for process: {eid}"]
        chars = args.get("chars")
        return [f"Send stdin to process: {eid}", f"Input: {_format_visible_stdin(chars, secrets=secrets)}" if isinstance(chars, str) and chars else "Input: <empty poll>"]

    if name == "mcp_add":
        transport = str(args.get("transport") or "<not supplied>")
        lines = [f"Add MCP server: {clean(args.get('name'))}", f"Transport: {transport}"]
        if transport == "stdio":
            cmd = str(args.get("command") or "")
            argv = args.get("argv") if isinstance(args.get("argv"), list) else (args.get("args") if isinstance(args.get("args"), list) else [])
            if argv:
                parts = [clean(p) for p in [cmd, *(str(i) for i in argv)] if p != ""]
                rendered = shlex.join(parts) if parts else "<not supplied>"
            else:
                rendered = clean(cmd)
            lines.append(f"Host command (runs outside the sandbox): {rendered}")
        else:
            lines.append(f"URL: {clean(args.get('url'))}")
        auth = str(args.get("auth_type") or "none")
        token_env = clean(args.get("token_env")) if args.get("token_env") else ""
        lines.append(f"Auth: {auth}" + (f" via environment variable {token_env}" if auth == "bearer" and token_env else ""))
        if isinstance(env_pass := args.get("env_passthrough"), list) and env_pass:
            if safe := ", ".join(clean(i) for i in env_pass if i):
                lines.append(f"Env passthrough: {safe}")
        return [*lines, "Target: Host MCP configuration"]

    if name == "mcp_remove":
        return [f"Remove MCP server: {clean(args.get('name'))}", "Target: Host MCP configuration"]

    if is_external_mcp_tool(name):
        label = format_mcp_display_name(name, lookup=mcp_tool_lookup, include_server=True, prefix=None)
        return [f"MCP tool: {label}", "Execution: Host (outside sandbox)", "Arguments:\n" + mcp_arguments_preview(call.get("args", {}), expanded=True, secrets=secrets)]

    lines = [f"Action: {name}"]
    if args:
        lines.append("Arguments:\n" + mcp_arguments_preview(args, expanded=True, secrets=secrets))
    return lines


def _render_approval_body(question: str, *, theme: TuiTheme = DEFAULT_THEME) -> list[Text]:
    err = to_rich_style(theme.tokens.interaction_error)
    return [Text(l, style=err) if ("outside sandbox" in l.lower() or "outside the sandbox" in l.lower()) else Text(l) for l in question.splitlines()]


@dataclass
class InteractionController:
    kind: str
    title: str
    question: str
    fields: list[dict[str, Any]]
    interaction_id: str = ""
    reason: str = ""
    source: str = "agent_input"
    recommendation: dict[str, Any] = field(default_factory=dict)
    impact: list[str] = field(default_factory=list)
    index: int = 0
    option_index: int = 0
    values: dict[str, Any] = field(default_factory=dict)
    custom_entry: bool = False
    custom_values: dict[str, str] = field(default_factory=dict)
    error: str = ""
    tool_call_ids: list[str] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    _secret_values: dict[str, str] = field(default_factory=dict, repr=False)
    _secret_consumers: dict[str, tuple[str, ...]] = field(default_factory=dict)
    _secret_fixed_storages: dict[str, ManagedStorage] = field(default_factory=dict)
    _secret_confirmed_storages: dict[str, ManagedStorage] = field(default_factory=dict)
    overwrite_confirmed: bool = False
    _overwrite_authorized_targets: tuple[tuple[str, ManagedStorage], ...] = field(default_factory=tuple)
    overwrite_declined: bool = False
    persistence_declined: bool = False
    body_scroll: int = 0
    _body_max_scroll: int = 0
    _body_page_size: int = 5
    auth_callback: Any = field(default=None, repr=False)
    on_option_change: Callable[[dict[str, Any]], None] | None = field(default=None, repr=False)
    _render_id: int = field(default_factory=lambda: next(_INTERACTION_RENDER_IDS), repr=False, compare=False)

    @classmethod
    def human(
        cls, payload: dict[str, Any], *, auth_callback: Any = None,
        secret_consumers: Mapping[str, Sequence[str]] | None = None,
    ) -> InteractionController:
        raw_fields = payload.get("fields") if isinstance(payload.get("fields"), list) else []
        fields = [dict(i) for i in raw_fields] if raw_fields else [{"id": "text", "type": "textarea", "label": "Reply", "required": True, "options": []}]
        source = str(payload.get("source") or "agent_input")
        if source not in {"agent_input", "runtime_auth"}:
            source = "agent_input"
        trusted = {str(k): tuple(str(s) for s in v if str(s)) for k, v in (secret_consumers or {}).items() if str(k)}
        for item in fields:
            item.pop(_SYSTEM_STEP_TOKEN_KEY, None)
            item.pop(_SYSTEM_STEP_KIND_KEY, None)
            ftype = str(item.get("type") or "text")
            if ftype == "boolean" and not item.get("options"):
                item["options"] = [{"value": False, "label": "No", "description": ""}, {"value": True, "label": "Yes", "description": ""}]
            elif ftype in {"single_select", "multi_select"}:
                item["options"] = ensure_other_option(item.get("options") or [])
        raw_title, raw_q = str(payload.get("title") or "").strip(), str(payload.get("question") or "").strip()
        secret_only = bool(fields) and all(str(i.get("type") or "") == "secret" for i in fields)
        return cls(
            kind="human", source=source, title=raw_title or ("Authentication required" if source == "runtime_auth" else "Input required"),
            question=raw_q or ("" if (raw_title or secret_only) else "Please provide the requested information."),
            reason=str(payload.get("reason") or ""), fields=fields, interaction_id=str(payload.get("interactionId") or ""),
            recommendation=payload["recommendation"] if isinstance(payload.get("recommendation"), dict) else {},
            impact=[str(i) for i in payload.get("impact", [])], _secret_consumers=trusted,
            auth_callback=auth_callback if source == "runtime_auth" else None,
        )

    @classmethod
    def approval(
        cls, calls: list[dict[str, Any]], *, secrets: _Secrets = (), execution_scope: str | None = None,
        mcp_tool_lookup: Callable[[str], tuple[str, str] | None] | None = None,
    ) -> InteractionController:
        edits_by_path, conflicting = group_same_file_edit_calls(calls)
        mergeable = {
            norm for norm, grp in edits_by_path.items()
            if norm not in conflicting and len(grp) >= 2 and all(parse_edit_op(i.get("args")) is not None for i in grp)
        }
        entries: list[tuple[str, Any]] = []
        emitted: set[str] = set()
        for call in calls:
            if str(call.get("name") or "") == "edit":
                args = call.get("args") if isinstance(call.get("args"), Mapping) else {}
                if (norm := normalize_edit_path(args.get("file_path"))) is not None and norm in mergeable:
                    if norm not in emitted:
                        emitted.add(norm)
                        entries.append(("merged_edit", edits_by_path[norm]))
                    continue
            entries.append(("call", call))
        single = len(entries) == 1
        blocks: list[str] = []
        for idx, (ekind, payload) in enumerate(entries, 1):
            clines = (
                _format_merged_edit_approval(payload, secrets=secrets) if ekind == "merged_edit"
                else _format_approval_call(payload, secrets=secrets, execution_scope=execution_scope, mcp_tool_lookup=mcp_tool_lookup, single_call=single)
            )
            if single:
                blocks.append("\n".join(clines))
            else:
                ind = [
                    (f"{idx}. {sub}" if li == 0 and si == 0 else (f"   {sub}" if sub else ""))
                    for li, raw in enumerate(clines) for si, sub in enumerate(raw.splitlines() or [""])
                ]
                blocks.append("\n".join(ind))
        return cls(
            kind="approval", title="Approval required" if single else f"Approval required ({len(entries)} actions)",
            question="\n\n".join(blocks),
            fields=[{"id": "approved", "type": "single_select", "label": "", "required": True, "options": [
                {"value": "reject", "label": "Reject", "description": ""}, {"value": "approve", "label": "Run", "description": ""},
            ]}],
            tool_call_ids=[str(c.get("toolCallId") or "") for c in calls if c.get("toolCallId")], calls=list(calls),
        )

    @classmethod
    def pause(cls) -> InteractionController:
        return cls(
            kind="pause", title="Paused", question="Continue the agent run?",
            fields=[{"id": "continue", "type": "single_select", "label": "Decision", "required": True, "options": [
                {"value": "stay", "label": "No", "description": ""}, {"value": "continue", "label": "Yes", "description": ""},
            ]}],
        )

    @property
    def current(self) -> dict[str, Any]:
        return self.fields[min(self.index, len(self.fields) - 1)]

    @property
    def accepts_text(self) -> bool:
        return self.custom_entry or str(self.current.get("type")) in {"text", "textarea"}

    @property
    def accepts_secret(self) -> bool:
        return not self.custom_entry and str(self.current.get("type")) == "secret"

    @property
    def has_secret_fields(self) -> bool:
        return any(str(i.get("type")) == "secret" for i in self.fields)

    @property
    def panel_mode(self) -> PanelMode:
        if self.kind == "approval":
            return "approval"
        if self.accepts_secret or _is_system_step(self.current):
            return "secret"
        return "human" if self.kind == "human" else "picker"

    @property
    def has_body_overflow(self) -> bool:
        return self._body_max_scroll > 0

    def scroll_body(self, delta: int) -> None:
        self.body_scroll = max(0, min(self._body_max_scroll, self.body_scroll + delta)) if self._body_max_scroll > 0 else max(0, self.body_scroll + delta)

    def page_body(self, direction: int) -> None:
        step = max(1, self._body_page_size - 1)
        self.scroll_body(step if direction > 0 else -step)

    def secret_storage_policy(self, field_id: str, field: Mapping[str, Any]) -> SecretStoragePolicy:
        return resolve_secret_storage_policy(field, source=self.source, consumers=self._secret_consumers, fixed_storage=self._secret_fixed_storages.get(field_id))

    def _confirmed_secret_storage(self, field_id: str, field: Mapping[str, Any]) -> ManagedStorage:
        if field_id in self._secret_confirmed_storages:
            return self._secret_confirmed_storages[field_id]
        policy = self.secret_storage_policy(field_id, field)
        if policy in {"persistent", "session"}:
            return policy
        raise ValueError(f"Credential storage for {field.get('secret_name') or field_id} requires explicit user confirmation")

    def _invalidate_overwrite_confirmation(self) -> None:
        self.overwrite_confirmed = self.overwrite_declined = False
        self._overwrite_authorized_targets = ()
        before = len(self.fields)
        self.fields = [i for i in self.fields if not _is_system_step(i, "confirm_overwrite")]
        if len(self.fields) != before:
            self.index = min(self.index, len(self.fields) - 1) if self.fields else 0

    def is_overwrite_authorized(self, targets: Sequence[tuple[str, ManagedStorage]] | None = None) -> bool:
        expected = tuple(targets) if targets is not None else tuple(self.secret_targets())
        return self.overwrite_confirmed and bool(expected) and expected == self._overwrite_authorized_targets

    def plain_values(self) -> dict[str, Any]:
        secret_ids = {str(i.get("id") or "") for i in self.fields if not _is_system_step(i) and str(i.get("type") or "") == "secret"}
        return {k: v for k, v in self.values.items() if k not in secret_ids and not str(k).startswith(RESERVED_FIELD_ID_PREFIX)}

    def secret_targets(self) -> list[tuple[str, ManagedStorage]]:
        if self.source == "runtime_auth":
            return []
        out: list[tuple[str, ManagedStorage]] = []
        for idx, item in enumerate(self.fields):
            if _is_system_step(item) or str(item.get("type")) != "secret":
                continue
            fid, sname = str(item.get("id") or f"field_{idx}"), str(item.get("secret_name") or "").strip()
            if sname and self._secret_values.get(fid, "") != "":
                out.append((sname, self._confirmed_secret_storage(fid, item)))
        return out

    def secret_submissions(self) -> dict[str, SecretSubmission]:
        if self.source == "runtime_auth":
            return {}
        authorized = self.is_overwrite_authorized(self.secret_targets())
        subs: dict[str, SecretSubmission] = {}
        for idx, item in enumerate(self.fields):
            if _is_system_step(item) or str(item.get("type")) != "secret":
                continue
            fid = str(item.get("id") or f"field_{idx}")
            if (raw := self._secret_values.get(fid, "")) != "":
                subs[fid] = SecretSubmission(value=raw, storage=self._confirmed_secret_storage(fid, item), overwrite=authorized)
        return subs

    def prepare_secret_submission(
        self, check_overwrites: Callable[[list[tuple[str, ManagedStorage]]], list[SecretMetadata]],
        *, targets: Sequence[tuple[str, ManagedStorage]] | None = None,
    ) -> Literal["ready", "declined", "needs_overwrite"]:
        if self.persistence_declined or self.overwrite_declined:
            return "declined"
        pending = list(targets) if targets is not None else self.secret_targets()
        if pending and not self.is_overwrite_authorized(pending):
            if conflicts := check_overwrites(pending):
                self.prompt_overwrite_confirmation(conflicts, targets=pending)
                return "needs_overwrite"
        return "ready"

    def runtime_auth_secret(self) -> str:
        return self._secret_values.get(str(self.fields[0].get("id") or "password") if self.fields else "password", "")

    def clear_secrets(self) -> None:
        self._secret_values.clear()
        self._secret_confirmed_storages.clear()
        self.overwrite_confirmed = self.overwrite_declined = self.persistence_declined = False
        self._overwrite_authorized_targets = ()
        self.auth_callback = None
        self.fields = [i for i in self.fields if not _is_system_step(i)]
        self.index = min(self.index, len(self.fields) - 1) if self.fields else 0

    def prompt_overwrite_confirmation(
        self, conflicts: list[SecretMetadata], *, targets: Sequence[tuple[str, ManagedStorage]] | None = None,
    ) -> None:
        if targets is not None:
            pending = tuple(targets)
        else:
            try:
                pending = tuple(self.secret_targets())
            except ValueError:
                pending = ()
        pending = pending or tuple((m.name, m.storage) for m in conflicts)
        names = ", ".join(f"{m.name} ({m.storage})" for m in conflicts)
        self._invalidate_overwrite_confirmation()
        self.fields.append({
            "id": _OVERWRITE_STEP_ID, _SYSTEM_STEP_TOKEN_KEY: _SYSTEM_STEP_TOKEN,
            _SYSTEM_STEP_KIND_KEY: "confirm_overwrite", "_overwrite_targets": pending,
            "type": "single_select", "label": "Overwrite existing credential?",
            "warning": f"Warning: {names} already exists and will be replaced.", "required": True,
            "options": [{"value": "cancel", "label": "Cancel", "description": ""}, {"value": "overwrite", "label": "Overwrite", "description": ""}],
        })
        self.index = len(self.fields) - 1
        self._reset_step_state()

    def move(self, delta: int) -> None:
        if self.custom_entry or self.accepts_secret:
            return
        if options := self.current.get("options") or []:
            self.option_index = (self.option_index + delta) % len(options)
            if callable(self.on_option_change):
                self.on_option_change(options[self.option_index])

    def exit_custom_entry(self) -> bool:
        if not self.custom_entry:
            return False
        self.custom_entry = False
        self.error, self.body_scroll = "", 0
        return True

    def _reset_step_state(self) -> None:
        self.option_index = self.body_scroll = 0
        self.error = ""

    def _clear_secret_field(self, field_id: str) -> None:
        if field_id:
            self._secret_values.pop(field_id, None)
            self._secret_confirmed_storages.pop(field_id, None)

    def step_back(self) -> tuple[bool, str | None]:
        if self.custom_entry:
            self.exit_custom_entry()
            return True, None
        cur = self.current
        if _is_system_step(cur, "secret_storage"):
            self.fields.pop(self.index)
            self.index = max(0, self.index - 1)
            self._reset_step_state()
            self._clear_secret_field(str(cur.get("target_field_id") or ""))
            self._invalidate_overwrite_confirmation()
            return True, None
        if _is_system_step(cur, "confirm_overwrite"):
            self._invalidate_overwrite_confirmation()
            self.index = max(0, len(self.fields) - 1)
            self._reset_step_state()
        elif self.index > 0:
            self.index -= 1
            self._reset_step_state()
        else:
            return False, None
        fid = str(self.current.get("id") or "")
        if self.accepts_secret:
            self._clear_secret_field(fid)
            self._invalidate_overwrite_confirmation()
            return True, None
        prev = self.values.get(fid, "")
        return True, prev if (self.accepts_text and isinstance(prev, str)) else None

    def _build_storage_step(self, *, field_id: str, secret_name: str, secret_scope: str, policy: SecretStoragePolicy) -> dict[str, Any]:
        consumers = self._secret_consumers.get(secret_name, ())
        base = {
            "id": f"{_STORAGE_STEP_PREFIX}{field_id}", _SYSTEM_STEP_TOKEN_KEY: _SYSTEM_STEP_TOKEN,
            _SYSTEM_STEP_KIND_KEY: "secret_storage", "type": "single_select", "target_field_id": field_id,
            "storage_policy": policy, "secret_name": secret_name, "secret_scope": secret_scope,
            "consumers": consumers, "required": True,
        }
        if policy == "persistent_confirm":
            ct = ", ".join(consumers)
            return {
                **base, "step_title": "Confirm encrypted storage",
                "step_body": f"Store {secret_name} encrypted on this device for MCP ({ct})?" if ct else f"Store {secret_name} encrypted on this device for future sessions?",
                "options": [{"value": "cancel", "label": "Cancel", "description": ""}, {"value": "persistent", "label": "Store encrypted on this device", "description": ""}],
            }
        return {
            **base, "step_title": "Credential storage",
            "step_body": f"Choose how to store {secret_name} ({secret_scope})." + (" Global MCP requires encrypted storage on this device." if secret_scope == "host" else ""),
            "options": [{"value": "session", "label": "This session only", "description": ""}, {"value": "persistent", "label": "Store encrypted on this device", "description": ""}],
        }

    def accept_secret(self, secret_text: str) -> bool:
        cur = self.current
        fid = str(cur.get("id") or f"field_{self.index}")
        if cur.get("required") and secret_text == "":
            self.error = "This field is required."
            return False
        self._invalidate_overwrite_confirmation()
        policy = self.secret_storage_policy(fid, cur)
        if secret_text != "":
            self._secret_values[fid] = secret_text
            if policy in {"choose", "persistent_confirm"}:
                self._secret_confirmed_storages.pop(fid, None)
                self.fields = [i for i in self.fields if not (_is_system_step(i, "secret_storage") and i.get("target_field_id") == fid)]
                self.fields.insert(self.index + 1, self._build_storage_step(
                    field_id=fid, secret_name=str(cur.get("secret_name") or "").strip(),
                    secret_scope=str(cur.get("secret_scope") or "host").strip().lower(), policy=policy,
                ))
                self.index += 1
                self._reset_step_state()
                return False
            if policy in {"persistent", "session"}:
                self._secret_confirmed_storages[fid] = policy
        else:
            self._clear_secret_field(fid)
        self.error = ""
        if self.index + 1 < len(self.fields):
            self.index += 1
            self._reset_step_state()
            return False
        return True

    def toggle(self) -> None:
        if self.custom_entry or self.current.get("type") != "multi_select" or not (options := self.current.get("options") or []):
            return
        fid = str(self.current.get("id") or "field")
        selected = list(self.values.get(fid) or [])
        opt = options[self.option_index]
        if opt.get("allowsCustomText"):
            if fid in self.custom_values:
                custom = self.custom_values.pop(fid)
                for rev_idx in range(len(selected) - 1, -1, -1):
                    if str(selected[rev_idx]) == str(custom):
                        selected.pop(rev_idx)
                        break
                self.values[fid] = selected
            else:
                self.custom_entry = True
            return
        val = str(opt.get("value"))
        match_idx = next((idx for idx, item in enumerate(selected) if str(item) == val), None)
        if match_idx is not None:
            selected.pop(match_idx)
        else:
            selected.append(val)
        self.values[fid] = selected

    def accept(self, text: str = "") -> bool:
        cur = self.current
        fid, ftype = str(cur.get("id") or f"field_{self.index}"), str(cur.get("type") or "text")
        if not self.custom_entry and ftype == "secret":
            return self.accept_secret(text)
        options = cur.get("options") or []
        if _is_system_step(cur, "secret_storage"):
            choice = str(options[self.option_index].get("value") or "cancel") if options else "cancel"
            target_id = str(cur.get("target_field_id") or "")
            self.fields.pop(self.index)
            self._reset_step_state()
            if choice == "cancel":
                self.clear_secrets()
                self.persistence_declined = True
                return True
            if target_id and choice in {"session", "persistent"}:
                if self._secret_confirmed_storages.get(target_id) != choice:
                    self._invalidate_overwrite_confirmation()
                self._secret_confirmed_storages[target_id] = choice  # type: ignore[assignment]
            return self.index >= len(self.fields)
        if _is_system_step(cur, "confirm_overwrite"):
            choice = str(options[self.option_index].get("value") or "cancel") if options else "cancel"
            auth_targets = tuple(cur.get("_overwrite_targets") or ())
            self.fields.pop(self.index)
            self.index = min(self.index, len(self.fields) - 1) if self.fields else 0
            self._reset_step_state()
            if choice != "overwrite":
                self.clear_secrets()
                self.overwrite_declined = True
                return True
            self.overwrite_confirmed, self.overwrite_declined = True, False
            self._overwrite_authorized_targets = auth_targets or tuple(self.secret_targets())
            return True
        value: Any
        if self.custom_entry:
            if not (custom := text.strip()):
                self.error = "Enter a custom answer."
                return False
            self.custom_entry, self.error = False, ""
            self.custom_values[fid] = custom
            if ftype == "multi_select":
                self.values[fid] = [*(self.values.get(fid) or []), custom]
                return False
            value = custom
        elif ftype in {"text", "textarea"}:
            value = text.strip()
        elif ftype == "multi_select":
            if options and options[self.option_index].get("allowsCustomText") and fid not in self.custom_values:
                self.custom_entry, self.error = True, ""
                return False
            value = self.values.get(fid) or []
        elif options:
            opt = options[self.option_index]
            if opt.get("allowsCustomText"):
                self.custom_entry, self.error = True, ""
                return False
            raw = opt.get("value")
            value = raw if ftype == "boolean" else str(raw or "")
        else:
            value = text.strip()
        if cur.get("required") and (value == "" or value == []):
            self.error = "This field is required."
            return False
        self.values[fid] = value
        self.error = ""
        if self.index + 1 < len(self.fields):
            self.index += 1
            self._reset_step_state()
            return False
        return True

    def _logical_progress(self) -> tuple[int, int]:
        total = sum(1 for i in self.fields if not _is_system_step(i))
        if _is_system_step(self.current):
            return total, total
        pos = sum(1 for i in self.fields[: self.index + 1] if not _is_system_step(i))
        return max(1, pos), max(1, total)

    def _recommendation_targets_other_option_field(self) -> bool:
        return bool(self.recommendation) and any(
            self._option_matches_recommendation(opt)
            for idx, item in enumerate(self.fields) if idx != self.index and not _is_system_step(item)
            for opt in (item.get("options") or ())
        )

    def _option_matches_recommendation(self, option: Mapping[str, Any]) -> bool:
        if option.get("allowsCustomText") or not (rec := str(self.recommendation.get("value") or "").strip()):
            return False
        ov, ol = str(option.get("value") or "").strip(), str(option.get("label") or "").strip()
        return rec in {ov, ol} or rec.lower() in {ov.lower(), ol.lower()}

    def _theme_styles(self, mode: PanelMode, theme: TuiTheme = DEFAULT_THEME) -> tuple[str, str]:
        t = theme.tokens
        if mode == "secret":
            return to_rich_style(t.interaction_secret_title), to_rich_style(t.interaction_secret_selected)
        if mode == "approval":
            return to_rich_style(t.interaction_approval_title), to_rich_style(t.interaction_approval_selected)
        return to_rich_style(t.interaction_human_title), to_rich_style(t.interaction_human_selected)

    @staticmethod
    def _markdown(text: str, theme: TuiTheme) -> Any:
        ps = theme.pygments_style()
        return (code_renderer if ps is code_renderer.theme else CodeRenderer(theme=ps)).markdown(text)

    def _render_secret_header(self, title_style: str, theme: TuiTheme = DEFAULT_THEME) -> list[Any]:
        cur, muted = self.current, to_rich_style(theme.tokens.muted_text)
        if _is_system_step(cur, "confirm_overwrite"):
            return [Text("Overwrite existing credential?", style=title_style), Text(""), Text(str(cur.get("warning") or "Warning: existing credential will be replaced."), style=to_rich_style(theme.tokens.interaction_error)), Text("")]
        if _is_system_step(cur, "secret_storage"):
            parts: list[Any] = [Text(str(cur.get("step_title") or "Credential storage"), style=title_style), Text("")]
            if body := str(cur.get("step_body") or ""):
                parts.extend([Text(body), Text("")])
            return parts
        pos, total = self._logical_progress()
        heading = ("Authentication required" if self.source == "runtime_auth" else "Credential required") + (f" ({pos}/{total})" if total > 1 else "")
        parts, seen = [Text(heading, style=title_style), Text("")], [heading]
        lbl = str(cur.get("label") or "").strip()
        if lbl and _norm_copy(lbl) not in _GENERIC_FIELD_LABELS and not _is_duplicate_copy(lbl, seen):
            parts.append(Text(lbl, style="bold"))
            seen.append(lbl)
        elif self.title and not _is_duplicate_copy(self.title, seen):
            parts.append(Text(self.title, style="bold"))
            seen.append(self.title)
        for cand in ((self.question,) if (total > 1 and pos > 1) else (self.question, self.reason)):
            if (text := cand.strip()) and not _is_duplicate_copy(text, seen):
                parts.append(Text(text, style=muted if len(seen) >= 2 else ""))
                seen.append(text)
        return parts

    def _render_header(self, mode: PanelMode, title_style: str, has_options: bool, theme: TuiTheme = DEFAULT_THEME) -> list[Any]:
        muted = to_rich_style(theme.tokens.muted_text)
        if mode == "secret":
            return self._render_secret_header(title_style, theme=theme)
        if mode == "approval":
            parts: list[Any] = [Text(self.title, style=title_style)]
            if self.question:
                parts.extend([Text(""), *_render_approval_body(self.question, theme=theme)])
            return [*parts, Text("")] if has_options else parts
        if mode == "human":
            pos, total = self._logical_progress()
            parts, seen = [Text(self.title, style=title_style)], [self.title]
            if self.question and not _is_duplicate_copy(self.question, seen):
                parts.append(self._markdown(self.question, theme))
                seen.append(self.question)
            if pos == 1 and self.reason and not _is_duplicate_copy(self.reason, seen):
                parts.append(Text(self.reason, style=muted))
                seen.append(self.reason)
            if pos == 1 and self.impact:
                parts.append(Text(f"Impact: {self.impact[0]}" if len(self.impact) == 1 else "Impact:\n" + "\n".join(f"• {i}" for i in self.impact), style=muted))
            lbl = str(self.current.get("label") or self.current.get("id") or "").strip()
            if total > 1:
                parts.append(Text(f"{pos}/{total}  {lbl}" if lbl and not _is_duplicate_copy(lbl, seen) else f"{pos}/{total}", style="bold"))
            elif lbl and _norm_copy(lbl) not in _GENERIC_FIELD_LABELS and not _is_duplicate_copy(lbl, seen):
                parts.append(Text(lbl, style="bold"))
            if not has_options and not self.custom_entry and self.recommendation and not self._recommendation_targets_other_option_field():
                if rec_val := str(self.recommendation.get("value") or "").strip():
                    rec_why = str(self.recommendation.get("reason") or "").strip()
                    parts.append(Text(f"Suggested: {rec_val}" + (f" — {rec_why}" if rec_why and not _is_duplicate_copy(rec_why, seen) else ""), style=muted))
            return [*parts, Text("")] if has_options else parts
        parts = [Text(self.title, style=title_style)]
        if self.reason:
            parts.append(Text(self.reason, style=muted))
        if self.question:
            parts.append(Text(self.question) if self.kind == "mcp_confirm" else self._markdown(self.question, theme))
        if self.recommendation:
            parts.append(Text(f"Recommended: {self.recommendation.get('value') or ''} {self.recommendation.get('reason') or ''}".strip(), style=to_rich_style(theme.tokens.interaction_recommend)))
        if self.impact:
            parts.append(Text("Impact:\n" + "\n".join(f"• {i}" for i in self.impact), style=to_rich_style(theme.tokens.interaction_impact)))
        if len(self.fields) > 1:
            parts.append(Text(f"{self.index + 1}/{len(self.fields)}  {self.current.get('label') or self.current.get('id') or ''}", style="bold"))
        return parts

    def _render_options(self, mode: PanelMode, selected_style: str, theme: TuiTheme = DEFAULT_THEME) -> list[Any]:
        cur = self.current
        if self.custom_entry or self.accepts_secret or not (options := cur.get("options") or []):
            return []
        fid = str(cur.get("id") or "")
        selected, rec_reason = self.values.get(fid) or [], str(self.recommendation.get("reason") or "").strip()
        seen_ctx = [self.title, self.question, self.reason]
        muted, badge = to_rich_style(theme.tokens.muted_text), to_rich_style(theme.tokens.interaction_current_badge)
        rendered: list[Any] = []
        for idx, opt in enumerate(options):
            ptr = "→" if idx == self.option_index else " "
            checked = (fid in self.custom_values) if opt.get("allowsCustomText") else (opt.get("value") in selected)
            mark = "[x]" if checked else "[ ]" if cur.get("type") == "multi_select" else ""
            olbl, desc = str(opt.get("label") or ""), str(opt.get("description") or "").strip()
            style = selected_style if idx == self.option_index else ""
            if mode == "picker":
                prefix = f"{ptr} {mark} "
                lt = Text(f"{prefix}{olbl}  {desc}".rstrip(), style=style)
                if olbl.endswith(" · current"):
                    ms = len(prefix) + len(olbl) - len("· current")
                    lt.stylize(badge, ms, ms + len("· current"))
                if rl := opt.get("right_label"):
                    row = Table.grid(expand=True, padding=(0, 1))
                    row.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
                    row.add_column(width=len(str(rl)), justify="right", no_wrap=True)
                    row.add_row(lt, Text(str(rl), style=style))
                    rendered.append(row)
                else:
                    rendered.append(lt)
                continue
            prefix = f"{ptr} {mark} " if mark else f"{ptr} "
            is_rec = mode == "human" and self._option_matches_recommendation(opt)
            if desc and _is_duplicate_copy(desc, [*seen_ctx, olbl]):
                desc = ""
            line = Text(f"{prefix}{olbl}{' (recommended)' if is_rec else ''}", style=style)
            if desc:
                line.append(f"  {desc}", style=style or muted)
            if is_rec and rec_reason and not _is_duplicate_copy(rec_reason, [*seen_ctx, olbl, desc]):
                line.append(f"\n{' ' * len(prefix)}  {rec_reason}", style=muted)
            rendered.append(line)
        return rendered

    def _render_secret_notice(self, theme: TuiTheme = DEFAULT_THEME) -> list[Text]:
        if not self.accepts_secret:
            return []
        muted = to_rich_style(theme.tokens.muted_text)
        if self.source == "runtime_auth":
            return [Text(""), Text("Used for this authentication only. Not stored.", style=muted)]
        cur = self.current
        fid = str(cur.get("id") or f"field_{self.index}")
        sname, sscope = str(cur.get("secret_name") or "").strip(), str(cur.get("secret_scope") or "sandbox").strip().lower()
        policy, consumers = self.secret_storage_policy(fid, cur), self._secret_consumers.get(sname, ())
        ref_parts = [
            *([sname] if sname and _norm_copy(sname) != _norm_copy(str(cur.get("label") or "").strip()) else []),
            *([f"MCP: {', '.join(consumers)}"] if consumers else ([sscope] if sscope else [])),
        ]
        ref_suffix = f" ({' · '.join(ref_parts)})" if ref_parts else ""
        msg_map = {
            "session": f"Available only for this session{ref_suffix}.",
            "persistent": f"Stored encrypted on this device for future sessions{ref_suffix}.",
            "persistent_confirm": f"Confirm encrypted storage on this device in the next step{ref_suffix}.",
        }
        lines = [Text(""), Text(msg_map.get(policy, f"Choose storage in the next step{ref_suffix}."), style=muted)]
        if self.source == "agent_input":
            lines.append(Text("The agent receives only the credential name.", style=muted))
        return lines

    def _footer_hint(self, mode: PanelMode, has_options: bool) -> str:
        cur = self.current
        if self.custom_entry:
            return "Enter submit · Ctrl+J newline · Esc back"
        if mode == "approval":
            return "↑↓ select · Enter confirm · Esc close · F2 reopen"
        if mode == "secret":
            if self.source == "runtime_auth":
                return "Enter submit · Esc cancel"
            esc = "Esc close · F2 reopen" if self.kind == "human" else "Esc cancel"
            if _is_system_step(cur, "secret_storage") or _is_system_step(cur, "confirm_overwrite"):
                return f"↑↓ select · Enter confirm · Shift+Tab back · {esc}"
            back = " · Shift+Tab back" if self.index > 0 else ""
            return f"Enter submit{back} · {esc}"
        if mode == "human":
            back = " · Shift+Tab back" if self.index > 0 else ""
            if cur.get("type") == "multi_select" and has_options:
                return f"↑↓ select · Space toggle · Enter confirm{back} · Esc close"
            return f"↑↓ select · Enter confirm{back} · Esc close" if has_options else f"Enter submit · Ctrl+J newline{back} · Esc close"
        if self.kind == "theme":
            return "↑↓ preview · Enter apply · Esc revert"
        if self.kind == "model_reasoning" or (self.kind == "model" and self.values.get("source")):
            return "↑↓ select  Enter confirm  Esc back"
        if self.kind == "pause" and has_options:
            return "↑↓ select  Enter confirm  Esc cancel · F2 to reopen"
        return "↑↓ select  Enter confirm  Esc cancel" if has_options else "Enter submit  Ctrl+J newline  Esc cancel"

    def _render_footer(self, mode: PanelMode, has_options: bool, theme: TuiTheme = DEFAULT_THEME) -> list[Any]:
        parts: list[Any] = self._render_secret_notice(theme=theme) if mode == "secret" else []
        if self.error:
            if mode in {"human", "approval", "secret"} and not parts:
                parts.append(Text(""))
            parts.append(Text(self.error, style=to_rich_style(theme.tokens.interaction_error)))
        if self.custom_entry:
            if mode == "human" and not parts:
                parts.append(Text(""))
            parts.append(Text("Other: enter your answer", style=to_rich_style(theme.tokens.interaction_custom_hint)))
        if mode in {"human", "approval", "secret"}:
            parts.append(Text(""))
        parts.append(Text(self._footer_hint(mode, has_options), style=to_rich_style(theme.tokens.muted_text)))
        return parts

    def render(self, *, theme: TuiTheme = DEFAULT_THEME) -> Group:
        header, options, footer = self.render_sections(theme=theme)
        return Group(*header, *options, *footer)

    def render_sections(self, *, theme: TuiTheme = DEFAULT_THEME) -> tuple[list[Any], list[Any], list[Any]]:
        mode = self.panel_mode
        title_style, selected_style = self._theme_styles(mode, theme=theme)
        options = self._render_options(mode, selected_style, theme=theme)
        has_options = bool(options)
        return (
            self._render_header(mode, title_style, has_options, theme=theme),
            options,
            self._render_footer(mode, has_options, theme=theme),
        )
