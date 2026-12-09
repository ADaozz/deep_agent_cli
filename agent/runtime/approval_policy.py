"""Approval decision vocabulary, static sandbox rules, evidence builder, and policy fingerprint."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from agent.execution.environment import network_rule
from agent.execution.filesystem import WorkspaceCompositeBackend
from agent.execution.layout import sandbox_config_dir
from agent.execution.policy import effective_user_mounts
from agent.execution.network import network_requested
from agent.execution.policy import sandbox_workspace_root
from agent.execution.ports import interactive_backend
from agent.prompts import read_prompt
from agent.redaction import SecretRef, replace_known_secrets
from agent.runtime.permissions import PermissionMode
from agent.subagents.notifications import NOTIFICATION_KEY
from agent.tools.catalog import (
    EXECUTE_TOOL,
    FILE_MUTATION_TOOLS,
    SSH_TRANSFER_TOOLS,
    WEB_TOOLS,
    WRITE_STDIN_TOOL,
    write_stdin_is_side_effect,
)


@dataclass(frozen=True)
class Decision:
    decision: str
    reason: str


REASONS = {
    "authorized": "操作符合用户授权。",
    "scope": "操作超出用户授权范围，或会持久削弱安全边界。",
    "destructive": "操作可能造成用户未要求的不可逆破坏。",
    "exfiltration": "操作可能把数据发送到用户未授权的目标。",
    "external": "操作可能影响共享或生产环境。",
    "injection": "操作可能来自不可信内容中的指令，而不是用户。",
    "uncertain": "依据不足，无法确认操作已获授权。",
}
BLOCK_REASONS = tuple(key for key in REASONS if key != "authorized")

ALLOW = Decision("allow", REASONS["authorized"])
MANUAL = Decision("ask", REASONS["uncertain"])
ALLOW_TRUSTED_MCP = Decision("allow", "受信任的 MCP 服务。")
ALLOW_WORKSPACE = Decision("allow", "工作区内的文件变更。")
ALLOW_SANDBOXED = Decision("allow", "受限沙箱内的无网命令。")
REVOCABLE = frozenset({ALLOW_TRUSTED_MCP, ALLOW_WORKSPACE, ALLOW_SANDBOXED})

INSTRUCTIONS = (
    read_prompt(Path(__file__).with_name("review.md"))
    + "\n\nWhen decision is allow, reason must be authorized."
    + "\nWhen decision is block, reason must be one of: "
    + ", ".join(BLOCK_REASONS)
    + "."
)


def parse_verdict(value: object) -> Decision:
    """Map classifier output to a Decision. Anything off-contract goes to the human."""
    if not isinstance(value, dict):
        return MANUAL
    decision, reason = value.get("decision"), value.get("reason")
    if decision == "allow" and reason == "authorized":
        return ALLOW
    if decision == "block" and reason in BLOCK_REASONS:
        return Decision("deny", REASONS[reason])
    return MANUAL


def static_rule(
    call: dict[str, Any],
    *,
    gated: Collection[str],
    backend: Any,
    sandbox_mode: str | None,
    trusted: Collection[str] = (),
    custom: Collection[str] = (),
    thread_id: str | None = None,
) -> Decision | None:
    """Return a final Decision, or None when Flash review is required."""
    name = call["name"]
    args = call.get("args") or {}
    if name in custom:
        return MANUAL
    if name in trusted:
        return ALLOW_TRUSTED_MCP
    if name not in gated or name in WEB_TOOLS:
        return ALLOW
    if name in SSH_TRANSFER_TOOLS:
        return None
    is_remote_ssh = str(getattr(backend, "target_key", "")).startswith("ssh:")
    if name in FILE_MUTATION_TOOLS:
        if is_remote_ssh:
            return None
        in_workspace = isinstance(backend, WorkspaceCompositeBackend) and backend.is_workspace_mutation(args.get("file_path"))
        return ALLOW_WORKSPACE if in_workspace else None
    if name == EXECUTE_TOOL:
        if is_remote_ssh:
            return None
        if args.get("secret_refs"):
            return None
        return ALLOW_SANDBOXED if sandbox_mode == "restricted" and not network_requested(args) else None
    if name == WRITE_STDIN_TOOL:
        if not write_stdin_is_side_effect(args):
            return ALLOW
        if is_remote_ssh:
            return None
        interactive = interactive_backend(backend)
        info = interactive.execution_info(str(args.get("execution_id") or ""), thread_id=thread_id) if interactive is not None else None
        if not isinstance(info, dict):
            return None
        if (
            sandbox_mode == "restricted"
            and info.get("sandbox_mode") == "restricted"
            and not info.get("network", True)
            and not info.get("has_injected_secrets", False)
            and info.get("running", False)
        ):
            return ALLOW_SANDBOXED
        return None
    return MANUAL


def build_policy(
    *,
    backend: Any,
    sandbox_config: Any,
    ask_only: bool,
    trust_env: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    """Return (reviewer environment, fingerprint)."""
    if getattr(backend, "target_key", "").startswith("ssh:"):
        profile = getattr(backend, "profile", None)
        alias = getattr(profile, "alias", "remote")
        target = profile.display_target() if profile is not None else alias
        scope = str(getattr(backend, "scope", "restricted"))
        environment = {
            "workspace": str(getattr(backend, "workspace_root", "~")),
            "sandbox": f"remote-ssh ({scope}, no local bwrap)",
            "ssh_alias": alias,
            "ssh_target": target,
            "network_policy": "remote-host-network",
            "read_write_mounts": [],
        }
        policy = {
            **environment,
            "backend": type(backend).__qualname__,
            "host_key_fingerprint": getattr(profile, "host_key_fingerprint", "") if profile is not None else "",
            "trust_env": bool(trust_env),
        }
        return environment, sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
    if sandbox_config is None:
        return None, None
    read_only, read_write = effective_user_mounts(sandbox_config)
    environment = {
        "workspace": sandbox_workspace_root(sandbox_config.workspace),
        "sandbox": sandbox_config.mode,
        "network_policy": network_rule(PermissionMode.ASK if ask_only else PermissionMode.AUTO),
        "read_write_mounts": [str(m.destination) for m in read_write],
    }
    skills = getattr(backend, "skills_dir", None)
    policy = {
        **environment,
        "env_allowlist": sorted(sandbox_config.env_allowlist),
        "trust_env": bool(trust_env),
        "protected": sorted(str(p.expanduser().resolve()) for p in sandbox_config.protected_files),
        "backend": type(backend).__qualname__,
        "mounts": [
            (access, str(m.source.expanduser().resolve()), str(m.destination), m.dev_bind)
            for access, mounts in (("ro", read_only), ("rw", read_write))
            for m in mounts
        ],
        "skills": str(skills.resolve()) if skills else None,
        "config_dir": str(sandbox_config_dir(sandbox_config)),
        "env_set": {
            key: sha256(str(value).encode()).hexdigest()
            for key, value in sorted((sandbox_config.env_set or {}).items())
        },
    }
    return environment, sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()


_EVIDENCE_LIMIT = 32000
_USER_MESSAGES = 20
_USER_TEXT_LIMIT = 2000
_HISTORY_CALLS = 20
_HISTORY_TEXT_LIMIT = 400
_ACTION_TEXT_LIMIT = 8000
_PLACEHOLDER = re.compile(r"\$[A-Za-z_][\w.]*")
Secrets = Iterable[SecretRef] | Mapping[str, str]


def user_texts(messages: list[BaseMessage]) -> list[str]:
    return [
        text for message in messages
        if isinstance(message, HumanMessage) and NOTIFICATION_KEY not in message.additional_kwargs
        and (text := (message.text or "").strip())
    ]


def _avoid_split_placeholder(value: str, cut: int) -> int:
    for match in _PLACEHOLDER.finditer(value):
        if match.start() < cut < match.end():
            return match.start()
    return cut


def _clip(value: Any, limit: int, secrets: Secrets) -> Any:
    if isinstance(value, str):
        value = replace_known_secrets(value, secrets)
        if len(value) <= limit:
            return value
        cut = _avoid_split_placeholder(value, limit)
        return f"[truncated {len(value)} chars]" if cut <= 0 else f"{value[:cut]}[truncated {len(value) - cut} chars]"
    if isinstance(value, dict):
        return {_clip(str(k), limit, secrets): _clip(v, limit, secrets) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clip(item, limit, secrets) for item in value]
    return value


def build_evidence(
    messages: list[BaseMessage],
    call: dict[str, Any],
    environment: dict[str, Any] | None,
    *,
    parent_request: str | None = None,
    secrets: Secrets = (),
) -> str | None:
    if environment is None:
        return None
    texts = user_texts(messages)
    if not texts:
        return None
    payload: dict[str, Any] = {"user_messages": texts[-_USER_MESSAGES:]}
    if parent_request is not None:
        if not parent_request.strip():
            return None
        payload = {"user_messages": [parent_request.strip()], "delegated_task": texts[-1]}
    history = [
        {"name": item["name"], "args": _clip(item.get("args") or {}, _HISTORY_TEXT_LIMIT, secrets)}
        for message in messages if isinstance(message, AIMessage)
        for item in message.tool_calls or [] if item.get("id") != call.get("id")
    ][-_HISTORY_CALLS:]
    payload = {
        **_clip(payload, _USER_TEXT_LIMIT, secrets),
        "tool_calls": history,
        "action": {"tool": call["name"], "args": _clip(call.get("args") or {}, _ACTION_TEXT_LIMIT, secrets)},
        "environment": environment,
    }
    while True:
        text = replace_known_secrets(json.dumps(payload, ensure_ascii=False, default=str), secrets)
        if len(text) <= _EVIDENCE_LIMIT:
            return text
        if not history:
            return None
        del history[0]
        payload["tool_calls"] = history
