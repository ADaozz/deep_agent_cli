"""MCP connection status, tool naming rules, and private background log handler."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
import hashlib
from logging.handlers import RotatingFileHandler
import os
import re
from typing import Any


class ServerStatus(StrEnum):
    DISABLED = "disabled"
    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    AUTH_REQUIRED = "auth_required"
    ERROR = "error"


@dataclass(frozen=True)
class MCPResult:
    ok: bool
    changed: bool
    message: str
    pending: bool = False


MCP_ADD = "mcp_add"
MCP_LIST = "mcp_list"
MCP_REMOVE = "mcp_remove"
MANAGEMENT_TOOLS = frozenset({MCP_ADD, MCP_LIST, MCP_REMOVE})
EXTERNAL_PREFIX = "mcp__"

_SERVER_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,32}$")


def valid_server_name(value: str) -> bool:
    return isinstance(value, str) and "__" not in value and _SERVER_NAME.fullmatch(value) is not None


def external_tool_name(server: str, remote: str) -> str:
    if not valid_server_name(server):
        raise ValueError("invalid MCP server name")
    if not isinstance(remote, str) or not remote:
        raise ValueError("remote tool name must be a non-empty string")
    prefix = f"{EXTERNAL_PREFIX}{server}__"
    budget = 80 - len(prefix)
    if len(remote) <= budget and re.fullmatch(r"[A-Za-z0-9_-]+", remote):
        return prefix + remote
    try:
        digest = hashlib.sha256(remote.encode("utf-8")).hexdigest()[:12]
    except UnicodeError:
        raise ValueError("remote tool name is not valid UTF-8") from None
    slug = re.sub(r"[^A-Za-z0-9_-]", "_", remote)
    return prefix + slug[:budget - len(digest) - 1] + "_" + digest


def is_external_mcp_tool(name: str) -> bool:
    return name.startswith(EXTERNAL_PREFIX)


def is_managed_mcp_name(name: str) -> bool:
    """True for host MCP tools and the built-in MCP management tools."""
    return name in MANAGEMENT_TOOLS or is_external_mcp_tool(name)


def host_interrupt_on(tool_names: Iterable[str]) -> dict[str, dict[str, list[str]]]:
    """Approval rules for host MCP operations (ask mode only)."""
    from agent.runtime.permissions import host_decision_rule

    entries = {MCP_ADD: host_decision_rule(), MCP_REMOVE: host_decision_rule()}
    for name in tool_names:
        entries[name] = host_decision_rule()
    return entries


class MCPLogHandler(RotatingFileHandler):
    def _open(self) -> Any:
        fd = os.open(self.baseFilename, os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        os.fchmod(fd, 0o600)
        return os.fdopen(fd, "a", encoding=self.encoding, errors=self.errors)

    def handleError(self, record: Any) -> None:
        pass
