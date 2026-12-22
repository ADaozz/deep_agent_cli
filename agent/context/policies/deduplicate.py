"""Forward-indexing for superseded file reads and repeated shell command executions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import posixpath
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

from agent.tools.catalog import EXECUTE_TOOL, FILE_MUTATION_TOOLS


def norm_path(raw: object) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = raw.strip().replace("\\", "/")
    norm = posixpath.normpath(cleaned)
    return norm if norm != "." else None


def norm_command(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    collapsed = " ".join(raw.split())
    return collapsed if collapsed else None


@dataclass(frozen=True)
class HistorySupersedeIndex:
    """Lookup table identifying which earlier tool results were superseded later in the session."""

    call_index: dict[str, tuple[str, Mapping[str, Any]]]
    latest_mutation: dict[str, int]
    latest_read: dict[tuple[str, int | None, int | None], int]
    latest_read_full: dict[str, int]
    latest_exec_cmd: dict[str, int]

    def call_for(self, msg: ToolMessage) -> tuple[str, Mapping[str, Any]]:
        cid = str(msg.tool_call_id or "")
        name, args = self.call_index.get(cid, (str(msg.name or ""), {}))
        if not name and msg.name:
            name = str(msg.name)
        return name, args

    def is_read_superseded_by_mutation(self, index: int, path: str | None) -> bool:
        return bool(path and self.latest_mutation.get(path, -1) > index)

    def is_read_superseded_by_reread(
        self,
        index: int,
        path: str | None,
        *,
        offset: int | None = None,
        limit: int | None = None,
    ) -> bool:
        if not path:
            return False
        if self.latest_read_full.get(path, -1) > index:
            return True
        return self.latest_read.get((path, offset, limit), -1) > index

    def is_duplicate_older_exec(self, index: int, cmd: str | None) -> bool:
        return bool(cmd and self.latest_exec_cmd.get(cmd, -1) > index)


def _read_slice_key(args: Mapping[str, Any]) -> tuple[int | None, int | None]:
    raw_offset = args.get("offset")
    raw_limit = args.get("limit")
    offset = raw_offset if type(raw_offset) is int else None
    limit = raw_limit if type(raw_limit) is int else None
    return offset, limit


def build_supersede_index(messages: Sequence[AnyMessage]) -> HistorySupersedeIndex:
    """Single O(N) forward scan indexing tool calls, latest file mutations/reads, and latest commands."""
    call_index: dict[str, tuple[str, Mapping[str, Any]]] = {}
    latest_mutation: dict[str, int] = {}
    latest_read: dict[tuple[str, int | None, int | None], int] = {}
    latest_read_full: dict[str, int] = {}
    latest_exec_cmd: dict[str, int] = {}

    for idx, msg in enumerate(messages):
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                cid = str(call.get("id") or "")
                name = str(call.get("name") or "")
                args = call.get("args") if isinstance(call.get("args"), Mapping) else {}
                if cid:
                    call_index[cid] = (name, args)
        elif isinstance(msg, ToolMessage):
            if msg.status == "error":
                continue
            cid = str(msg.tool_call_id or "")
            name, args = call_index.get(cid, (str(msg.name or ""), {}))
            if not name and msg.name:
                name = str(msg.name)
            if name in FILE_MUTATION_TOOLS:
                if (path := norm_path(args.get("file_path"))) is not None:
                    latest_mutation[path] = idx
            elif name in {"read", "read_file"}:
                if (path := norm_path(args.get("file_path"))) is not None:
                    offset, limit = _read_slice_key(args)
                    latest_read[(path, offset, limit)] = idx
                    if offset in (None, 0) and limit is None:
                        latest_read_full[path] = idx
            elif name == EXECUTE_TOOL:
                if (cmd := norm_command(args.get("command"))) is not None:
                    latest_exec_cmd[cmd] = idx

    return HistorySupersedeIndex(
        call_index=call_index,
        latest_mutation=latest_mutation,
        latest_read=latest_read,
        latest_read_full=latest_read_full,
        latest_exec_cmd=latest_exec_cmd,
    )


__all__ = [
    "HistorySupersedeIndex",
    "build_supersede_index",
    "norm_command",
    "norm_path",
]
