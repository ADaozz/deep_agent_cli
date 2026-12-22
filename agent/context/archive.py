"""Conversation history archival, media offloading, and oversized tool-result offloading."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
import re
from typing import Any
import uuid

from deepagents.backends import CompositeBackend, StateBackend
from deepagents.backends.protocol import BackendProtocol
from deepagents.backends.utils import sanitize_tool_call_id
from deepagents.middleware.summarization import SummarizationMiddleware as _UpstreamSummarizationMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.runnables.config import var_child_runnable_config
from langgraph._internal._constants import CONFIG_KEY_READ, CONFIG_KEY_SEND

from agent.context.budget import extract_message_text
from agent.context.policies.observation_masking import (
    head_tail_excerpt,
    strip_media_blocks,
    tool_media_size,
)

_MIN_HEAD_CHARS = 120
_SAFE_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def backend_artifacts_root(backend: BackendProtocol) -> str:
    if isinstance(backend, CompositeBackend):
        return backend.artifacts_root.rstrip("/")
    custom = getattr(backend, "artifacts_root", None)
    if isinstance(custom, str) and custom.strip():
        return custom.rstrip("/")
    ws = getattr(backend, "workspace_root", None)
    if isinstance(ws, str) and ws.strip() and not isinstance(backend, StateBackend):
        return f"{ws.rstrip('/')}/.deepagents"
    return ""


def uses_state_backend(backend: BackendProtocol, path: str) -> bool:
    if isinstance(backend, StateBackend):
        return True
    if isinstance(backend, CompositeBackend):
        try:
            target, _ = backend._get_backend_and_key(path)
            return isinstance(target, StateBackend)
        except Exception:  # noqa: BLE001
            return isinstance(backend.default, StateBackend)
    return False


@contextmanager
def state_backend_context(initial_files: Mapping[str, Any] | None):
    """Provide temporary LangGraph READ/SEND config when archiving to StateBackend natively."""
    current = var_child_runnable_config.get()
    if isinstance(current, Mapping) and CONFIG_KEY_READ in (current.get("configurable") or {}):
        yield {}
        return
    working: dict[str, Any] = dict(initial_files or {})
    recorded: dict[str, Any] = {}

    def _read(key: str, fresh: bool = True) -> Any:
        del fresh
        return dict(working) if key == "files" else None

    def _send(writes: Sequence[tuple[str, Any]]) -> None:
        for channel, payload in writes:
            if channel == "files" and isinstance(payload, Mapping):
                for path, val in payload.items():
                    recorded[path] = val
                    if val is None:
                        working.pop(path, None)
                    else:
                        working[path] = val

    base = dict(current) if isinstance(current, Mapping) else {}
    configurable = {**(base.get("configurable") or {}), CONFIG_KEY_READ: _read, CONFIG_KEY_SEND: _send}
    token = var_child_runnable_config.set({**base, "configurable": configurable})
    try:
        yield recorded
    finally:
        var_child_runnable_config.reset(token)


class ContextArchive:
    """Persist evicted history, inline media, and oversized tool outputs to the active backend."""

    def __init__(self, *, model: BaseChatModel, backend: BackendProtocol) -> None:
        self.backend = backend
        root = backend_artifacts_root(backend)
        self.history_path_prefix = f"{root}/conversation_history"
        self.large_tool_results_prefix = f"{root}/large_tool_results"
        self.media_prefix = f"{self.history_path_prefix}/media"
        self._helper = _UpstreamSummarizationMiddleware(
            model=model,
            backend=backend,
            trigger=None,
            keep=("messages", 6),
            trim_tokens_to_summarize=None,
            truncate_args_settings=None,
        )
        self._helper._history_path_prefix = self.history_path_prefix
        self._helper._large_tool_results_prefix = self.large_tool_results_prefix
        self._helper._media_prefix = self.media_prefix

    def resolve_session_id(self, existing: object) -> str:
        if isinstance(existing, str):
            cleaned = existing.strip()
            if cleaned and _SAFE_SESSION_ID_RE.fullmatch(cleaned) and ".." not in cleaned:
                return cleaned
        return f"session_{uuid.uuid4().hex}"

    def history_path(self, session_id: str) -> str:
        safe = session_id.strip()
        if not safe or not _SAFE_SESSION_ID_RE.fullmatch(safe) or ".." in safe:
            safe = f"session_{uuid.uuid4().hex}"
        return f"{self.history_path_prefix}/{safe}.md"

    def offload_history(
        self,
        messages: list[AnyMessage],
        *,
        session_id: str,
        state_files: Mapping[str, Any] | None = None,
    ) -> tuple[list[AnyMessage], str | None, dict[str, Any]]:
        path = self.history_path(session_id)
        use_state = uses_state_backend(self.backend, path)
        with state_backend_context(state_files if use_state else None) as recorded:
            offloaded_msgs, _ = self._helper._offload_inline_media(self.backend, messages)
            file_path = self._helper._offload_to_backend(self.backend, offloaded_msgs, session_id)
            return offloaded_msgs, file_path, dict(recorded)

    async def aoffload_history(
        self,
        messages: list[AnyMessage],
        *,
        session_id: str,
        state_files: Mapping[str, Any] | None = None,
    ) -> tuple[list[AnyMessage], str | None, dict[str, Any]]:
        path = self.history_path(session_id)
        use_state = uses_state_backend(self.backend, path)
        with state_backend_context(state_files if use_state else None) as recorded:
            offloaded_msgs, _ = await self._helper._aoffload_inline_media(self.backend, messages)
            file_path = await self._helper._aoffload_to_backend(self.backend, offloaded_msgs, session_id)
            return offloaded_msgs, file_path, dict(recorded)

    def clip_overflow_tail(
        self,
        messages: Sequence[AnyMessage],
        *,
        max_chars_per_tool: int = 4_000,
        persist_offload: bool = True,
    ) -> tuple[list[AnyMessage], list[ToolMessage]]:
        """Clip or offload oversized trailing ToolMessages (recognizing both `read` and `read_file`)."""
        found = _find_tail_tool_batch(messages)
        if found is None:
            return list(messages), []
        start, tail = found
        call_index = _build_call_index(messages)
        new_tail: list[ToolMessage] = []
        replacements: list[ToolMessage] = []
        changed = False

        for msg in tail:
            name, args = call_index.get(str(msg.tool_call_id or ""), (str(msg.name or ""), {}))
            text = extract_message_text(msg)
            has_media = tool_media_size(msg) > 0
            if len(text) <= max_chars_per_tool and not has_media:
                new_tail.append(msg)
                continue
            if name in {"read", "read_file"} and isinstance(path := args.get("file_path"), str) and path:
                clipped = _clip_read_tail_message(msg, path, max_chars_per_tool)
            else:
                clipped = _offload_or_clip_generic_tail(
                    msg,
                    self.backend,
                    large_tool_results_prefix=self.large_tool_results_prefix,
                    max_chars=max_chars_per_tool,
                    persist_offload=persist_offload,
                )
            if clipped.content != msg.content:
                changed = True
                new_tail.append(clipped)
                # Only persist replacements when msg already has a stable ID; minting a
                # new UUID for id=None causes LangGraph's add_messages reducer to append duplicates.
                if persist_offload and msg.id is not None:
                    replacements.append(clipped)
            else:
                new_tail.append(msg)

        if not changed:
            return list(messages), []
        return [*messages[:start], *new_tail], replacements

    async def aclip_overflow_tail(
        self,
        messages: Sequence[AnyMessage],
        *,
        max_chars_per_tool: int = 4_000,
        persist_offload: bool = True,
    ) -> tuple[list[AnyMessage], list[ToolMessage]]:
        return await asyncio.to_thread(
            self.clip_overflow_tail,
            messages,
            max_chars_per_tool=max_chars_per_tool,
            persist_offload=persist_offload,
        )


def _find_tail_tool_batch(messages: Sequence[AnyMessage]) -> tuple[int, list[ToolMessage]] | None:
    if not messages or not isinstance(messages[-1], ToolMessage):
        return None
    i = len(messages) - 1
    while i >= 0 and isinstance(messages[i], ToolMessage):
        i -= 1
    start = i + 1
    return start, [m for m in messages[start:] if isinstance(m, ToolMessage)]


def _build_call_index(messages: Sequence[AnyMessage]) -> dict[str, tuple[str, Mapping[str, Any]]]:
    index: dict[str, tuple[str, Mapping[str, Any]]] = {}
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                cid = str(call.get("id") or "")
                if cid:
                    args = call.get("args") if isinstance(call.get("args"), Mapping) else {}
                    index[cid] = (str(call.get("name") or ""), args)
    return index


def _clip_read_tail_message(msg: ToolMessage, original_path: str, max_chars: int) -> ToolMessage:
    text = extract_message_text(msg)
    head = max(_MIN_HEAD_CHARS, min(max_chars, 4_000))
    notice = (
        f"\n\n[Output truncated due to context window limits ({len(text)} chars). "
        f"Full file is at '{original_path}'. Use read(file_path='{original_path}', offset=..., limit=...) "
        "to inspect specific ranges.]"
    )
    return msg.model_copy(update={"content": text[:head] + notice})


def _offload_or_clip_generic_tail(
    msg: ToolMessage,
    backend: BackendProtocol | None,
    *,
    large_tool_results_prefix: str,
    max_chars: int,
    persist_offload: bool,
) -> ToolMessage:
    stripped, _ = strip_media_blocks(msg)
    text = extract_message_text(stripped)
    if len(text) <= max_chars and stripped is not msg:
        return stripped
    head = max(_MIN_HEAD_CHARS, max_chars // 2)
    tail = max(_MIN_HEAD_CHARS, max_chars // 3)
    saved_path: str | None = None
    if persist_offload and backend is not None and len(text) > max_chars:
        safe_id = sanitize_tool_call_id(msg.tool_call_id or str(uuid.uuid4()))
        path = f"{large_tool_results_prefix.rstrip('/')}/{safe_id}"
        try:
            res = backend.write(path, text)
            if res is not None and not res.error:
                saved_path = path
        except Exception:  # noqa: BLE001
            saved_path = None
    if saved_path is not None:
        marker = (
            f"[... tool output truncated to fit context window ({len(text)} chars); "
            f"full output saved to '{saved_path}' — use read(file_path='{saved_path}', offset=..., limit=...) ...]"
        )
    else:
        marker = f"[... tool output truncated to fit context window ({len(text)} chars); 原始会话记录仍保存在当前会话中 ...]"
    clipped = head_tail_excerpt(text, head_chars=head, tail_chars=tail, marker=marker)
    return stripped.model_copy(update={"content": clipped})


__all__ = [
    "ContextArchive",
    "backend_artifacts_root",
    "state_backend_context",
    "uses_state_backend",
]
