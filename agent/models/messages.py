"""O(N) streaming message/think parser and LangChain token delta callback."""

from __future__ import annotations

from collections.abc import Callable
from time import monotonic
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessageChunk, BaseMessage

from agent.runtime.metrics import GenerationTiming, normalize_usage

_SKILLS_ROOT = "/skills"
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"

DeltaHandler = Callable[[str, str], None]


def message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    text = getattr(message, "text", None)
    return text if isinstance(text, str) else ""


def _without_partial_tag(text: str) -> str:
    marker = text.rfind("<")
    if marker >= 0:
        tail = text[marker:].lower()
        if _THINK_OPEN.startswith(tail) or _THINK_CLOSE.startswith(tail):
            return text[:marker]
    return text


def _find_outside_code(lower: str, needle: str, start: int) -> int:
    """Find ``needle`` starting at ``start`` while skipping Markdown fenced and inline code."""
    n = len(lower)
    i = start
    in_fence = False
    in_inline = False
    while i < n:
        if lower.startswith("```", i):
            in_fence = not in_fence
            i += 3
            continue
        if not in_fence and lower[i] == "`":
            in_inline = not in_inline
            i += 1
            continue
        if not in_fence and not in_inline and lower.startswith(needle, i):
            return i
        i += 1
    return -1


def _split_think(text: str, *, streaming: bool = False) -> tuple[str, str]:
    """Split think tags into ``(visible, reasoning)`` while respecting Markdown code spans."""
    if not text or "<" not in text:
        return text, ""
    lower = text.lower()
    if "<think>" not in lower and "</think>" not in lower:
        return (_without_partial_tag(text) if streaming else text), ""

    visible: list[str] = []
    reasoning: list[str] = []
    cursor = 0

    # Support prompt-prefilled `<think>` where model emits `reasoning...</think>answer`.
    first_open = _find_outside_code(lower, _THINK_OPEN, 0)
    first_close = _find_outside_code(lower, _THINK_CLOSE, 0)
    if first_close >= 0 and (first_open < 0 or first_close < first_open):
        reasoning.append(text[:first_close])
        cursor = first_close + len(_THINK_CLOSE)

    while (start := _find_outside_code(lower, _THINK_OPEN, cursor)) >= 0:
        visible.append(text[cursor:start])
        end = _find_outside_code(lower, _THINK_CLOSE, start + len(_THINK_OPEN))
        if end < 0:
            rem = text[start + len(_THINK_OPEN) :]
            reasoning.append(_without_partial_tag(rem) if streaming else rem)
            return "".join(visible), "".join(reasoning)
        reasoning.append(text[start + len(_THINK_OPEN) : end])
        cursor = end + len(_THINK_CLOSE)

    tail = text[cursor:]
    visible.append(_without_partial_tag(tail) if streaming else tail)
    return "".join(visible), "".join(reasoning)


def _extract_explicit_reasoning(message: BaseMessage) -> str:
    extra = getattr(message, "additional_kwargs", None) or {}
    for key in ("reasoning_content", "reasoning", "thinking", "reasoning_summary"):
        value = extra.get(key)
        if isinstance(value, str) and value:
            return value
    meta = getattr(message, "response_metadata", None) or {}
    for key in ("reasoning_content", "reasoning", "thinking"):
        value = meta.get(key)
        if isinstance(value, str) and value:
            return value
    content = message.content
    parts: list[str] = []
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        if str(block.get("type") or "") not in {"reasoning", "thinking"}:
            continue
        summary = block.get("summary")
        if isinstance(summary, list):
            for item in summary:
                if isinstance(item, dict):
                    parts.append(str(item.get("text") or ""))
                elif item:
                    parts.append(str(item))
        parts.append(str(block.get("text") or block.get("reasoning") or block.get("reasoning_content") or ""))
    return "".join(parts)


def reasoning_text(message: BaseMessage) -> str:
    explicit = _extract_explicit_reasoning(message)
    if explicit:
        return explicit
    return _split_think(message_text(message), streaming=False)[1]


def visible_text(message: BaseMessage) -> str:
    return _split_think(message_text(message), streaming=False)[0]


def final_answer(messages: Any) -> str:
    """Text of the latest assistant message that is not still calling tools."""
    from langchain_core.messages import AIMessage

    for message in reversed(list(messages or [])):
        if isinstance(message, AIMessage) and not message.tool_calls:
            return visible_text(message) or message_text(message)
    return ""


def _chunk_message(chunk: Any) -> BaseMessage | None:
    if chunk is None:
        return None
    if isinstance(chunk, BaseMessage):
        return chunk
    message = getattr(chunk, "message", None)
    return message if isinstance(message, BaseMessage) else None


def requested_tool_names(message: BaseMessage | None) -> list[str]:
    """Tool names one model response asked for, without reads of skill files."""
    names: list[str] = []
    for call in getattr(message, "tool_calls", None) or ():
        name = call.get("name") if isinstance(call, dict) else None
        if not isinstance(name, str) or not name:
            continue
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        path = str(args.get("file_path") or args.get("path") or "")
        if name == "read" and (path == _SKILLS_ROOT or path.startswith(f"{_SKILLS_ROOT}/")):
            continue
        names.append(name)
    return names


class _IncrementalThinkSplitter:
    """O(len(delta)) streaming splitter for `<think>...</think>` avoiding O(N^2) rescans."""

    __slots__ = ("_in_think", "_in_fence", "_in_inline", "_pending", "_vis", "_rea", "_vis_len", "_rea_len")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._in_think = False
        self._in_fence = False
        self._in_inline = False
        self._pending = ""
        self._vis: list[str] = []
        self._rea: list[str] = []
        self._vis_len = 0
        self._rea_len = 0

    def feed(self, delta: str) -> tuple[bool, bool]:
        """Consume ``delta`` in O(len(delta)); return ``(visible_changed, reasoning_changed)``."""
        if not delta:
            return False, False
        data = self._pending + delta
        self._pending = ""
        vis_before = self._vis_len
        rea_before = self._rea_len

        # Fast path: no tag trigger or backticks anywhere in delta when outside code/tags.
        if "<" not in data and "`" not in data:
            if self._in_think:
                self._rea.append(data)
                self._rea_len += len(data)
            else:
                self._vis.append(data)
                self._vis_len += len(data)
            return self._vis_len != vis_before, self._rea_len != rea_before

        lower = data.lower()
        n = len(data)
        i = 0
        out_start = 0

        def flush_slice(end: int) -> None:
            nonlocal out_start
            if end > out_start:
                seg = data[out_start:end]
                if self._in_think:
                    self._rea.append(seg)
                    self._rea_len += len(seg)
                else:
                    self._vis.append(seg)
                    self._vis_len += len(seg)
            out_start = end

        while i < n:
            ch = data[i]
            if ch == "`":
                # Keep trailing 1-2 backticks if they could complete a ``` fence on next chunk.
                if i + 3 > n and data[i:] in ("`", "``"):
                    flush_slice(i)
                    self._pending = data[i:]
                    out_start = n
                    break
                if data.startswith("```", i):
                    self._in_fence = not self._in_fence
                    i += 3
                    continue
                if not self._in_fence:
                    self._in_inline = not self._in_inline
                i += 1
                continue
            if ch == "<" and not self._in_fence and not self._in_inline:
                rem = lower[i:]
                if not self._in_think:
                    if rem.startswith(_THINK_OPEN):
                        flush_slice(i)
                        self._in_think = True
                        i += len(_THINK_OPEN)
                        out_start = i
                        continue
                    if rem.startswith(_THINK_CLOSE) and self._rea_len == 0 and self._vis_len > 0:
                        # Orphan leading </think> from prompt-prefilled <think>: promote prefix to reasoning.
                        flush_slice(i)
                        self._rea.extend(self._vis)
                        self._rea_len += self._vis_len
                        self._vis.clear()
                        self._vis_len = 0
                        i += len(_THINK_CLOSE)
                        out_start = i
                        continue
                    if len(rem) < len(_THINK_CLOSE) and (
                        _THINK_OPEN.startswith(rem) or _THINK_CLOSE.startswith(rem)
                    ):
                        flush_slice(i)
                        self._pending = data[i:]
                        out_start = n
                        break
                else:
                    if rem.startswith(_THINK_CLOSE):
                        flush_slice(i)
                        self._in_think = False
                        i += len(_THINK_CLOSE)
                        out_start = i
                        continue
                    if len(rem) < len(_THINK_CLOSE) and _THINK_CLOSE.startswith(rem):
                        flush_slice(i)
                        self._pending = data[i:]
                        out_start = n
                        break
            i += 1
        flush_slice(n)
        return self._vis_len != vis_before, self._rea_len != rea_before

    def flush(self) -> tuple[bool, bool]:
        if not self._pending:
            return False, False
        rem = self._pending
        self._pending = ""
        if self._in_think:
            self._rea.append(rem)
            self._rea_len += len(rem)
            return False, True
        self._vis.append(rem)
        self._vis_len += len(rem)
        return True, False

    def visible_text(self) -> str:
        vis = self._vis
        n = len(vis)
        if n == 0:
            return ""
        if n == 1:
            return vis[0]
        joined = "".join(vis)
        vis[:] = [joined]
        return joined

    def reasoning_text(self) -> str:
        rea = self._rea
        n = len(rea)
        if n == 0:
            return ""
        if n == 1:
            return rea[0]
        joined = "".join(rea)
        rea[:] = [joined]
        return joined


class StreamDeltaCallback(BaseCallbackHandler):
    """LangChain token callback → on_delta("reasoning"|"assistant", cumulative_text) in O(N) total time."""

    def __init__(
        self,
        on_delta: DeltaHandler,
        *,
        on_reasoning: Callable[[str], None] | None = None,
        on_assistant: Callable[[str], None] | None = None,
        on_start: Callable[[], None] | None = None,
        on_end: Callable[[str, str], None] | None = None,
        on_compaction: Callable[[bool], None] | None = None,
        on_usage: Callable[[dict[str, int]], None] | None = None,
        on_metrics: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        super().__init__()
        self._on_delta = on_delta
        self._on_reasoning = on_reasoning
        self._on_assistant = on_assistant
        self._on_start = on_start
        self._on_end = on_end
        self._on_usage = on_usage
        self._on_metrics = on_metrics
        self._timing: GenerationTiming | None = None
        self._on_compaction = on_compaction
        self._summary_runs: set[Any] = set()
        self._splitter = _IncrementalThinkSplitter()
        self._explicit_reasoning_by_key: dict[str, list[str]] = {}
        self._explicit_reasoning_blocks: list[str] = []
        self._assistant = ""
        self._reasoning = ""
        self._latest_usage: dict[str, Any] | None = None
        self._tool_call_names: list[dict[str, Any]] = []

    def _reset_buffers(self) -> None:
        self._splitter.reset()
        self._explicit_reasoning_by_key.clear()
        self._explicit_reasoning_blocks.clear()
        self._assistant = ""
        self._reasoning = ""
        self._latest_usage = None
        self._tool_call_names.clear()

    def _accumulate_explicit_reasoning(self, message: AIMessageChunk) -> bool:
        changed = False
        extra = message.additional_kwargs or {}
        for key in ("reasoning_content", "reasoning", "thinking", "reasoning_summary"):
            val = extra.get(key)
            if isinstance(val, str) and val:
                self._explicit_reasoning_by_key.setdefault(key, []).append(val)
                changed = True
        meta = message.response_metadata or {}
        for key in ("reasoning_content", "reasoning", "thinking"):
            val = meta.get(key)
            if isinstance(val, str) and val:
                self._explicit_reasoning_by_key.setdefault(f"meta:{key}", []).append(val)
                changed = True
        if isinstance(message.content, list):
            for block in message.content:
                if not isinstance(block, dict):
                    continue
                if str(block.get("type") or "") not in {"reasoning", "thinking"}:
                    continue
                summary = block.get("summary")
                if isinstance(summary, list):
                    for item in summary:
                        text = str(item.get("text") or "") if isinstance(item, dict) else (str(item) if item else "")
                        if text:
                            self._explicit_reasoning_blocks.append(text)
                            changed = True
                body = str(block.get("text") or block.get("reasoning") or block.get("reasoning_content") or "")
                if body:
                    self._explicit_reasoning_blocks.append(body)
                    changed = True
        return changed

    def _current_explicit_reasoning(self) -> str:
        for key in ("reasoning_content", "reasoning", "thinking", "reasoning_summary"):
            parts = self._explicit_reasoning_by_key.get(key)
            if parts:
                return "".join(parts)
        for key in ("meta:reasoning_content", "meta:reasoning", "meta:thinking"):
            parts = self._explicit_reasoning_by_key.get(key)
            if parts:
                return "".join(parts)
        if self._explicit_reasoning_blocks:
            return "".join(self._explicit_reasoning_blocks)
        return ""

    def _merge_usage(self, usage: dict[str, Any]) -> dict[str, int]:
        """Avoid double-counting cumulative usage chunks while keeping nested token details."""
        if not isinstance(usage, dict) or not usage:
            return normalize_usage(self._latest_usage or {})
        merged: dict[str, Any] = dict(self._latest_usage or {})
        for k, v in usage.items():
            if type(v) is int and v >= 0:
                if v > 0 or k not in merged:
                    merged[k] = max(merged.get(k, 0) if type(merged.get(k)) is int else 0, v)
            elif isinstance(v, dict):
                prev = merged.get(k)
                nested = dict(prev) if isinstance(prev, dict) else {}
                for nk, nv in v.items():
                    if type(nv) is int and nv >= 0:
                        if nv > 0 or nk not in nested:
                            nested[nk] = max(nested.get(nk, 0) if type(nested.get(nk)) is int else 0, nv)
                    elif nv is not None:
                        nested[nk] = nv
                if nested:
                    merged[k] = nested
        self._latest_usage = merged
        return normalize_usage(merged)

    def on_llm_start(self, *args: Any, **kwargs: Any) -> None:
        if (kwargs.get("metadata") or {}).get("lc_source") == "summarization":
            self._summary_runs.add(kwargs.get("run_id"))
            if self._on_compaction:
                self._on_compaction(True)
            return
        invocation = kwargs.get("invocation_params") or {}
        metadata = kwargs.get("metadata") or {}
        self._timing = GenerationTiming(
            monotonic(), str(invocation.get("model") or metadata.get("ls_model_name") or "unknown"),
            str(invocation.get("reasoning_effort") or (invocation.get("reasoning") or {}).get("effort") or "default"),
        )
        self._reset_buffers()
        if self._on_usage:
            self._on_usage({})
        if self._on_start:
            self._on_start()

    def on_llm_new_token(self, token: str, *, chunk: Any = None, **kwargs: Any) -> None:
        if kwargs.get("run_id") in self._summary_runs:
            return
        message = _chunk_message(chunk)
        explicit_changed = False
        if isinstance(message, AIMessageChunk):
            if isinstance(message.usage_metadata, dict):
                merged_usage = self._merge_usage(message.usage_metadata)
                if self._on_usage:
                    self._on_usage(merged_usage)
            if message.tool_call_chunks:
                for item in message.tool_call_chunks:
                    if isinstance(item, dict) and item.get("name"):
                        self._tool_call_names.append({"name": item["name"], "args": {}})
            explicit_changed = self._accumulate_explicit_reasoning(message)
            text_delta = message_text(message)
        else:
            text_delta = token

        vis_changed, think_changed = self._splitter.feed(text_delta)
        reasoning_changed = explicit_changed or think_changed

        visible = self._splitter.visible_text() if vis_changed else self._assistant
        if reasoning_changed:
            explicit = self._current_explicit_reasoning()
            reasoning = explicit if explicit else self._splitter.reasoning_text()
        else:
            reasoning = self._reasoning

        if self._timing is not None:
            tool_output = isinstance(message, AIMessageChunk) and any(
                item.get("args") or item.get("name") for item in message.tool_call_chunks
            )
            if bool(reasoning) and reasoning != self._reasoning and isinstance(message, AIMessageChunk):
                kind = message.response_metadata.get("deep_agent_reasoning_kind") or {}
                if not kind:
                    from agent.models.client import _STREAM_STATUS
                    status = _STREAM_STATUS.get()
                    if status is not None and status.reasoning_kind is not None:
                        kind = {status.reasoning_kind: True}
                summary = any(isinstance(block, dict) and block.get("summary") for block in (
                    message.content if isinstance(message.content, list) else []
                ))
                uses_summary = bool(self._explicit_reasoning_by_key.get("reasoning_summary")) and not any(
                    self._explicit_reasoning_by_key.get(k) for k in ("reasoning_content", "reasoning", "thinking")
                )
                if uses_summary or kind.get("summary") or (summary and not kind.get("full")):
                    self._timing.summarized_reasoning = True
            self._timing.mark(
                monotonic(),
                reasoning=bool(reasoning) and reasoning != self._reasoning,
                answer=(bool(visible) and visible != self._assistant) or bool(tool_output),
            )
        if reasoning != self._reasoning:
            self._reasoning = reasoning
            self._on_delta("reasoning", reasoning)
            if self._on_reasoning:
                self._on_reasoning(reasoning)
        if visible != self._assistant:
            self._assistant = visible
            self._on_delta("assistant", visible)
            if self._on_assistant:
                self._on_assistant(visible)

    def on_retry(self, retry_state: Any, **kwargs: Any) -> None:
        from agent.models.stream_lifecycle import ModelStreamInterrupted
        if (retry_state.outcome is None
                or not isinstance(retry_state.outcome.exception(), ModelStreamInterrupted)
                or kwargs.get("run_id") in self._summary_runs):
            return
        if self._timing is not None:
            self._timing = GenerationTiming(self._timing.started, self._timing.model, self._timing.reasoning_effort)
        self._reset_buffers()
        self._on_delta("assistant", "")
        self._on_delta("reasoning", "")
        if self._on_assistant:
            self._on_assistant("")
        if self._on_reasoning:
            self._on_reasoning("")
        if self._on_usage:
            self._on_usage({})

    def on_llm_end(self, *args: Any, **kwargs: Any) -> None:
        if self._finish_summary(kwargs.get("run_id")):
            return
        vis_flushed, rea_flushed = self._splitter.flush()
        if rea_flushed and not self._current_explicit_reasoning():
            self._reasoning = self._splitter.reasoning_text()
            self._on_delta("reasoning", self._reasoning)
            if self._on_reasoning:
                self._on_reasoning(self._reasoning)
        if vis_flushed:
            self._assistant = self._splitter.visible_text()
            self._on_delta("assistant", self._assistant)
            if self._on_assistant:
                self._on_assistant(self._assistant)
        final: BaseMessage | None = None
        if args:
            generations = getattr(args[0], "generations", [])
            if generations and generations[0]:
                generated = getattr(generations[0][0], "message", None)
                if isinstance(generated, BaseMessage):
                    final = generated
        usage = self._latest_usage
        if not isinstance(usage, dict) and final is not None:
            usage = getattr(final, "usage_metadata", None)
        if self._on_metrics and self._timing is not None:
            metrics = self._timing.snapshot(usage)
            if final is not None:
                metrics["tool_calls"] = requested_tool_names(final)
            else:
                metrics["tool_calls"] = [item["name"] for item in self._tool_call_names if item.get("name")]
            self._on_metrics(metrics)
        self._timing = None
        if self._on_end:
            self._on_end(self._assistant, self._reasoning)
        self._reset_buffers()

    def on_llm_error(self, *args: Any, **kwargs: Any) -> None:
        if self._finish_summary(kwargs.get("run_id")):
            return
        self._timing = None

    def _finish_summary(self, run_id: Any) -> bool:
        if run_id not in self._summary_runs:
            return False
        self._summary_runs.remove(run_id)
        if self._on_compaction and not self._summary_runs:
            self._on_compaction(False)
        return True


def merge_stream_callbacks(config: dict[str, Any], callback: BaseCallbackHandler) -> dict[str, Any]:
    merged = dict(config)
    existing = merged.get("callbacks")
    if isinstance(existing, list):
        merged["callbacks"] = [*existing, callback]
    elif existing:
        merged["callbacks"] = [existing, callback]
    else:
        merged["callbacks"] = [callback]
    return merged
