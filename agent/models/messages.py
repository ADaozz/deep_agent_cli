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
_EXTRA_REASONING_KEYS = ("reasoning_content", "reasoning", "thinking", "reasoning_summary")
_META_REASONING_KEYS = ("reasoning_content", "reasoning", "thinking")

DeltaHandler = Callable[[str, str], None]


def message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(b.get("text", "")) if isinstance(b, dict) and b.get("type") == "text" else (b if isinstance(b, str) else "")
            for b in content
        )
    text = getattr(message, "text", None)
    return text if isinstance(text, str) else ""


def _without_partial_tag(text: str) -> str:
    if (marker := text.rfind("<")) >= 0:
        tail = text[marker:].lower()
        if _THINK_OPEN.startswith(tail) or _THINK_CLOSE.startswith(tail):
            return text[:marker]
    return text


def _find_outside_code(lower: str, needle: str, start: int) -> int:
    n, i, in_fence, in_inline = len(lower), start, False, False
    while i < n:
        if lower.startswith("```", i):
            in_fence, i = not in_fence, i + 3
        elif not in_fence and lower[i] == "`":
            in_inline, i = not in_inline, i + 1
        elif not in_fence and not in_inline and lower.startswith(needle, i):
            return i
        else:
            i += 1
    return -1


def _split_think(text: str, *, streaming: bool = False) -> tuple[str, str]:
    if not text or "<" not in text:
        return text, ""
    lower = text.lower()
    if _THINK_OPEN not in lower and _THINK_CLOSE not in lower:
        return (_without_partial_tag(text) if streaming else text), ""
    visible, reasoning, cursor = [], [], 0
    first_open, first_close = _find_outside_code(lower, _THINK_OPEN, 0), _find_outside_code(lower, _THINK_CLOSE, 0)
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


def _reasoning_block_parts(content: Any) -> list[str]:
    if not isinstance(content, list):
        return []
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict) or str(block.get("type") or "") not in {"reasoning", "thinking"}:
            continue
        if isinstance(summary := block.get("summary"), list):
            for item in summary:
                if (txt := str(item.get("text") or "") if isinstance(item, dict) else (str(item) if item else "")):
                    parts.append(txt)
        if (body := str(block.get("text") or block.get("reasoning") or block.get("reasoning_content") or "")):
            parts.append(body)
    return parts


def _extract_explicit_reasoning(message: BaseMessage) -> str:
    extra = getattr(message, "additional_kwargs", None) or {}
    for key in _EXTRA_REASONING_KEYS:
        if isinstance(val := extra.get(key), str) and val:
            return val
    meta = getattr(message, "response_metadata", None) or {}
    for key in _META_REASONING_KEYS:
        if isinstance(val := meta.get(key), str) and val:
            return val
    return "".join(_reasoning_block_parts(message.content))


def reasoning_text(message: BaseMessage) -> str:
    return _extract_explicit_reasoning(message) or _split_think(message_text(message), streaming=False)[1]


def visible_text(message: BaseMessage) -> str:
    return _split_think(message_text(message), streaming=False)[0]


def final_answer(messages: Any) -> str:
    from langchain_core.messages import AIMessage

    for message in reversed(list(messages or [])):
        if isinstance(message, AIMessage) and not message.tool_calls:
            return visible_text(message) or message_text(message)
    return ""


def _chunk_message(chunk: Any) -> BaseMessage | None:
    if isinstance(chunk, BaseMessage):
        return chunk
    msg = getattr(chunk, "message", None)
    return msg if isinstance(msg, BaseMessage) else None


def requested_tool_names(message: BaseMessage | None) -> list[str]:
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
        self._in_think = self._in_fence = self._in_inline = False
        self._pending = ""
        self._vis: list[str] = []
        self._rea: list[str] = []
        self._vis_len = self._rea_len = 0

    def _push(self, seg: str) -> None:
        if self._in_think:
            self._rea.append(seg)
            self._rea_len += len(seg)
        else:
            self._vis.append(seg)
            self._vis_len += len(seg)

    def feed(self, delta: str) -> tuple[bool, bool]:
        if not delta:
            return False, False
        data, self._pending = self._pending + delta, ""
        vis_before, rea_before = self._vis_len, self._rea_len
        if "<" not in data and "`" not in data:
            self._push(data)
            return self._vis_len != vis_before, self._rea_len != rea_before
        lower, n, i, out_start = data.lower(), len(data), 0, 0

        def flush_slice(end: int) -> None:
            nonlocal out_start
            if end > out_start:
                self._push(data[out_start:end])
            out_start = end

        while i < n:
            ch = data[i]
            if ch == "`":
                if i + 3 > n and data[i:] in ("`", "``"):
                    flush_slice(i)
                    self._pending, out_start = data[i:], n
                    break
                if data.startswith("```", i):
                    self._in_fence, i = not self._in_fence, i + 3
                    continue
                if not self._in_fence:
                    self._in_inline = not self._in_inline
            elif ch == "<" and not self._in_fence and not self._in_inline:
                rem = lower[i:]
                if not self._in_think:
                    if rem.startswith(_THINK_OPEN):
                        flush_slice(i)
                        self._in_think, i = True, i + len(_THINK_OPEN)
                        out_start = i
                        continue
                    if rem.startswith(_THINK_CLOSE) and self._rea_len == 0 and self._vis_len > 0:
                        flush_slice(i)
                        self._rea.extend(self._vis)
                        self._rea_len += self._vis_len
                        self._vis.clear()
                        self._vis_len = 0
                        i = out_start = i + len(_THINK_CLOSE)
                        continue
                    if len(rem) < len(_THINK_CLOSE) and (_THINK_OPEN.startswith(rem) or _THINK_CLOSE.startswith(rem)):
                        flush_slice(i)
                        self._pending, out_start = data[i:], n
                        break
                else:
                    if rem.startswith(_THINK_CLOSE):
                        flush_slice(i)
                        self._in_think, i = False, i + len(_THINK_CLOSE)
                        out_start = i
                        continue
                    if len(rem) < len(_THINK_CLOSE) and _THINK_CLOSE.startswith(rem):
                        flush_slice(i)
                        self._pending, out_start = data[i:], n
                        break
            i += 1
        flush_slice(n)
        return self._vis_len != vis_before, self._rea_len != rea_before

    def flush(self) -> tuple[bool, bool]:
        if not self._pending:
            return False, False
        rem, self._pending = self._pending, ""
        self._push(rem)
        return (False, True) if self._in_think else (True, False)

    @staticmethod
    def _join_collapse(buf: list[str]) -> str:
        if not buf:
            return ""
        if len(buf) > 1:
            buf[:] = ["".join(buf)]
        return buf[0]

    def visible_text(self) -> str:
        return self._join_collapse(self._vis)

    def reasoning_text(self) -> str:
        return self._join_collapse(self._rea)


def _max_count(target: dict[str, Any], key: str, value: int) -> None:
    if value > 0 or key not in target:
        prev = target.get(key)
        target[key] = max(prev if type(prev) is int else 0, value)


def _merge_usage_dict(prev: dict[str, Any] | None, usage: dict[str, Any]) -> dict[str, Any]:
    """Avoid double-counting cumulative usage chunks while keeping nested token details."""
    merged = dict(prev or {})
    for k, v in usage.items():
        if type(v) is int and v >= 0:
            _max_count(merged, k, v)
        elif isinstance(v, dict):
            nested = dict(merged[k]) if isinstance(merged.get(k), dict) else {}
            for nk, nv in v.items():
                if type(nv) is int and nv >= 0:
                    _max_count(nested, nk, nv)
                elif nv is not None:
                    nested[nk] = nv
            if nested:
                merged[k] = nested
    return merged


class StreamDeltaCallback(BaseCallbackHandler):
    """LangChain token callback -> on_delta("reasoning"|"assistant", cumulative_text) in O(N) time."""

    def __init__(
        self, on_delta: DeltaHandler, *, on_reasoning: Callable[[str], None] | None = None,
        on_assistant: Callable[[str], None] | None = None, on_start: Callable[[], None] | None = None,
        on_end: Callable[[str, str], None] | None = None, on_compaction: Callable[[bool], None] | None = None,
        on_usage: Callable[[dict[str, int]], None] | None = None, on_metrics: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        super().__init__()
        self._on_delta, self._on_reasoning, self._on_assistant = on_delta, on_reasoning, on_assistant
        self._on_start, self._on_end, self._on_compaction = on_start, on_end, on_compaction
        self._on_usage, self._on_metrics = on_usage, on_metrics
        self._timing: GenerationTiming | None = None
        self._summary_runs: set[Any] = set()
        self._splitter = _IncrementalThinkSplitter()
        self._explicit_reasoning_by_key: dict[str, list[str]] = {}
        self._explicit_reasoning_blocks: list[str] = []
        self._assistant = self._reasoning = ""
        self._latest_usage: dict[str, Any] | None = None
        self._tool_call_names: list[dict[str, Any]] = []

    def _reset_buffers(self) -> None:
        self._splitter.reset()
        self._explicit_reasoning_by_key.clear()
        self._explicit_reasoning_blocks.clear()
        self._assistant = self._reasoning = ""
        self._latest_usage = None
        self._tool_call_names.clear()

    def _emit_reasoning(self, text: str) -> None:
        self._reasoning = text
        self._on_delta("reasoning", text)
        if self._on_reasoning:
            self._on_reasoning(text)

    def _emit_assistant(self, text: str) -> None:
        self._assistant = text
        self._on_delta("assistant", text)
        if self._on_assistant:
            self._on_assistant(text)

    def _accumulate_explicit_reasoning(self, message: AIMessageChunk) -> bool:
        changed = False
        for src, keys, prefix in (
            (message.additional_kwargs or {}, _EXTRA_REASONING_KEYS, ""),
            (message.response_metadata or {}, _META_REASONING_KEYS, "meta:"),
        ):
            for key in keys:
                if isinstance(val := src.get(key), str) and val:
                    self._explicit_reasoning_by_key.setdefault(f"{prefix}{key}", []).append(val)
                    changed = True
        if (parts := _reasoning_block_parts(message.content)):
            self._explicit_reasoning_blocks.extend(parts)
            changed = True
        return changed

    def _current_explicit_reasoning(self) -> str:
        for key in (*_EXTRA_REASONING_KEYS, *(f"meta:{k}" for k in _META_REASONING_KEYS)):
            if (parts := self._explicit_reasoning_by_key.get(key)):
                return "".join(parts)
        return "".join(self._explicit_reasoning_blocks) if self._explicit_reasoning_blocks else ""

    def _merge_usage(self, usage: dict[str, Any]) -> dict[str, int]:
        if isinstance(usage, dict) and usage:
            self._latest_usage = _merge_usage_dict(self._latest_usage, usage)
        return normalize_usage(self._latest_usage or {})

    def on_llm_start(self, *args: Any, **kwargs: Any) -> None:
        if (kwargs.get("metadata") or {}).get("lc_source") == "summarization":
            self._summary_runs.add(kwargs.get("run_id"))
            if self._on_compaction:
                self._on_compaction(True)
            return
        inv, meta = kwargs.get("invocation_params") or {}, kwargs.get("metadata") or {}
        self._timing = GenerationTiming(
            monotonic(), str(inv.get("model") or meta.get("ls_model_name") or "unknown"),
            str(inv.get("reasoning_effort") or (inv.get("reasoning") or {}).get("effort") or "default"),
        )
        self._reset_buffers()
        if self._on_usage:
            self._on_usage({})
        if self._on_start:
            self._on_start()

    def on_llm_new_token(self, token: str, *, chunk: Any = None, **kwargs: Any) -> None:
        if kwargs.get("run_id") in self._summary_runs:
            return
        message, explicit_changed = _chunk_message(chunk), False
        if isinstance(message, AIMessageChunk):
            if isinstance(message.usage_metadata, dict):
                merged = self._merge_usage(message.usage_metadata)
                if self._on_usage:
                    self._on_usage(merged)
            for item in message.tool_call_chunks or ():
                if isinstance(item, dict) and item.get("name"):
                    self._tool_call_names.append({"name": item["name"], "args": {}})
            explicit_changed = self._accumulate_explicit_reasoning(message)
            text_delta = message_text(message)
        else:
            text_delta = token
        vis_changed, think_changed = self._splitter.feed(text_delta)
        visible = self._splitter.visible_text() if vis_changed else self._assistant
        reasoning = (self._current_explicit_reasoning() or self._splitter.reasoning_text()) if (explicit_changed or think_changed) else self._reasoning
        if self._timing is not None:
            tool_out = isinstance(message, AIMessageChunk) and any(it.get("args") or it.get("name") for it in message.tool_call_chunks)
            if reasoning and reasoning != self._reasoning and isinstance(message, AIMessageChunk):
                kind = message.response_metadata.get("deep_agent_reasoning_kind") or {}
                if not kind:
                    from agent.models.client import _STREAM_STATUS
                    if (st := _STREAM_STATUS.get()) is not None and st.reasoning_kind is not None:
                        kind = {st.reasoning_kind: True}
                has_summary = any(isinstance(b, dict) and b.get("summary") for b in (message.content if isinstance(message.content, list) else []))
                uses_summary = bool(self._explicit_reasoning_by_key.get("reasoning_summary")) and not any(self._explicit_reasoning_by_key.get(k) for k in _META_REASONING_KEYS)
                if uses_summary or kind.get("summary") or (has_summary and not kind.get("full")):
                    self._timing.summarized_reasoning = True
            self._timing.mark(monotonic(), reasoning=bool(reasoning) and reasoning != self._reasoning, answer=(bool(visible) and visible != self._assistant) or bool(tool_out))
        if reasoning != self._reasoning:
            self._emit_reasoning(reasoning)
        if visible != self._assistant:
            self._emit_assistant(visible)

    def on_retry(self, retry_state: Any, **kwargs: Any) -> None:
        from agent.models.stream_lifecycle import ModelStreamInterrupted

        if retry_state.outcome is None or not isinstance(retry_state.outcome.exception(), ModelStreamInterrupted) or kwargs.get("run_id") in self._summary_runs:
            return
        if self._timing is not None:
            self._timing = GenerationTiming(self._timing.started, self._timing.model, self._timing.reasoning_effort)
        self._reset_buffers()
        self._emit_assistant("")
        self._emit_reasoning("")
        if self._on_usage:
            self._on_usage({})

    def on_llm_end(self, *args: Any, **kwargs: Any) -> None:
        if self._finish_summary(kwargs.get("run_id")):
            return
        vis_flushed, rea_flushed = self._splitter.flush()
        if rea_flushed and not self._current_explicit_reasoning():
            self._emit_reasoning(self._splitter.reasoning_text())
        if vis_flushed:
            self._emit_assistant(self._splitter.visible_text())
        final: BaseMessage | None = None
        if args and (gens := getattr(args[0], "generations", [])) and gens[0]:
            if isinstance(gen_msg := getattr(gens[0][0], "message", None), BaseMessage):
                final = gen_msg
        usage = self._latest_usage if isinstance(self._latest_usage, dict) else (getattr(final, "usage_metadata", None) if final is not None else None)
        if self._on_metrics and self._timing is not None:
            metrics = self._timing.snapshot(usage)
            metrics["tool_calls"] = requested_tool_names(final) if final is not None else [it["name"] for it in self._tool_call_names if it.get("name")]
            self._on_metrics(metrics)
        self._timing = None
        if self._on_end:
            self._on_end(self._assistant, self._reasoning)
        self._reset_buffers()

    def on_llm_error(self, *args: Any, **kwargs: Any) -> None:
        if not self._finish_summary(kwargs.get("run_id")):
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
    merged["callbacks"] = [*existing, callback] if isinstance(existing, list) else ([existing, callback] if existing else [callback])
    return merged
