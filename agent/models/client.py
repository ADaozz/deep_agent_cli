"""Two explicit OpenAI protocols with local, optional-field compatibility."""

from __future__ import annotations

import asyncio
import base64
from contextvars import ContextVar
from dataclasses import dataclass, field
import inspect
import threading
from typing import Any, AsyncIterator, ClassVar, Iterator

import httpx
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.messages.content import create_image_block, create_text_block
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI
import openai
from pydantic import PrivateAttr, model_validator

from agent.core.error_taxonomy import is_context_overflow_error
from agent.models.profile import DEFAULT_REQUEST_TIMEOUT, ModelProfile
from agent.models.stream_lifecycle import (
    CancellableStreamBridge,
    ModelStreamCancelled,
    ModelStreamInterrupted,
    current_stream_owner,
    in_stream_loop_thread,
    stream_retry_delay,
    stream_retry_state,
    wait_for_stream_retry,
)
from agent.sessions.contracts import ImageReader
from agent.sessions.images import ATTACHMENT_META_KEY, refs_from_message


@dataclass
class _StreamStatus:
    done: bool = False
    reasoning_kind: str | None = None
    item_id_to_slot: dict[str, str] = field(default_factory=dict)
    out_idx_to_slot: dict[int, str] = field(default_factory=dict)
    slot_has_id: dict[str, bool] = field(default_factory=dict)
    key_to_index: dict[tuple[Any, ...], int] = field(default_factory=dict)
    last_event_index: int | None = None


_STREAM_STATUS: ContextVar[_StreamStatus | None] = ContextVar("deep_agent_stream_status", default=None)
_HOOKS_LOCK = threading.Lock()
_REASONING_EVENT_TYPES = {
    "response.reasoning_text.delta": "response.reasoning_summary_text.delta",
    "response.reasoning_text.done": "response.reasoning_summary_text.done",
}
_ENVELOPE_EVENT_TYPES = frozenset({
    "response.created",
    "response.completed",
    "response.incomplete",
    "response.failed",
    "response.in_progress",
    "response.reasoning_text.done",
    "response.reasoning_summary_text.done",
})
_TEXT_EVENT_TYPES = frozenset({
    "response.output_text.delta",
    "response.output_text.annotation.added",
    "response.output_text.done",
})
_REASONING_DELTA_TYPES = frozenset({
    "response.reasoning_text.delta",
    "response.reasoning_summary_text.delta",
    "response.reasoning_summary_part.added",
})


def _resolve_responses_event_index(event: Any, raw_type: str, status: _StreamStatus) -> int | None:
    if raw_type in _ENVELOPE_EVENT_TYPES:
        return None
    out_idx = _field_get(event, "output_index")
    has_out = type(out_idx) is int
    item = _field_get(event, "item")
    raw_item_id = _field_get(item, "id") or _field_get(event, "item_id")
    item_id = raw_item_id if isinstance(raw_item_id, str) and raw_item_id else None
    item_type = _field_get(item, "type")
    if item_id is not None and has_out:
        if item_id in status.item_id_to_slot:
            slot = status.item_id_to_slot[item_id]
        elif out_idx in status.out_idx_to_slot and not status.slot_has_id.get(status.out_idx_to_slot[out_idx]):
            slot = status.out_idx_to_slot[out_idx]
            status.item_id_to_slot[item_id] = slot
            status.slot_has_id[slot] = True
        else:
            slot = f"id:{item_id}"
            status.item_id_to_slot[item_id] = slot
            status.out_idx_to_slot[out_idx] = slot
            status.slot_has_id[slot] = True
    elif item_id is not None:
        slot = status.item_id_to_slot.setdefault(item_id, f"id:{item_id}")
        status.slot_has_id[slot] = True
    elif has_out:
        slot = status.out_idx_to_slot.setdefault(out_idx, f"out:{out_idx}")
    else:
        return None
    if raw_type in _TEXT_EVENT_TYPES:
        content_idx = _field_get(event, "content_index")
        key: tuple[Any, ...] = ("text", slot, content_idx if type(content_idx) is int else 0)
    elif raw_type in _REASONING_DELTA_TYPES or (
        raw_type in {"response.output_item.added", "response.output_item.done"} and item_type == "reasoning"
    ):
        key = ("reasoning", slot, None)
    elif raw_type == "response.function_call_arguments.delta" or (
        raw_type in {"response.output_item.added", "response.output_item.done"} and item_type == "function_call"
    ):
        key = ("function_call", slot, None)
    elif raw_type in {"response.output_item.added", "response.output_item.done"} and item_type:
        key = (str(item_type), slot, None)
    else:
        return None
    return status.key_to_index.setdefault(key, len(status.key_to_index))


def _remap_responses_chunk(chunk: ChatGenerationChunk, status: _StreamStatus) -> None:
    if (idx := status.last_event_index) is None or not isinstance(chunk.message, AIMessageChunk):
        return
    if isinstance(chunk.message.content, list):
        for block in chunk.message.content:
            if isinstance(block, dict) and "index" in block:
                block["index"] = idx
    if isinstance(chunk.message.tool_call_chunks, list):
        for tc in chunk.message.tool_call_chunks:
            if isinstance(tc, dict) and "index" in tc:
                tc["index"] = idx


def _field_get(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _is_done_sse_line(line: bytes) -> bool:
    field, sep, value = line.partition(b":")
    return bool(sep and field == b"data" and value.strip() == b"[DONE]")


class _CompletionTrackingStream(httpx.AsyncByteStream):
    def __init__(self, target: httpx.AsyncByteStream, status: _StreamStatus) -> None:
        self._target, self._status = target, status

    async def __aiter__(self) -> AsyncIterator[bytes]:
        tail = b""
        async for data in self._target:
            lines = (tail + data).split(b"\n")
            tail = lines.pop()
            if any(_is_done_sse_line(line) for line in lines):
                self._status.done = True
            yield data
        if tail and _is_done_sse_line(tail):
            self._status.done = True

    async def aclose(self) -> None:
        await self._target.aclose()


async def _mark_stream_open(response: httpx.Response) -> None:
    status = _STREAM_STATUS.get()
    if status is not None and response.is_success and "text/event-stream" in response.headers.get("content-type", "").lower():
        if response.is_stream_consumed:
            status.done = any(_is_done_sse_line(line) for line in response.content.splitlines())
        else:
            response.stream = _CompletionTrackingStream(response.stream, status)


class ResponsesEventProxy:
    """Read-only view over an OpenAI SDK event; the source object is untouched."""

    __slots__ = ("_event", "_type")

    def __init__(self, event: Any, event_type: str) -> None:
        self._event, self._type = event, event_type

    @property
    def type(self) -> str:
        return self._type

    @property
    def response(self) -> Any:
        return _normalize_response_usage(_field_get(self._event, "response"))

    @property
    def summary_index(self) -> int:
        return 0

    def __getattr__(self, name: str) -> Any:
        return _field_get(self._event, name)


def normalize_responses_event(event: Any) -> Any:
    raw_type = _field_get(event, "type")
    if (status := _STREAM_STATUS.get()) is not None:
        if raw_type == "response.reasoning_text.delta":
            status.reasoning_kind = "full"
        elif raw_type == "response.reasoning_summary_text.delta":
            status.reasoning_kind = "summary"
        status.last_event_index = _resolve_responses_event_index(event, str(raw_type or ""), status)
    if (mapped := _REASONING_EVENT_TYPES.get(raw_type)) is not None:
        return ResponsesEventProxy(event, mapped)
    if raw_type in {"response.completed", "response.incomplete"}:
        response = _field_get(event, "response")
        if _normalize_response_usage(response) is not response:
            return ResponsesEventProxy(event, raw_type)
    return event


def _normalize_response_usage(response: Any) -> Any:
    if (usage := _field_get(response, "usage")) is None:
        return response
    count = _field_get(usage, "input_tokens")
    if type(count) is int and count >= 0:
        return response
    if isinstance(response, dict):
        return {**response, "usage": None}
    if callable(copier := getattr(response, "model_copy", None)):
        return copier(update={"usage": None})
    return _Delegate(response, usage=None)


def _is_foreign_model(msg: AIMessage, current_model_id: str | None) -> bool:
    meta = msg.response_metadata if isinstance(msg.response_metadata, dict) else None
    origin = meta.get("deep_agent_model_id") if meta is not None else None
    return bool(
        isinstance(origin, str) and origin
        and isinstance(current_model_id, str) and current_model_id
        and origin != current_model_id
    )


def _has_reasoning_state(block: dict[str, Any]) -> bool:
    if block.get("encrypted_content"):
        return True
    if block.get("summary"):
        return True
    return bool(block.get("reasoning") or block.get("text"))


def _extract_plain_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in {"text", "output_text"} and isinstance(t := item.get("text"), str):
                parts.append(t)
        return "".join(parts)
    return ""


def _retry_exhausted_error(attempt: int, exc: Exception) -> RuntimeError:
    return RuntimeError(f"LLM stream failed after {attempt + 1} attempts: {exc}")


def _is_empty_text_block(block: dict[str, Any], *, require_no_id: bool) -> bool:
    if block.get("type") not in {"text", "output_text"} or block.get("text") != "" or block.get("annotations"):
        return False
    return (not block.get("id")) if require_no_id else True


def _sanitize_foreign_blocks(content: list[Any]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for raw_block in content:
        if isinstance(raw_block, str):
            if raw_block:
                cleaned.append({"type": "text", "text": raw_block})
            continue
        if not isinstance(raw_block, dict):
            continue
        block = dict(raw_block)
        btype = block.get("type")
        if btype == "reasoning":
            continue
        if btype in {"text", "output_text"}:
            if not block.get("text") and not block.get("annotations"):
                continue
            block.pop("id", None)
            block.pop("phase", None)
        elif btype in {"refusal", "function_call", "custom_tool_call"}:
            block.pop("id", None)
        cleaned.append(block)
    return cleaned


def _repair_same_model_blocks(content: list[Any], *, has_tool_calls: bool) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    seen_reasoning: dict[str, dict[str, Any]] = {}
    for raw_block in content:
        if isinstance(raw_block, str):
            block: dict[str, Any] = {"type": "text", "text": raw_block}
        elif isinstance(raw_block, dict):
            block = dict(raw_block)
        else:
            continue
        btype = block.get("type")
        if _is_empty_text_block(block, require_no_id=False) and isinstance(bid := block.get("id"), str) and bid:
            target = next(
                (prev for prev in reversed(cleaned) if prev.get("type") in {"text", "output_text"} and prev.get("text") and not prev.get("id")),
                None,
            )
            if target is not None:
                target["id"] = bid
                if block.get("phase") is not None and target.get("phase") is None:
                    target["phase"] = block["phase"]
            continue
        if btype == "reasoning" and isinstance(rid := block.get("id"), str) and rid:
            if (existing := seen_reasoning.get(rid)) is not None:
                if block.get("encrypted_content") and not existing.get("encrypted_content"):
                    existing["encrypted_content"] = block["encrypted_content"]
                if block.get("summary"):
                    if not existing.get("summary"):
                        existing["summary"] = list(block["summary"])
                    else:
                        existing["summary"].extend(s for s in block["summary"] if s not in existing["summary"])
                if block.get("reasoning") and not existing.get("reasoning"):
                    existing["reasoning"] = block["reasoning"]
                continue
            if isinstance(block.get("summary"), list):
                block["summary"] = list(block["summary"])
            seen_reasoning[rid] = block
        cleaned.append(block)
    cleaned = [b for b in cleaned if not (b.get("type") == "reasoning" and not _has_reasoning_state(b))]
    if has_tool_calls or any(not _is_empty_text_block(b, require_no_id=True) for b in cleaned):
        cleaned = [b for b in cleaned if not _is_empty_text_block(b, require_no_id=True)]
    return cleaned


def _sanitize_responses_messages(input_: Any, current_model_id: str | None) -> Any:
    if hasattr(input_, "to_messages") and not isinstance(input_, (list, tuple)):
        seq: Any = input_.to_messages()
    elif isinstance(input_, (list, tuple)):
        seq = input_
    else:
        return input_
    messages: list[Any] = []
    changed = False
    for msg in seq:
        if not isinstance(msg, AIMessage):
            messages.append(msg)
            continue
        if isinstance(msg.content, str):
            if msg.content == "" and msg.tool_calls:
                messages.append(msg.model_copy(update={"content": []}))
                changed = True
            else:
                messages.append(msg)
            continue
        if not isinstance(msg.content, list):
            messages.append(msg)
            continue
        cleaned = (
            _sanitize_foreign_blocks(msg.content)
            if _is_foreign_model(msg, current_model_id)
            else _repair_same_model_blocks(msg.content, has_tool_calls=bool(msg.tool_calls))
        )
        if cleaned != msg.content:
            messages.append(msg.model_copy(update={"content": cleaned}))
            changed = True
        else:
            messages.append(msg)
    return messages if changed else input_


def materialize_attachment_refs(input_: Any, store: ImageReader | None) -> Any:
    if hasattr(input_, "to_messages") and not isinstance(input_, (list, tuple)):
        seq: Any = input_.to_messages()
    elif isinstance(input_, (list, tuple)):
        seq = input_
    else:
        return input_
    messages, changed = [], False
    for message in seq:
        refs = refs_from_message(message) if isinstance(message, HumanMessage) else ()
        if not refs:
            messages.append(message)
            continue
        if store is None:
            raise RuntimeError("Image attachment storage is not configured for this model")
        blocks: list[dict[str, Any]] = []
        if isinstance(message.content, str):
            if message.content:
                blocks.append(create_text_block(message.content))
        elif isinstance(message.content, list):
            blocks.extend(message.content)
        read_b64 = getattr(store, "read_base64", None)
        for ref in refs:
            if callable(read_b64):
                b64, mime = read_b64(ref)
            else:
                att = store.read(ref)
                b64, mime = base64.b64encode(att.data).decode("ascii"), att.mime_type
            blocks.append(create_image_block(base64=b64, mime_type=mime))
        additional = dict(message.additional_kwargs)
        additional.pop(ATTACHMENT_META_KEY, None)
        messages.append(message.model_copy(update={"content": blocks, "additional_kwargs": additional}))
        changed = True
    return messages if changed else input_


class _Delegate:
    def __init__(self, target: Any, **overrides: Any) -> None:
        self._target, self._overrides = target, overrides

    def __getattr__(self, name: str) -> Any:
        return self._overrides[name] if name in self._overrides else getattr(self._target, name)


class _EventStream(_Delegate):
    def __enter__(self):
        self._target.__enter__()
        return self

    def __exit__(self, *args):
        return self._target.__exit__(*args)

    async def __aenter__(self):
        await self._target.__aenter__()
        return self

    async def __aexit__(self, *args):
        return await self._target.__aexit__(*args)

    def __iter__(self):
        for event in self._target:
            yield normalize_responses_event(event)

    async def __aiter__(self):
        async for event in self._target:
            yield normalize_responses_event(event)


class _ResponsesResource(_Delegate):
    def __init__(self, target: Any, *, raw: bool = False) -> None:
        super().__init__(target)
        self._raw = raw

    @property
    def with_raw_response(self):
        return _ResponsesResource(self._target.with_raw_response, raw=True)

    def create(self, **kwargs):
        return self._call("create", kwargs)

    def parse(self, **kwargs):
        return self._call("parse", kwargs)

    def _call(self, method: str, kwargs: dict[str, Any]):
        result, stream = getattr(self._target, method)(**kwargs), bool(kwargs.get("stream"))
        transform = (lambda v: _EventStream(v)) if stream else _normalize_response_usage
        wrap = (lambda v: _Delegate(v, parse=lambda *a, **kw: transform(v.parse(*a, **kw)))) if self._raw else transform
        if inspect.isawaitable(result):
            async def resolve():
                return wrap(await result)
            return resolve()
        return wrap(result)


class _ResponsesClient(_Delegate):
    def __init__(self, target: Any, *, raw: bool = False) -> None:
        super().__init__(target)
        self._raw = raw

    @property
    def responses(self):
        return _ResponsesResource(self._target.responses, raw=self._raw)

    @property
    def with_raw_response(self):
        return _ResponsesClient(self._target.with_raw_response, raw=True)


class ProtocolChatOpenAI(ChatOpenAI):
    """Shared request-local attachment resolution, cancellable sync streaming, and HTTP transport."""

    _attachment_store: ImageReader | None = PrivateAttr(default=None)
    _no_retry_stream_model: Any = PrivateAttr(default=None)
    _no_retry_stream_key: tuple[Any, ...] | None = PrivateAttr(default=None)
    materializes_attachment_refs: ClassVar[bool] = True
    supports_stream_cancellation: ClassVar[bool] = True

    @model_validator(mode="before")
    @classmethod
    def _use_proxy_free_clients(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        if values.get("http_client") is None or values.get("http_async_client") is None:
            values = dict(values)
            values.setdefault("http_socket_options", ())
            if values.get("http_client") is None:
                values["http_client"] = httpx.Client(trust_env=False)
            if values.get("http_async_client") is None:
                values["http_async_client"] = httpx.AsyncClient(trust_env=False)
        return values

    def set_attachment_store(self, store: ImageReader) -> None:
        self._attachment_store = store

    def _stream(
        self, messages: list[BaseMessage], stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        if in_stream_loop_thread():
            responses_api = isinstance(self, ResponsesChatOpenAI) or self._use_responses_api({**kwargs, **self.model_kwargs})
            if not responses_api:
                yield from super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs)
                return
            status = _StreamStatus()
            token = _STREAM_STATUS.set(status)
            try:
                for chunk in super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs):
                    _remap_responses_chunk(chunk, status)
                    yield chunk
            finally:
                _STREAM_STATUS.reset(token)
            return
        bridge: CancellableStreamBridge[ChatGenerationChunk] = CancellableStreamBridge(
            lambda: self._astream(messages, stop=stop, run_manager=None, **kwargs),
        )
        owner = current_stream_owner()
        if owner is not None and not owner.register_model_stream(bridge):
            raise ModelStreamCancelled("The run was cancelled before the model request started")
        responses_api = self._use_responses_api({**kwargs, **self.model_kwargs})
        try:
            for chunk in bridge.iter_chunks():
                if run_manager is not None:
                    if responses_api:
                        run_manager.on_llm_new_token(chunk.text, chunk=chunk)
                    else:
                        run_manager.on_llm_new_token(chunk.text, chunk=chunk, logprobs=(chunk.generation_info or {}).get("logprobs"))
                yield chunk
        finally:
            if owner is not None:
                owner.unregister_model_stream(bridge)

    async def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        root = self.root_async_client._target if isinstance(self.root_async_client, _ResponsesClient) else self.root_async_client
        request_model = self
        if isinstance(root, openai.AsyncOpenAI):
            headers_key = tuple(sorted((self.default_headers or {}).items())) if isinstance(self.default_headers, dict) else repr(self.default_headers)
            cache_key = (id(self.root_async_client), repr(self.model_kwargs), headers_key, repr(getattr(self, "extra_body", None)))
            if self._no_retry_stream_model is not None and self._no_retry_stream_key == cache_key:
                request_model = self._no_retry_stream_model
            else:
                sdk = root.with_options(max_retries=0)
                request_model = self.model_copy(update={
                    "root_async_client": _ResponsesClient(sdk) if isinstance(self.root_async_client, _ResponsesClient) else sdk,
                    "async_client": sdk.chat.completions,
                })
                self._no_retry_stream_model, self._no_retry_stream_key = request_model, cache_key
        if isinstance(client := getattr(request_model.root_async_client, "_client", None), httpx.AsyncClient):
            with _HOOKS_LOCK:
                if _mark_stream_open not in client.event_hooks["response"]:
                    client.event_hooks["response"].append(_mark_stream_open)
        responses_api = isinstance(self, ResponsesChatOpenAI) or self._use_responses_api({**kwargs, **self.model_kwargs})
        completed, status = False, _StreamStatus()
        token = _STREAM_STATUS.set(status)
        try:
            async for chunk in super(ProtocolChatOpenAI, request_model)._astream(*args, **kwargs):
                if responses_api:
                    _remap_responses_chunk(chunk, status)
                completed = completed or bool((chunk.generation_info or {}).get("finish_reason") or chunk.message.chunk_position == "last")
                if status.reasoning_kind is not None:
                    chunk.message.response_metadata["deep_agent_reasoning_kind"] = {status.reasoning_kind: True}
                yield chunk
            if not completed and not status.done:
                raise ModelStreamInterrupted("LLM stream ended before its completion event")
        except (httpx.TransportError, openai.APIConnectionError) as exc:
            raise ModelStreamInterrupted(str(exc)) from exc
        except openai.APIStatusError as exc:
            if is_context_overflow_error(exc):
                raise
            if exc.status_code not in {408, 409, 429} and exc.status_code < 500:
                raise
            raise ModelStreamInterrupted(str(exc)) from exc
        except asyncio.TimeoutError as exc:
            raise ModelStreamInterrupted(f"LLM stream idle timeout: {exc}") from exc
        finally:
            _STREAM_STATUS.reset(token)

    def _generate_with_cache(
        self, messages: list[BaseMessage], stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any,
    ) -> ChatResult:
        retries = self.max_retries or 0
        for attempt in range(retries + 1):
            try:
                return super()._generate_with_cache(messages, stop=stop, run_manager=run_manager, **kwargs)
            except ModelStreamInterrupted as exc:
                if attempt >= retries:
                    raise _retry_exhausted_error(attempt, exc) from exc
                if run_manager is not None:
                    run_manager.on_retry(stream_retry_state(exc, attempt + 1))
                wait_for_stream_retry(attempt)

    async def _agenerate_with_cache(
        self, messages: list[BaseMessage], stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None, **kwargs: Any,
    ) -> ChatResult:
        retries = self.max_retries or 0
        for attempt in range(retries + 1):
            try:
                return await super()._agenerate_with_cache(messages, stop=stop, run_manager=run_manager, **kwargs)
            except ModelStreamInterrupted as exc:
                if attempt >= retries:
                    raise _retry_exhausted_error(attempt, exc) from exc
                if run_manager is not None:
                    await run_manager.on_retry(stream_retry_state(exc, attempt + 1))
                await asyncio.sleep(stream_retry_delay(attempt))

    def _get_request_payload(self, input_: Any, *, stop=None, **kwargs) -> dict[str, Any]:
        return super()._get_request_payload(materialize_attachment_refs(input_, self._attachment_store), stop=stop, **kwargs)


class ResponsesChatOpenAI(ProtocolChatOpenAI):
    @model_validator(mode="after")
    def _normalize_response_streams(self):
        if not isinstance(self.root_client, _ResponsesClient):
            self.root_client = _ResponsesClient(self.root_client)
        if not isinstance(self.root_async_client, _ResponsesClient):
            self.root_async_client = _ResponsesClient(self.root_async_client)
        return self

    def _get_request_payload(self, input_: Any, *, stop=None, **kwargs) -> dict[str, Any]:
        sanitized = _sanitize_responses_messages(input_, getattr(self, "_deep_agent_model_id", None))
        return super()._get_request_payload(sanitized, stop=stop, **kwargs)


def _optional_reasoning(fields: Any) -> tuple[str, str] | None:
    if isinstance(fields, dict):
        for key in ("reasoning_content", "reasoning"):
            if isinstance(val := fields.get(key), str) and val:
                return key, val
    return None


class ChatCompletionsChatOpenAI(ProtocolChatOpenAI):
    """Preserve compatible providers' Chat Completions reasoning field."""

    def _convert_chunk_to_generation_chunk(
        self, chunk: dict, default_chunk_class: type, base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        gen = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        if gen is None or not isinstance(gen.message, AIMessageChunk):
            return gen
        raw_usage = chunk.get("usage")
        if isinstance(raw_usage, dict) and (type(raw_usage.get("prompt_tokens")) is not int or raw_usage["prompt_tokens"] < 0):
            gen.message.usage_metadata = None
        choices = chunk.get("choices") or (chunk.get("chunk") or {}).get("choices") or []
        if choices and (reasoning := _optional_reasoning(choices[0].get("delta"))) is not None:
            gen.message.additional_kwargs["reasoning_content"] = reasoning[1]
            gen.message.response_metadata["deep_agent_reasoning_fields"] = {reasoning[0]: True}
        return gen

    def _create_chat_result(self, response: Any, generation_info: dict | None = None) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        raw_usage = data.get("usage") or {}
        if type(raw_usage.get("prompt_tokens")) is not int or raw_usage["prompt_tokens"] < 0:
            for gen in result.generations:
                gen.message.usage_metadata = None
        for gen, choice in zip(result.generations, data.get("choices") or [], strict=False):
            if isinstance(gen.message, AIMessage) and (reasoning := _optional_reasoning(choice.get("message"))) is not None:
                gen.message.additional_kwargs["reasoning_content"] = reasoning[1]
                gen.message.response_metadata["deep_agent_reasoning_fields"] = {reasoning[0]: True}
        return result

    def _get_request_payload(self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any) -> dict[str, Any]:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if "messages" in payload:
            current_model_id = getattr(self, "_deep_agent_model_id", None)
            ai_src = [m for m in self._convert_input(input_).to_messages() if isinstance(m, AIMessage)]
            ai_out = [m for m in payload["messages"] if isinstance(m, dict) and m.get("role") == "assistant"]
            for out in ai_out:
                if isinstance(out.get("content"), list):
                    joined = _extract_plain_text(out["content"])
                    out["content"] = joined if joined else (None if out.get("tool_calls") else "")
            pairs: list[tuple[AIMessage, dict[str, Any]]]
            if len(ai_src) == len(ai_out):
                pairs = list(zip(ai_src, ai_out, strict=True))
            else:
                pairs = []
                out_idx = 0
                for orig in ai_src:
                    orig_tc_ids = {str(c.get("id") or "") for c in (orig.tool_calls or ()) if isinstance(c, dict) and c.get("id")}
                    orig_text = _extract_plain_text(orig.content)
                    for j in range(out_idx, len(ai_out)):
                        cand = ai_out[j]
                        cand_tc_ids = {str(c.get("id") or "") for c in (cand.get("tool_calls") or ()) if isinstance(c, dict) and c.get("id")}
                        cand_text = _extract_plain_text(cand.get("content"))
                        if (orig_tc_ids and orig_tc_ids == cand_tc_ids) or (not orig_tc_ids and not cand_tc_ids and orig_text == cand_text):
                            pairs.append((orig, cand))
                            out_idx = j + 1
                            break
            for orig, out in pairs:
                if _is_foreign_model(orig, current_model_id):
                    continue
                if isinstance(reasoning := orig.additional_kwargs.get("reasoning_content"), str) and reasoning:
                    fields = orig.response_metadata.get("deep_agent_reasoning_fields")
                    uses_reasoning = isinstance(fields, dict) and fields.get("reasoning") is True and fields.get("reasoning_content") is not True
                    out["reasoning" if uses_reasoning else "reasoning_content"] = reasoning
        return payload


def build_chat_model(
    profile: ModelProfile, *, streaming: bool = True, attachment_store: ImageReader | None = None,
    reasoning_effort: str | None = None, trust_env: bool = False, http_proxy_mode: str = "inherit",
    timeout: float = DEFAULT_REQUEST_TIMEOUT, session_id: str | None = None,
    max_output_tokens: int | None = None,
) -> ChatOpenAI:
    if profile.source == "deepseek" and not profile.api_key:
        raise ValueError("Missing llm.models.deepseek.api_key")
    if reasoning_effort is not None and reasoning_effort not in profile.reasoning_efforts:
        raise ValueError(f"Unsupported reasoning effort for {profile.id}: {reasoning_effort}")
    headers = profile.resolved_headers(session_id)
    if profile.api == "responses":
        adapter, proto = ResponsesChatOpenAI, {"use_responses_api": True, "output_version": "responses/v1", **({"reasoning": {"effort": reasoning_effort}} if reasoning_effort is not None else {})}
    elif profile.api == "chat_completions":
        adapter, proto = ChatCompletionsChatOpenAI, {"use_responses_api": False, "stream_usage": True, **({"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {})}
    else:
        raise ValueError(f"Unsupported model API: {profile.api}")
    if max_output_tokens is not None:
        if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int) or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        proto["max_tokens"] = max_output_tokens
    transport = async_transport = None
    if http_proxy_mode == "auto":
        from agent.models.proxy import AutoHTTPTransport, auto_async_transport

        transport = AutoHTTPTransport(trust_env=trust_env)
        async_transport = auto_async_transport(httpx, trust_env=trust_env)
    http_client = httpx.Client(trust_env=trust_env, transport=transport)
    http_async_client = httpx.AsyncClient(trust_env=trust_env, transport=async_transport)
    try:
        model = adapter(
            model=profile.model, api_key=profile.api_key, base_url=profile.base_url, streaming=streaming,
            max_retries=profile.max_retries, timeout=timeout, stream_chunk_timeout=profile.stream_chunk_timeout,
            http_socket_options=(), http_client=http_client,
            http_async_client=http_async_client,
            default_headers=headers or None, **proto,
        )
    except BaseException:
        try:
            http_client.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            from agent.models.stream_lifecycle import close_model_http_clients

            close_model_http_clients(type("_C", (), {"http_client": None, "http_async_client": http_async_client})())
        except Exception:  # noqa: BLE001
            pass
        raise
    object.__setattr__(model, "_deep_agent_model_id", profile.id)
    object.__setattr__(model, "_deep_agent_session_id", session_id)
    object.__setattr__(model, "_deep_agent_reasoning_effort", reasoning_effort)
    if attachment_store is not None:
        model.set_attachment_store(attachment_store)
    if profile.context_window > 0:
        model.profile = {**(model.profile or {}), "max_input_tokens": profile.context_window}
    return model
