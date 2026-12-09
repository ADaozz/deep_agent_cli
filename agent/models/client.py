"""Two explicit OpenAI protocols with local, optional-field compatibility."""

from __future__ import annotations

import asyncio
import base64
from contextvars import ContextVar
from dataclasses import dataclass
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


_STREAM_STATUS: ContextVar[_StreamStatus | None] = ContextVar("deep_agent_stream_status", default=None)
_HOOKS_LOCK = threading.Lock()
_REASONING_EVENT_TYPES = {
    "response.reasoning_text.delta": "response.reasoning_summary_text.delta",
    "response.reasoning_text.done": "response.reasoning_summary_text.done",
}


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


def materialize_attachment_refs(input_: Any, store: ImageReader | None) -> Any:
    if not isinstance(input_, (list, tuple)):
        return input_
    messages, changed = [], False
    for message in input_:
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
    _no_retry_stream_root_id: int = PrivateAttr(default=0)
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
            yield from super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs)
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
            root_id = id(self.root_async_client)
            if self._no_retry_stream_model is not None and self._no_retry_stream_root_id == root_id:
                request_model = self._no_retry_stream_model
            else:
                sdk = root.with_options(max_retries=0)
                request_model = self.model_copy(update={
                    "root_async_client": _ResponsesClient(sdk) if isinstance(self.root_async_client, _ResponsesClient) else sdk,
                    "async_client": sdk.chat.completions,
                })
                self._no_retry_stream_model, self._no_retry_stream_root_id = request_model, root_id
        if isinstance(client := getattr(request_model.root_async_client, "_client", None), httpx.AsyncClient):
            with _HOOKS_LOCK:
                if _mark_stream_open not in client.event_hooks["response"]:
                    client.event_hooks["response"].append(_mark_stream_open)
        completed, status = False, _StreamStatus()
        token = _STREAM_STATUS.set(status)
        try:
            async for chunk in super(ProtocolChatOpenAI, request_model)._astream(*args, **kwargs):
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
                    raise RuntimeError(f"LLM stream failed after {attempt + 1} attempts: {exc}") from exc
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
                    raise RuntimeError(f"LLM stream failed after {attempt + 1} attempts: {exc}") from exc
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
            ai_src = [m for m in self._convert_input(input_).to_messages() if isinstance(m, AIMessage)]
            ai_out = [m for m in payload["messages"] if isinstance(m, dict) and m.get("role") == "assistant"]
            for orig, out in zip(ai_src, ai_out, strict=False):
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
    model = adapter(
        model=profile.model, api_key=profile.api_key, base_url=profile.base_url, streaming=streaming,
        max_retries=profile.max_retries, timeout=timeout, stream_chunk_timeout=profile.stream_chunk_timeout,
        http_socket_options=(), http_client=httpx.Client(trust_env=trust_env, transport=transport),
        http_async_client=httpx.AsyncClient(trust_env=trust_env, transport=async_transport),
        default_headers=headers or None, **proto,
    )
    object.__setattr__(model, "_deep_agent_model_id", profile.id)
    object.__setattr__(model, "_deep_agent_session_id", session_id)
    object.__setattr__(model, "_deep_agent_reasoning_effort", reasoning_effort)
    if attachment_store is not None:
        model.set_attachment_store(attachment_store)
    if profile.context_window > 0:
        model.profile = {**(model.profile or {}), "max_input_tokens": profile.context_window}
    return model
