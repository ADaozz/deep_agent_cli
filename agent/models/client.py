"""Two explicit OpenAI protocols with local, optional-field compatibility."""

from __future__ import annotations

import asyncio
import base64
from contextvars import ContextVar
from dataclasses import dataclass
import threading
from typing import Any, AsyncIterator, ClassVar, Iterator
import httpx
import openai
from pydantic import PrivateAttr, model_validator

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.messages.content import create_image_block, create_text_block
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI

from agent.sessions.ports import ImageReader
from agent.sessions.images import ATTACHMENT_META_KEY, refs_from_message
from agent.models.profile import DEFAULT_REQUEST_TIMEOUT
from agent.models.profile import ModelProfile
from agent.models.stream_lifecycle import (
    CancellableStreamBridge,
    ModelStreamCancelled,
    ModelStreamInterrupted,
    stream_retry_delay,
    stream_retry_state,
    wait_for_stream_retry,
    current_stream_owner,
    in_stream_loop_thread,
)


@dataclass
class _StreamStatus:
    done: bool = False
    reasoning_kind: str | None = None


_STREAM_STATUS: ContextVar[_StreamStatus | None] = ContextVar("deep_agent_stream_status", default=None)
_HOOKS_LOCK = threading.Lock()


def _is_done_sse_line(line: bytes) -> bool:
    field, separator, value = line.partition(b":")
    return bool(separator and field == b"data" and value.strip() == b"[DONE]")


class _CompletionTrackingStream(httpx.AsyncByteStream):
    """Observe Chat Completions' [DONE], which the SDK consumes internally."""

    def __init__(self, target: httpx.AsyncByteStream, status: _StreamStatus) -> None:
        self._target = target
        self._status = status

    async def __aiter__(self) -> AsyncIterator[bytes]:
        tail = b""
        async for data in self._target:
            lines = (tail + data).split(b"\n")
            tail = lines.pop()
            for line in lines:
                if _is_done_sse_line(line):
                    self._status.done = True
            yield data
        if tail and _is_done_sse_line(tail):
            self._status.done = True

    async def aclose(self) -> None:
        await self._target.aclose()


async def _mark_stream_open(response: httpx.Response) -> None:
    # Observe completion markers consumed by the SDK SSE decoder.
    status = _STREAM_STATUS.get()
    if status is not None and response.is_success:
        if "text/event-stream" in response.headers.get("content-type", "").lower():
            if response.is_stream_consumed:
                status.done = any(_is_done_sse_line(line) for line in response.content.splitlines())
            else:
                response.stream = _CompletionTrackingStream(response.stream, status)


_REASONING_EVENT_TYPES = {
    "response.reasoning_text.delta": "response.reasoning_summary_text.delta",
    # 1.6.x does not consume this event yet, but normalize it without inventing
    # any fields in case an upstream converter starts doing so.
    "response.reasoning_text.done": "response.reasoning_summary_text.done",
}


class ResponsesEventProxy:
    """Read-only view over an OpenAI SDK event; the source object is untouched."""

    __slots__ = ("_event", "_type")

    def __init__(self, event: Any, event_type: str) -> None:
        self._event = event
        self._type = event_type

    @property
    def type(self) -> str:
        return self._type

    @property
    def response(self) -> Any:
        value = self._event.get("response") if isinstance(self._event, dict) else getattr(self._event, "response", None)
        return _normalize_response_usage(value)

    @property
    def summary_index(self) -> int:
        # Qwen's streamed reasoning is the final summary. content_index has a
        # different Responses meaning and must not be reused here.
        return 0

    def __getattr__(self, name: str) -> Any:
        return self._event.get(name) if isinstance(self._event, dict) else getattr(self._event, name)


def normalize_responses_event(event: Any) -> Any:
    """Normalize only Qwen's reasoning event spelling for LangChain 1.6.x."""
    raw_type = event.get("type") if isinstance(event, dict) else getattr(event, "type", None)
    status = _STREAM_STATUS.get()
    if status is not None:
        if raw_type == "response.reasoning_text.delta":
            status.reasoning_kind = "full"
        elif raw_type == "response.reasoning_summary_text.delta":
            status.reasoning_kind = "summary"
    event_type = _REASONING_EVENT_TYPES.get(raw_type)
    if event_type is not None:
        return ResponsesEventProxy(event, event_type)
    if raw_type in {"response.completed", "response.incomplete"}:
        response = event.get("response") if isinstance(event, dict) else getattr(event, "response", None)
        if _normalize_response_usage(response) is not response:
            return ResponsesEventProxy(event, raw_type)
    return event


def _normalize_response_usage(response: Any) -> Any:
    usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    if usage is None:
        return response
    count = usage.get("input_tokens") if isinstance(usage, dict) else getattr(usage, "input_tokens", None)
    if type(count) is int and count >= 0:
        return response
    # LangChain defaults a missing input count to zero. Optional/malformed
    # provider usage must remain Unknown, rather than inventing a valid zero.
    if isinstance(response, dict):
        return {**response, "usage": None}
    copier = getattr(response, "model_copy", None)
    if callable(copier):
        return copier(update={"usage": None})
    return _NoUsageResponse(response)


def materialize_attachment_refs(input_: Any, store: ImageReader | None) -> Any:
    """Return request-local messages with image bytes; leave checkpoint messages unchanged."""
    if not isinstance(input_, (list, tuple)):
        return input_
    messages: list[Any] = []
    changed = False
    for message in input_:
        refs = refs_from_message(message) if isinstance(message, HumanMessage) else ()
        if not refs:
            messages.append(message)
            continue
        if store is None:
            raise RuntimeError("Image attachment storage is not configured for this model")
        blocks: list[dict[str, Any]] = []
        content = message.content
        if isinstance(content, str):
            if content:
                blocks.append(create_text_block(content))
        elif isinstance(content, list):
            blocks.extend(content)
        read_b64 = getattr(store, "read_base64", None)
        for ref in refs:
            if callable(read_b64):
                b64, mime_type = read_b64(ref)
            else:
                attachment = store.read(ref)
                b64 = base64.b64encode(attachment.data).decode("ascii")
                mime_type = attachment.mime_type
            blocks.append(create_image_block(base64=b64, mime_type=mime_type))
        additional = dict(message.additional_kwargs)
        additional.pop(ATTACHMENT_META_KEY, None)
        messages.append(message.model_copy(update={
            "content": blocks,
            "additional_kwargs": additional,
        }))
        changed = True
    return messages if changed else input_


class _Delegate:
    def __init__(self, target: Any) -> None:
        self._target = target

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


class _NoUsageResponse(_Delegate):
    usage = None


class _EventStream(_Delegate):
    """Normalize known event spellings; SDK owns transport and stream lifetime."""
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


class _RawStreamResponse(_Delegate):
    def __init__(self, target: Any, *, stream: bool = True) -> None:
        super().__init__(target)
        self._stream = stream

    def parse(self, *args, **kwargs):
        value = self._target.parse(*args, **kwargs)
        return _EventStream(value) if self._stream else _normalize_response_usage(value)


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
        # Pydantic 结构化输出走 SDK parse，需与普通 create 共用响应兼容逻辑。
        return self._call("parse", kwargs)

    def _call(self, method: str, kwargs: dict[str, Any]):
        import inspect
        result = getattr(self._target, method)(**kwargs)
        def wrap(value):
            stream = bool(kwargs.get("stream"))
            if self._raw:
                return _RawStreamResponse(value, stream=stream)
            return _EventStream(value) if stream else _normalize_response_usage(value)
        if inspect.isawaitable(result):
            async def resolve():
                return wrap(await result)
            return resolve()
        return wrap(result)


class _ResponsesClient(_Delegate):
    @property
    def responses(self):
        return _ResponsesResource(self._target.responses)

    @property
    def with_raw_response(self):
        return _RawResponsesClient(self._target.with_raw_response)


class _RawResponsesClient(_Delegate):
    @property
    def responses(self):
        return _ResponsesResource(self._target.responses, raw=True)


class ProtocolChatOpenAI(ChatOpenAI):
    """Shared request-local attachment resolution and HTTP transport.

    Synchronous streaming runs LangChain's async stream on the managed stream
    loop (``agent.models.stream_lifecycle``) so the run that owns the request can cancel a
    blocked read. Non-streaming ``_generate`` keeps the synchronous client.
    """
    _attachment_store: ImageReader | None = PrivateAttr(default=None)
    _no_retry_stream_model: Any = PrivateAttr(default=None)
    _no_retry_stream_root_id: int = PrivateAttr(default=0)
    materializes_attachment_refs: ClassVar[bool] = True
    supports_stream_cancellation: ClassVar[bool] = True

    @model_validator(mode="before")
    @classmethod
    def _use_proxy_free_clients(cls, values: Any) -> Any:
        """Keep direct construction safe from inherited WSL SOCKS settings too."""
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
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        if in_stream_loop_thread():
            # Blocking the loop thread on its own queue would deadlock.
            yield from super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs)
            return
        astream = self._astream
        bridge: CancellableStreamBridge[ChatGenerationChunk] = CancellableStreamBridge(
            lambda: astream(messages, stop=stop, run_manager=None, **kwargs),
        )
        owner = current_stream_owner()
        if owner is not None and not owner.register_model_stream(bridge):
            raise ModelStreamCancelled("The run was cancelled before the model request started")
        responses_api = self._use_responses_api({**kwargs, **self.model_kwargs})
        try:
            for chunk in bridge.iter_chunks():
                # LangChain's async stream reports tokens to an async manager;
                # the sync handlers are called here, on the consuming thread,
                # with the same arguments the sync stream passes.
                if run_manager is not None:
                    if responses_api:
                        run_manager.on_llm_new_token(chunk.text, chunk=chunk)
                    else:
                        run_manager.on_llm_new_token(
                            chunk.text, chunk=chunk,
                            logprobs=(chunk.generation_info or {}).get("logprobs"),
                        )
                yield chunk
        finally:
            if owner is not None:
                owner.unregister_model_stream(bridge)

    async def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        # Disable SDK retries on a request-local client copy. The generation
        # boundary owns one shared budget for opening AND reading the stream.
        # Never mutate shared clients: concurrent calls and non-streaming calls
        # must retain their own retry policy.
        root = self.root_async_client
        if isinstance(root, _ResponsesClient):
            root = root._target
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
                self._no_retry_stream_model = request_model
                self._no_retry_stream_root_id = root_id
        client = getattr(request_model.root_async_client, "_client", None)
        if isinstance(client, httpx.AsyncClient):
            with _HOOKS_LOCK:
                hooks = client.event_hooks["response"]
                if _mark_stream_open not in hooks:
                    hooks.append(_mark_stream_open)
        completed = False
        status = _StreamStatus()
        status_token = _STREAM_STATUS.set(status)
        try:
            async for chunk in super(ProtocolChatOpenAI, request_model)._astream(*args, **kwargs):
                completed = completed or bool(
                    (chunk.generation_info or {}).get("finish_reason")
                    or chunk.message.chunk_position == "last"
                )
                if status.reasoning_kind is not None:
                    chunk.message.response_metadata["deep_agent_reasoning_kind"] = {status.reasoning_kind: True}
                yield chunk
            if not completed and not status.done:
                # HTTP EOF can look like successful SSE exhaustion to the SDK.
                # Without a protocol terminal event, partial arguments are unsafe.
                raise ModelStreamInterrupted("LLM stream ended before its completion event")
        except (httpx.TransportError, openai.APIConnectionError) as exc:
            raise ModelStreamInterrupted(str(exc)) from exc
        except openai.APIStatusError as exc:
            if exc.status_code not in {408, 409, 429} and exc.status_code < 500:
                raise
            raise ModelStreamInterrupted(str(exc)) from exc
        except asyncio.TimeoutError as exc:
            # StreamChunkTimeoutError is a TimeoutError. Cancellation is
            # CancelledError and must keep propagating so the run does not retry.
            raise ModelStreamInterrupted(f"LLM stream idle timeout: {exc}") from exc
        finally:
            _STREAM_STATUS.reset(status_token)

    def _generate_with_cache(
        self, messages: list[BaseMessage], stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any,
    ) -> ChatResult:
        # Restart LangChain's accumulator as well as the HTTP request. Retrying
        # inside _stream would concatenate failed text and tool-call arguments.
        for attempt in range((self.max_retries or 0) + 1):
            try:
                return super()._generate_with_cache(
                    messages, stop=stop, run_manager=run_manager, **kwargs,
                )
            except ModelStreamInterrupted as exc:
                if attempt >= (self.max_retries or 0):
                    raise RuntimeError(
                        f"LLM stream failed after {attempt + 1} attempts: {exc}"
                    ) from exc
                if run_manager is not None:
                    run_manager.on_retry(stream_retry_state(exc, attempt + 1))
                wait_for_stream_retry(attempt)

    async def _agenerate_with_cache(
        self, messages: list[BaseMessage], stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None, **kwargs: Any,
    ) -> ChatResult:
        for attempt in range((self.max_retries or 0) + 1):
            try:
                return await super()._agenerate_with_cache(
                    messages, stop=stop, run_manager=run_manager, **kwargs,
                )
            except ModelStreamInterrupted as exc:
                if attempt >= (self.max_retries or 0):
                    raise RuntimeError(
                        f"LLM stream failed after {attempt + 1} attempts: {exc}"
                    ) from exc
                if run_manager is not None:
                    await run_manager.on_retry(stream_retry_state(exc, attempt + 1))
                await asyncio.sleep(stream_retry_delay(attempt))

    def _get_request_payload(self, input_: Any, *, stop=None, **kwargs) -> dict[str, Any]:
        materialized = materialize_attachment_refs(input_, self._attachment_store)
        return super()._get_request_payload(materialized, stop=stop, **kwargs)


class ResponsesChatOpenAI(ProtocolChatOpenAI):
    """Responses API：兼容已知非标准响应事件，统一使用 SDK 请求格式。"""
    @model_validator(mode="after")
    def _normalize_response_streams(self):
        # Wrap SDK resource results, leaving LangChain's sync/async parsers intact.
        if not isinstance(self.root_client, _ResponsesClient):
            self.root_client = _ResponsesClient(self.root_client)
        if not isinstance(self.root_async_client, _ResponsesClient):
            self.root_async_client = _ResponsesClient(self.root_async_client)
        return self


def _optional_reasoning(fields: Any) -> tuple[str, str] | None:
    # 兼容端点采用两种字段名；保留实际字段名用于历史回传，避免重复拼接。
    if not isinstance(fields, dict):
        return None
    for key in ("reasoning_content", "reasoning"):
        value = fields.get(key)
        if isinstance(value, str) and value:
            return key, value
    return None


class ChatCompletionsChatOpenAI(ProtocolChatOpenAI):
    """Preserve compatible providers' Chat Completions reasoning field."""

    def _convert_chunk_to_generation_chunk(
        self, chunk: dict, default_chunk_class: type, base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        generation = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info,
        )
        if generation is None or not isinstance(generation.message, AIMessageChunk):
            return generation
        raw_usage = chunk.get("usage")
        if isinstance(raw_usage, dict) and (type(raw_usage.get("prompt_tokens")) is not int or raw_usage["prompt_tokens"] < 0):
            generation.message.usage_metadata = None
        choices = chunk.get("choices") or (chunk.get("chunk") or {}).get("choices") or []
        if choices:
            reasoning = _optional_reasoning(choices[0].get("delta"))
            if reasoning is not None:
                field, text = reasoning
                generation.message.additional_kwargs["reasoning_content"] = text
                # 布尔映射可安全合并多个流式块，字符串标记则会被 LangChain 重复拼接。
                generation.message.response_metadata["deep_agent_reasoning_fields"] = {field: True}
        return generation

    def _create_chat_result(
        self, response: Any, generation_info: dict | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        raw_usage = data.get("usage") or {}
        if (type(raw_usage.get("prompt_tokens")) is not int or raw_usage["prompt_tokens"] < 0):
            for generation in result.generations:
                generation.message.usage_metadata = None
        for generation, choice in zip(result.generations, data.get("choices") or [], strict=False):
            reasoning = _optional_reasoning(choice.get("message"))
            if isinstance(generation.message, AIMessage) and reasoning is not None:
                field, text = reasoning
                generation.message.additional_kwargs["reasoning_content"] = text
                generation.message.response_metadata["deep_agent_reasoning_fields"] = {field: True}
        return result

    def _get_request_payload(
        self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any,
    ) -> dict[str, Any]:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if "messages" in payload:
            source = self._convert_input(input_).to_messages()
            ai_sources = [msg for msg in source if isinstance(msg, AIMessage)]
            ai_outbound = [
                msg for msg in payload["messages"]
                if isinstance(msg, dict) and msg.get("role") == "assistant"
            ]
            for original, outbound in zip(ai_sources, ai_outbound, strict=False):
                reasoning = original.additional_kwargs.get("reasoning_content")
                if isinstance(reasoning, str) and reasoning:
                    fields = original.response_metadata.get("deep_agent_reasoning_fields")
                    # 无来源字段标记时使用 reasoning_content；两个字段均出现时优先使用它。
                    uses_reasoning = (
                        isinstance(fields, dict)
                        and fields.get("reasoning") is True
                        and fields.get("reasoning_content") is not True
                    )
                    field = "reasoning" if uses_reasoning else "reasoning_content"
                    outbound[field] = reasoning
        return payload


def build_chat_model(
    profile: ModelProfile,
    *,
    streaming: bool = True,
    attachment_store: ImageReader | None = None,
    reasoning_effort: str | None = None,
    trust_env: bool = False,
    http_proxy_mode: str = "inherit",
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
    session_id: str | None = None,
) -> ChatOpenAI:
    """Build a chat client from a ModelProfile.

    ``session_id`` resolves the configured ``{session_id}`` header placeholder.
    Every client owns its headers; session switches rebuild the model instead
    of mutating a shared client.
    """
    if profile.source == "deepseek" and not profile.api_key:
        raise ValueError("Missing llm.models.deepseek.api_key")
    if reasoning_effort is not None and reasoning_effort not in profile.reasoning_efforts:
        raise ValueError(f"Unsupported reasoning effort for {profile.id}: {reasoning_effort}")
    headers = profile.resolved_headers(session_id)
    if profile.api == "responses":
        adapter = ResponsesChatOpenAI
        protocol_kwargs = {
            "use_responses_api": True, "output_version": "responses/v1",
            **({"reasoning": {"effort": reasoning_effort}} if reasoning_effort is not None else {}),
        }
    elif profile.api == "chat_completions":
        adapter = ChatCompletionsChatOpenAI
        protocol_kwargs = {
            "use_responses_api": False, "stream_usage": True,
            **({"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {}),
        }
    else:
        raise ValueError(f"Unsupported model API: {profile.api}")
    transport = async_transport = None
    if http_proxy_mode == "auto":
        from agent.models.proxy import AutoHTTPTransport, auto_async_transport

        transport = AutoHTTPTransport(trust_env=trust_env)
        async_transport = auto_async_transport(httpx, trust_env=trust_env)
    model = adapter(
        model=profile.model, api_key=profile.api_key, base_url=profile.base_url,
        streaming=streaming, max_retries=profile.max_retries, timeout=timeout,
        # Idle gap between parsed chunks. Not a cap on the whole run, and SSE
        # keepalives do not reset it. timeout is the shared HTTP wait for the
        # first bytes, including response headers.
        stream_chunk_timeout=profile.stream_chunk_timeout,
        http_socket_options=(), http_client=httpx.Client(trust_env=trust_env, transport=transport),
        http_async_client=httpx.AsyncClient(trust_env=trust_env, transport=async_transport),
        default_headers=headers or None, **protocol_kwargs,
    )
    object.__setattr__(model, "_deep_agent_model_id", profile.id)
    object.__setattr__(model, "_deep_agent_session_id", session_id)
    if attachment_store is not None:
        model.set_attachment_store(attachment_store)
    if profile.context_window > 0:
        # deepagents reads this model profile to choose its 85% compaction
        # threshold and to check the request's input budget.
        model.profile = {**(model.profile or {}), "max_input_tokens": profile.context_window}
    return model
