"""Command execution, cancellation, bounded output, and execution logs."""

from __future__ import annotations

from codecs import IncrementalDecoder, getincrementaldecoder
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
import logging
import os
from pathlib import Path
import signal
import threading
import time
from typing import Any
import uuid

from deepagents.backends.protocol import ExecuteResponse

from agent.execution.policy import sandbox_workspace_root
from agent.execution.pool import PersistentSandbox, SandboxIsolationError, SandboxLostError, SandboxPool
from agent.redaction import SecretRef, StreamingSecretRedactor, replace_known_secrets
from agent.runtime.cancellation import (
    ToolOutputEmitter,
    emit_output_with,
    emit_tool_output,
    get_cancel_context,
    get_output_emitter,
)

LOG = logging.getLogger(__name__)
KILL_CONFIRM_SECONDS = 5.0
_TAIL_SNAPSHOT_MIN_INTERVAL = 0.05


def execution_metadata_dict(
    *, execution_id: str | None = None, running: bool = False, exit_code: int | None = None,
    termination_reason: str | None = None, truncated: bool = False, host_log_path: str | None = None,
    agent_log_path: str | None = None, log_error: str | None = None, max_output_bytes: int | None = None,
) -> dict[str, Any]:
    return {
        "execution_id": execution_id, "running": bool(running), "exit_code": exit_code,
        "termination_reason": termination_reason, "truncated": bool(truncated),
        "host_log_path": host_log_path, "agent_log_path": agent_log_path,
        "log_error": log_error, "max_output_bytes": max_output_bytes,
    }


@dataclass
class LocalExecuteResponse(ExecuteResponse):
    """Execute result carrying structured metadata and exact unread output for the UI."""

    host_log_path: str | None = None
    agent_log_path: str | None = None
    log_error: str | None = None
    termination_reason: str | None = None
    max_output_bytes: int | None = None
    execution_id: str | None = None
    running: bool = False
    output_delta: str | None = None

    @classmethod
    def from_metadata(cls, output: str, metadata: dict[str, Any], *, output_delta: str | None = None) -> LocalExecuteResponse:
        return cls(
            output, metadata["exit_code"], bool(metadata["truncated"]),
            host_log_path=metadata["host_log_path"], agent_log_path=metadata["agent_log_path"],
            log_error=metadata["log_error"], termination_reason=metadata["termination_reason"],
            max_output_bytes=metadata["max_output_bytes"], execution_id=metadata["execution_id"],
            running=bool(metadata["running"]), output_delta=output_delta,
        )


def execution_artifact_from_response(response: ExecuteResponse) -> dict[str, object]:
    artifact: dict[str, object] = execution_metadata_dict(
        execution_id=getattr(response, "execution_id", None),
        running=bool(getattr(response, "running", False)),
        exit_code=response.exit_code,
        termination_reason=getattr(response, "termination_reason", None),
        truncated=bool(response.truncated),
        host_log_path=getattr(response, "host_log_path", None),
        agent_log_path=getattr(response, "agent_log_path", None),
        log_error=getattr(response, "log_error", None),
        max_output_bytes=getattr(response, "max_output_bytes", None),
    )
    if isinstance(output_delta := getattr(response, "output_delta", None), str):
        artifact["output"] = output_delta
    return artifact


def _effective_timeout(requested: int | None, default: int | None) -> int | None:
    if requested is not None and requested <= 0:
        raise ValueError(f"timeout must be positive, got {requested}")
    return requested if requested is not None else default


def _create_exec_log(workspace: Path) -> tuple[int, int, str]:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    dir_fd = os.open(workspace, flags)
    try:
        for part in (".deep-agent", "logs", "exec"):
            try:
                os.mkdir(part, mode=0o700, dir_fd=dir_fd)
            except FileExistsError:
                pass
            child_fd = os.open(part, flags, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = child_fd
        name = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:12]}.log"
        file_fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dir_fd)
        return file_fd, dir_fd, name
    except Exception:
        os.close(dir_fd)
        raise


def _write_all(fd: int, data: bytes | bytearray) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("could not write command output log")
        view = view[written:]


def _decode_tail_snapshot(data: bytes) -> str:
    return getincrementaldecoder("utf-8")(errors="replace").decode(data)


class _ByteRingBuffer:
    """O(1)-amortized byte-bounded ring buffer coalescing small appends into 16 KiB blocks with zero memmove."""

    _BLOCK_SIZE = 16_384
    __slots__ = ("_chunks", "_head_offset", "_size", "_limit")

    def __init__(self, limit: int) -> None:
        self._chunks: deque[bytearray] = deque()
        self._head_offset = 0
        self._size = 0
        self._limit = max(0, limit)

    def __bool__(self) -> bool:
        return self._size > 0

    def clear(self) -> None:
        self._chunks.clear()
        self._head_offset = 0
        self._size = 0

    def append(self, data: bytes) -> None:
        if not data:
            return
        if (limit := self._limit) <= 0:
            self.clear()
            return
        n = len(data)
        if n >= limit:
            self._chunks.clear()
            self._chunks.append(bytearray(data[-limit:]))
            self._head_offset = 0
            self._size = limit
            return
        chunks = self._chunks
        if chunks and len(chunks[-1]) + n <= self._BLOCK_SIZE:
            chunks[-1].extend(data)
        else:
            chunks.append(bytearray(data))
        self._size += n
        excess = self._size - limit
        while excess > 0 and chunks:
            head = chunks[0]
            avail = len(head) - self._head_offset
            if avail <= excess:
                chunks.popleft()
                self._head_offset = 0
                self._size -= avail
                excess -= avail
            else:
                self._head_offset += excess
                self._size -= excess
                excess = 0

    def to_bytes(self, *, drop_utf8_head: bool = True) -> bytes:
        chunks = self._chunks
        if not chunks:
            return b""
        off = self._head_offset
        if len(chunks) == 1:
            raw = bytes(chunks[0][off:]) if off else bytes(chunks[0])
        elif off:
            raw = b"".join([chunks[0][off:], *(chunks[i] for i in range(1, len(chunks)))])
        else:
            raw = b"".join(chunks)
        if not drop_utf8_head or not raw:
            return raw
        idx, end = 0, min(3, len(raw))
        while idx < end and (raw[idx] & 0xC0) == 0x80:
            idx += 1
        return raw[idx:] if idx else raw

    def write_to_fd(self, fd: int) -> None:
        chunks = self._chunks
        if not chunks:
            return
        off = self._head_offset
        first = True
        for chunk in chunks:
            if first and off:
                _write_all(fd, memoryview(chunk)[off:])
            else:
                _write_all(fd, chunk)
            first = False


class _OutputCollector:
    """Merged stdout/stderr collector with O(N) ring buffer, overflow log, and throttled snapshots."""

    def __init__(
        self, *, tool_call_id: str, max_output_bytes: int, workspace_root: Path,
        emit: ToolOutputEmitter | None = None, execution_id: str = "", thread_id: str = "",
        redaction_provider: Callable[[], Iterable[SecretRef]] | None = None,
        expose_agent_log_path: bool = True,
    ) -> None:
        self.tool_call_id = tool_call_id
        self.max_output_bytes = max_output_bytes
        self.workspace_root = workspace_root
        self._emit = emit
        self.execution_id = execution_id
        self.thread_id = thread_id
        self._expose_agent_log_path = expose_agent_log_path
        self._redactor = StreamingSecretRedactor(redaction_provider) if redaction_provider is not None else None
        self.decoder: IncrementalDecoder = getincrementaldecoder("utf-8")(errors="replace")
        self._tail = _ByteRingBuffer(max_output_bytes)
        self._pending = _ByteRingBuffer(max_output_bytes)
        self.total_bytes = 0
        self.truncated = False
        self._lock = threading.RLock()
        self.log_fd: int | None = None
        self.log_directory_fd: int | None = None
        self.log_name: str | None = None
        self.log_error: str | None = None
        self._log_buf = bytearray()
        self._last_snapshot_at = 0.0
        self._snapshot_dirty = False

    def _emit_output(self, content: str, *, stream: str) -> None:
        if not content:
            return
        kw = {"stream": stream, "name": "execute", "thread_id": self.thread_id, "execution_id": self.execution_id}
        if self._emit is not None:
            emit_output_with(self._emit, self.tool_call_id, content, **kw)
        else:
            emit_tool_output(self.tool_call_id, content, **kw)

    def _flush_log_buf_locked(self) -> None:
        if self.log_fd is not None and self._log_buf:
            try:
                _write_all(self.log_fd, self._log_buf)
                self._log_buf.clear()
            except OSError as exc:
                self._log_buf.clear()
                self._discard_log(exc)

    def _discard_log(self, exc: OSError) -> None:
        self.log_error = f"{type(exc).__name__}: {exc}"
        self._log_buf.clear()
        if self.log_fd is not None:
            try:
                os.close(self.log_fd)
            except OSError:
                pass
            self.log_fd = None
        if self.log_directory_fd is not None and self.log_name is not None:
            try:
                os.unlink(self.log_name, dir_fd=self.log_directory_fd)
            except OSError:
                pass

    def _record_log_and_tail_locked(self, data: bytes) -> None:
        if not self.truncated and self.total_bytes + len(data) > self.max_output_bytes:
            self.truncated = True
            if self.log_fd is None and self.log_error is None:
                try:
                    self.log_fd, self.log_directory_fd, self.log_name = _create_exec_log(self.workspace_root)
                    self._tail.write_to_fd(self.log_fd)
                    self._log_buf.extend(data)
                    if len(self._log_buf) >= 65_536:
                        self._flush_log_buf_locked()
                except OSError as exc:
                    self._discard_log(exc)
        elif self.log_fd is not None:
            self._log_buf.extend(data)
            if len(self._log_buf) >= 65_536:
                self._flush_log_buf_locked()
        self.total_bytes += len(data)
        self._tail.append(data)

    def _maybe_emit_tail_snapshot_locked(self, *, force: bool = False) -> None:
        if not self.truncated:
            return
        now = time.monotonic()
        if not force and (now - self._last_snapshot_at) < _TAIL_SNAPSHOT_MIN_INTERVAL:
            self._snapshot_dirty = True
            return
        self._last_snapshot_at, self._snapshot_dirty = now, False
        self._emit_output(_decode_tail_snapshot(self._tail.to_bytes()), stream="tail_snapshot")

    def _ingest_safe_text_locked(self, safe_text: str, *, pre_encoded: bytes | None = None) -> None:
        if not safe_text:
            return
        safe_bytes = pre_encoded if pre_encoded is not None else safe_text.encode("utf-8")
        remaining, was_truncated = max(0, self.max_output_bytes - self.total_bytes), self.truncated
        self._record_log_and_tail_locked(safe_bytes)
        self._pending.append(safe_bytes)
        if remaining > 0:
            accepted = safe_text if remaining >= len(safe_bytes) else _decode_tail_snapshot(safe_bytes[:remaining])
            if accepted:
                self._emit_output(accepted, stream="merged")
        if self.truncated:
            self._maybe_emit_tail_snapshot_locked(force=not was_truncated)

    def append(self, raw: bytes) -> None:
        if not raw:
            return
        with self._lock:
            if self._redactor is not None:
                if raw.isascii() and not self.decoder.getstate()[0]:
                    decoded = raw.decode("ascii")
                    if (safe := self._redactor.feed(decoded)):
                        self._ingest_safe_text_locked(safe, pre_encoded=raw if safe is decoded else None)
                elif (decoded := self.decoder.decode(raw)) and (safe := self._redactor.feed(decoded)):
                    self._ingest_safe_text_locked(safe)
                return
            remaining, was_truncated = max(0, self.max_output_bytes - self.total_bytes), self.truncated
            accepted, overflow = (raw[:remaining] if remaining > 0 else b""), (raw[remaining:] if remaining < len(raw) else b"")
            self._record_log_and_tail_locked(raw)
            accepted_text = self.decoder.decode(accepted) if accepted else ""
            if accepted_text:
                self._pending.append(accepted_text.encode("utf-8"))
            if overflow and (overflow_text := self.decoder.decode(overflow)):
                self._pending.append(overflow_text.encode("utf-8"))
            if accepted_text:
                self._emit_output(accepted_text, stream="merged")
            if self.truncated:
                self._maybe_emit_tail_snapshot_locked(force=not was_truncated)

    def flush(self) -> None:
        with self._lock:
            tail = self.decoder.decode(b"", final=True)
            if self._redactor is not None:
                if (safe := (self._redactor.feed(tail) if tail else "") + self._redactor.flush()):
                    self._ingest_safe_text_locked(safe)
            elif tail:
                tail_bytes = tail.encode("utf-8")
                self._record_log_and_tail_locked(tail_bytes)
                self._pending.append(tail_bytes)
                if not self.truncated:
                    self._emit_output(tail, stream="merged")
                else:
                    self._snapshot_dirty = True
            self._flush_log_buf_locked()
            if self._snapshot_dirty:
                self._maybe_emit_tail_snapshot_locked(force=True)

    def take_pending(self) -> str:
        with self._lock:
            if not self._pending:
                return ""
            text = _decode_tail_snapshot(self._pending.to_bytes())
            self._pending.clear()
            return text

    def tail_text(self) -> str:
        with self._lock:
            return _decode_tail_snapshot(self._tail.to_bytes()) if self._tail else ""

    def log_metadata(self) -> dict[str, Any]:
        with self._lock:
            truncated, log_error, log_name, max_bytes = self.truncated, self.log_error, self.log_name, self.max_output_bytes
        host_log = agent_log = None
        if truncated and log_error is None and log_name is not None:
            rel = Path(".deep-agent/logs/exec") / log_name
            host_log = str(self.workspace_root / rel)
            agent_log = f"{sandbox_workspace_root(self.workspace_root)}/{rel.as_posix()}" if self._expose_agent_log_path else None
        return {
            "truncated": truncated, "host_log_path": host_log, "agent_log_path": agent_log,
            "log_error": log_error, "max_output_bytes": max_bytes,
        }

    def truncation_detail(self) -> str | None:
        meta = self.log_metadata()
        if not meta["truncated"]:
            return None
        detail = f"Output truncated: showing the last {meta['max_output_bytes']} bytes."
        if meta["log_error"] is not None:
            detail += f"\nFull output could not be saved: {meta['log_error']}"
        elif meta["host_log_path"] is not None and meta["agent_log_path"] is not None:
            detail += f"\nFull output saved to: {meta['host_log_path']}\nAgent path: {meta['agent_log_path']}"
        elif meta["host_log_path"] is not None:
            detail += f"\nFull output saved locally to: {meta['host_log_path']}"
        return detail

    def close(self) -> None:
        with self._lock:
            self._flush_log_buf_locked()
            if self.log_fd is not None:
                try:
                    os.fsync(self.log_fd)
                    os.close(self.log_fd)
                    self.log_fd = None
                except OSError as exc:
                    self._discard_log(exc)
            if self.log_directory_fd is not None:
                os.close(self.log_directory_fd)
                self.log_directory_fd = None


def format_terminal_output(
    body: str, *, exit_code: int, termination_reason: str | None, timeout: int | None = None,
    failure: str | None = None, spawn_error: str | None = None, unread_only: bool = False,
    truncation_detail: str | None = None,
) -> str:
    if termination_reason == "spawn_error":
        return f"Error executing command ({spawn_error})"
    if unread_only:
        output = body.rstrip() if body.strip() else "<no new output>"
    else:
        output = f"{body}\n\n[{truncation_detail}]" if truncation_detail is not None else body
    if termination_reason == "cancelled":
        return f"{output.rstrip()}\n\nCancelled by user.".strip()
    if termination_reason == "timeout":
        return f"{output.rstrip()}\n\nError: Command timed out after {timeout} seconds.".strip()
    if termination_reason == "sandbox_lost":
        return f"{output.rstrip()}\n\nError: {failure}".strip()
    if not unread_only and not output:
        output = "<no output>"
    return f"{output.rstrip()}\n\nExit code: {exit_code}" if exit_code != 0 else output


def _run_in_sandbox(
    pool: SandboxPool, sandbox: PersistentSandbox, command: str, *, timeout: int | None,
    max_output_bytes: int, workspace: Path, yield_time: float | None = None, stdin_mode: str = "none",
    network: bool = False, sandbox_mode: str = "restricted",
    secret_refs: Sequence[str] | None = None,
    sandbox_env_provider: Callable[[str, tuple[str, ...]], dict[str, str]] | None = None,
    redaction_provider: Callable[[], Iterable[SecretRef]] | None = None,
    redaction_hold_hooks: tuple[Callable[[], None], Callable[[], Any]] | None = None,
) -> ExecuteResponse:
    from agent.execution.lifecycle import CommandSession
    from agent.execution.ownership import execution_thread_id, root_session_id

    if yield_time is not None and yield_time < 0:
        raise ValueError(f"yield_time must be non-negative, got {yield_time}")
    mode = stdin_mode if stdin_mode in {"none", "pipe", "pty"} else "none"
    thread_id, session_root = execution_thread_id(), root_session_id()

    refs: tuple[str, ...] = ()
    if secret_refs:
        cleaned: list[str] = []
        seen_refs: set[str] = set()
        for raw_ref in secret_refs:
            if not isinstance(raw_ref, str) or not raw_ref.strip():
                return LocalExecuteResponse(
                    f"Error: Invalid credential reference in secret_refs: {raw_ref!r}",
                    1, False, termination_reason="spawn_error",
                )
            ref = raw_ref.strip()
            if ref not in seen_refs:
                seen_refs.add(ref)
                cleaned.append(ref)
        refs = tuple(cleaned)

    extra_env: dict[str, str] = {}
    if refs:
        if sandbox_env_provider is None:
            return LocalExecuteResponse(
                "Error: Sandbox credential injection is not available for this execution backend.",
                1, False, termination_reason="spawn_error",
            )
        try:
            extra_env = dict(sandbox_env_provider(session_root, refs))
        except (PermissionError, ValueError, OSError) as exc:
            return LocalExecuteResponse(f"Error: {exc}", 1, False, termination_reason="spawn_error")
    pinned = [SecretRef(name=k, value=v, raw=False) for k, v in extra_env.items() if k and v]
    if redaction_provider is not None:
        try:
            pinned.extend(i for i in redaction_provider() if isinstance(i, SecretRef) and i.value)
        except Exception:  # noqa: BLE001
            pass
    pinned_refs = tuple(pinned)

    effective_redactor: Callable[[], Iterable[SecretRef]] | None = None
    if pinned_refs or redaction_provider is not None:
        def _effective_refs(_p=pinned_refs, _d=redaction_provider) -> tuple[SecretRef, ...]:
            if _d is None:
                return _p
            try:
                dyn = tuple(_d())
            except Exception:  # noqa: BLE001
                return _p
            return ((*_p, *dyn) if _p else dyn) if dyn else _p
        effective_redactor = _effective_refs

    safe_command = replace_known_secrets(command, pinned_refs) if pinned_refs else command
    ctx, emit = get_cancel_context(), get_output_emitter()
    tool_call_id = ctx.tool_call_id if ctx is not None else ""
    acquire_hold, release_hold = redaction_hold_hooks if redaction_hold_hooks is not None else (None, None)
    hold_acquired = False
    if acquire_hold is not None:
        acquire_hold()
        hold_acquired = True

    def _build_session(handle):
        collector = _OutputCollector(
            tool_call_id=tool_call_id, max_output_bytes=max_output_bytes, workspace_root=workspace,
            emit=emit, execution_id=handle.execution_id, thread_id=thread_id, redaction_provider=effective_redactor,
            expose_agent_log_path=sandbox_mode != "remote-ssh",
        )
        return CommandSession(
            handle=handle, pool=pool, collector=collector, thread_id=thread_id, timeout=timeout,
            deadline=time.monotonic() + timeout if timeout is not None else None, network=network,
            tool_call_id=tool_call_id, sandbox_mode=sandbox_mode, command=safe_command[:200],
            root_session_id=session_root, has_injected_secrets=bool(extra_env), emit=emit,
            cancel_context=ctx, on_release_redaction_hold=release_hold if hold_acquired else None,
        )

    try:
        session = sandbox.launch_isolated_command(
            pool, root_session_id=session_root, has_secrets=bool(extra_env), command=command,
            stdin_mode=mode, env=extra_env or None, build_session=_build_session,
        )
    except SandboxIsolationError as exc:
        if hold_acquired and release_hold is not None:
            release_hold()
        return LocalExecuteResponse(f"Error: {exc}.", 1, False, termination_reason="spawn_error")
    except SandboxLostError as exc:
        if hold_acquired and release_hold is not None:
            release_hold()
        pool.discard(sandbox, str(exc))
        return LocalExecuteResponse(f"Error: sandbox is unavailable ({exc}). The command was not run.", 125, False, termination_reason="sandbox_lost")
    except BaseException:
        if hold_acquired and release_hold is not None:
            release_hold()
        raise

    yield_deadline = time.monotonic() + yield_time if yield_time is not None else None
    try:
        response = session.wait_until(yield_deadline)
        if not response.running:
            session.mark_result_consumed()
        return response
    finally:
        session.detach_cancel_context()


def _kill_process_group_pid(pid: int | None) -> None:
    if pid:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
