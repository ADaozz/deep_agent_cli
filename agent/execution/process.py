"""Command execution, cancellation, bounded output and execution logs."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from codecs import IncrementalDecoder, getincrementaldecoder
from dataclasses import dataclass
from datetime import datetime
import logging
import os
from pathlib import Path
import selectors
import signal
import subprocess
import threading
import time
from typing import Any
import uuid

from deepagents.backends.protocol import ExecuteResponse

from agent.redaction import SecretRef, StreamingSecretRedactor, replace_known_secrets

from agent.runtime.cancellation import (
    ToolOutputEmitter,
    emit_output_with,
    emit_tool_output,
    get_cancel_context,
    get_output_emitter,
)
from agent.execution.pool import PersistentSandbox, SandboxIsolationError, SandboxLostError, SandboxPool
from agent.execution.policy import sandbox_workspace_root
from agent.execution.service_observation import OWNER_VARIABLE, begin_command, end_command


LOG = logging.getLogger(__name__)
KILL_CONFIRM_SECONDS = 5.0

def execution_metadata_dict(
    *,
    execution_id: str | None = None,
    running: bool = False,
    exit_code: int | None = None,
    termination_reason: str | None = None,
    truncated: bool = False,
    host_log_path: str | None = None,
    agent_log_path: str | None = None,
    log_error: str | None = None,
    max_output_bytes: int | None = None,
) -> dict[str, Any]:
    """Canonical structured execution metadata shared by CommandSession, tools, and TUI."""
    return {
        "execution_id": execution_id,
        "running": bool(running),
        "exit_code": exit_code,
        "termination_reason": termination_reason,
        "truncated": bool(truncated),
        "host_log_path": host_log_path,
        "agent_log_path": agent_log_path,
        "log_error": log_error,
        "max_output_bytes": max_output_bytes,
    }


@dataclass
class LocalExecuteResponse(ExecuteResponse):
    """execute 结果，附带 UI ToolMessage artifact 所需的本地元数据。"""

    host_log_path: str | None = None
    agent_log_path: str | None = None
    log_error: str | None = None
    termination_reason: str | None = None
    max_output_bytes: int | None = None
    execution_id: str | None = None
    running: bool = False
    # Exact unread output for this call, separate from the model-visible formatted
    # ``output``. Artifact consumers (live TUI + history restore) use this raw text.
    output_delta: str | None = None

    @classmethod
    def from_metadata(
        cls,
        output: str,
        metadata: dict[str, Any],
        *,
        output_delta: str | None = None,
    ) -> "LocalExecuteResponse":
        return cls(
            output,
            metadata["exit_code"],
            bool(metadata["truncated"]),
            host_log_path=metadata["host_log_path"],
            agent_log_path=metadata["agent_log_path"],
            log_error=metadata["log_error"],
            termination_reason=metadata["termination_reason"],
            max_output_bytes=metadata["max_output_bytes"],
            execution_id=metadata["execution_id"],
            running=bool(metadata["running"]),
            output_delta=output_delta,
        )


def execution_artifact_from_response(response: ExecuteResponse) -> dict[str, object]:
    """Derive a ToolMessage artifact from any ExecuteResponse using the canonical schema."""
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
    output_delta = getattr(response, "output_delta", None)
    if isinstance(output_delta, str):
        artifact["output"] = output_delta
    return artifact


def _effective_timeout(requested: int | None, default: int | None) -> int | None:
    """An explicit per-command timeout overrides the sandbox default."""
    if requested is not None and requested <= 0:
        raise ValueError(f"timeout must be positive, got {requested}")
    return requested if requested is not None else default


def _create_exec_log(workspace: Path) -> tuple[int, int, str]:
    """在工作区下创建私有日志，不跟随目录符号链接。"""
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory_fd = os.open(workspace, directory_flags)
    try:
        for part in (".deep-agent", "logs", "exec"):
            try:
                os.mkdir(part, mode=0o700, dir_fd=directory_fd)
            except FileExistsError:
                pass
            child_fd = os.open(part, directory_flags, dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = child_fd
        name = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:12]}.log"
        file_fd = os.open(
            name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600, dir_fd=directory_fd,
        )
        return file_fd, directory_fd, name
    except Exception:
        os.close(directory_fd)
        raise


def _write_all(fd: int, data: bytes | bytearray) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("could not write command output log")
        view = view[written:]


def _drop_partial_character_head(data: bytearray) -> None:
    """丢掉窗口裁剪后留在头部的 UTF-8 续字节。

    ``del data[:-max]`` 可能把多字节字符拦腰切断；头部残留的续字节会在每次
    快照和最终尾巴里都解码成 U+FFFD。
    """
    head = 0
    while head < len(data) and (data[head] & 0xC0) == 0x80:
        head += 1
    del data[:head]


def _decode_tail_snapshot(data: bytes) -> str:
    """解码滚动尾巴，避免把被截断的字符闪成乱码。

    非最终的增量解码会把末尾不完整的多字节字符留在缓冲里，而不是立刻替换成
    U+FFFD；下一块数据补全后，下一次快照就会显示完整字符。
    """
    return getincrementaldecoder("utf-8")(errors="replace").decode(data)


_TAIL_SNAPSHOT_MIN_INTERVAL = 0.05


class _ByteRingBuffer:
    """O(1)-amortized byte-bounded ring buffer avoiding O(N) bytearray front-memmoves."""

    __slots__ = ("_chunks", "_size", "_limit")

    def __init__(self, limit: int) -> None:
        self._chunks: deque[bytes] = deque()
        self._size = 0
        self._limit = max(0, limit)

    def __bool__(self) -> bool:
        return self._size > 0

    def clear(self) -> None:
        self._chunks.clear()
        self._size = 0

    def append(self, data: bytes) -> None:
        if not data:
            return
        limit = self._limit
        if limit <= 0:
            self.clear()
            return
        n = len(data)
        if n >= limit:
            self._chunks.clear()
            self._chunks.append(data[-limit:])
            self._size = limit
            return
        self._chunks.append(data)
        self._size += n
        excess = self._size - limit
        while excess > 0 and self._chunks:
            head = self._chunks[0]
            hlen = len(head)
            if hlen <= excess:
                self._chunks.popleft()
                self._size -= hlen
                excess -= hlen
            else:
                self._chunks[0] = head[excess:]
                self._size -= excess
                excess = 0

    def to_bytes(self, *, drop_utf8_head: bool = True) -> bytes:
        if not self._chunks:
            return b""
        raw = self._chunks[0] if len(self._chunks) == 1 else b"".join(self._chunks)
        if not drop_utf8_head or not raw:
            return raw
        idx = 0
        end = min(3, len(raw))
        while idx < end and (raw[idx] & 0xC0) == 0x80:
            idx += 1
        return raw[idx:] if idx else raw

    def write_to_fd(self, fd: int) -> None:
        for chunk in self._chunks:
            _write_all(fd, chunk)


class _OutputCollector:
    """收集一条命令合并后的 stdout/stderr：O(N) 环形缓冲、超限落盘与节流快照。"""

    def __init__(
        self,
        *,
        tool_call_id: str,
        max_output_bytes: int,
        workspace_root: Path,
        emit: ToolOutputEmitter | None = None,
        execution_id: str = "",
        thread_id: str = "",
        redaction_provider: Callable[[], Iterable[SecretRef]] | None = None,
    ) -> None:
        self.tool_call_id = tool_call_id
        self.max_output_bytes = max_output_bytes
        self.workspace_root = workspace_root
        self._emit = emit
        self.execution_id = execution_id
        self.thread_id = thread_id
        self._redactor = StreamingSecretRedactor(redaction_provider) if redaction_provider is not None else None
        self.decoder: IncrementalDecoder = getincrementaldecoder("utf-8")(errors="replace")
        self._tail = _ByteRingBuffer(max_output_bytes)
        self.total_bytes = 0
        self.truncated = False
        self._pending = _ByteRingBuffer(max_output_bytes)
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
        if self._emit is not None:
            emit_output_with(
                self._emit,
                self.tool_call_id,
                content,
                stream=stream,
                name="execute",
                thread_id=self.thread_id,
                execution_id=self.execution_id,
            )
        else:
            emit_tool_output(
                self.tool_call_id,
                content,
                stream=stream,
                name="execute",
                thread_id=self.thread_id,
                execution_id=self.execution_id,
            )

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
        max_output_bytes = self.max_output_bytes
        if not self.truncated and self.total_bytes + len(data) > max_output_bytes:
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
        self._last_snapshot_at = now
        self._snapshot_dirty = False
        current_tail = _decode_tail_snapshot(self._tail.to_bytes())
        self._emit_output(current_tail, stream="tail_snapshot")

    def _ingest_safe_text_locked(self, safe_text: str) -> None:
        """Write already-redacted text to log, rolling tail, unread window, and UI stream."""
        if not safe_text:
            return
        safe_bytes = safe_text.encode("utf-8")
        remaining = max(0, self.max_output_bytes - self.total_bytes)
        was_truncated = self.truncated
        self._record_log_and_tail_locked(safe_bytes)
        self._pending.append(safe_bytes)
        if remaining > 0:
            accepted_text = (
                safe_text if remaining >= len(safe_bytes) else _decode_tail_snapshot(safe_bytes[:remaining])
            )
            if accepted_text:
                self._emit_output(accepted_text, stream="merged")
        if self.truncated:
            self._maybe_emit_tail_snapshot_locked(force=not was_truncated)

    def append(self, raw: bytes) -> None:
        if not raw:
            return
        with self._lock:
            if self._redactor is not None:
                decoded = self.decoder.decode(raw)
                if decoded:
                    safe_text = self._redactor.feed(decoded)
                    if safe_text:
                        self._ingest_safe_text_locked(safe_text)
                return
            remaining = max(0, self.max_output_bytes - self.total_bytes)
            was_truncated = self.truncated
            accepted = raw[:remaining] if remaining > 0 else b""
            overflow = raw[remaining:] if remaining < len(raw) else b""
            self._record_log_and_tail_locked(raw)
            accepted_text = self.decoder.decode(accepted) if accepted else ""
            if accepted_text:
                self._pending.append(accepted_text.encode("utf-8"))
            overflow_text = self.decoder.decode(overflow) if overflow else ""
            if overflow_text:
                self._pending.append(overflow_text.encode("utf-8"))
            if accepted_text:
                self._emit_output(accepted_text, stream="merged")
            if self.truncated:
                self._maybe_emit_tail_snapshot_locked(force=not was_truncated)

    def flush(self) -> None:
        """刷新解码器、流式脱敏尾部缓冲与截断快照，处理末尾不完整的多字节序列。"""
        with self._lock:
            tail = self.decoder.decode(b"", final=True)
            if self._redactor is not None:
                safe_text = (self._redactor.feed(tail) if tail else "") + self._redactor.flush()
                if safe_text:
                    self._ingest_safe_text_locked(safe_text)
                self._flush_log_buf_locked()
                if self._snapshot_dirty:
                    self._maybe_emit_tail_snapshot_locked(force=True)
                return
            if tail:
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
        """Return and clear decoded text produced since the previous take (UTF-8 byte bounded)."""
        with self._lock:
            if not self._pending:
                return ""
            text = _decode_tail_snapshot(self._pending.to_bytes())
            self._pending.clear()
            return text

    def tail_text(self) -> str:
        """Return the bounded rolling tail decoded safely as UTF-8."""
        with self._lock:
            return _decode_tail_snapshot(self._tail.to_bytes()) if self._tail else ""

    def log_metadata(self) -> dict[str, Any]:
        """Return unified truncation and log-path metadata without judging exit status."""
        with self._lock:
            truncated = self.truncated
            log_error = self.log_error
            log_name = self.log_name
            max_output_bytes = self.max_output_bytes
        host_log_path: str | None = None
        agent_log_path: str | None = None
        if truncated and log_error is None and log_name is not None:
            relative_log_path = Path(".deep-agent/logs/exec") / log_name
            host_log_path = str(self.workspace_root / relative_log_path)
            agent_log_path = f"{sandbox_workspace_root(self.workspace_root)}/{relative_log_path.as_posix()}"
        return {
            "truncated": truncated,
            "host_log_path": host_log_path,
            "agent_log_path": agent_log_path,
            "log_error": log_error,
            "max_output_bytes": max_output_bytes,
        }

    def truncation_detail(self) -> str | None:
        """Return the bounded truncation footer text when output was truncated."""
        meta = self.log_metadata()
        if not meta["truncated"]:
            return None
        detail = f"Output truncated: showing the last {meta['max_output_bytes']} bytes."
        if meta["log_error"] is not None:
            detail += f"\nFull output could not be saved: {meta['log_error']}"
        elif meta["host_log_path"] is not None and meta["agent_log_path"] is not None:
            detail += f"\nFull output saved to: {meta['host_log_path']}"
            detail += f"\nAgent path: {meta['agent_log_path']}"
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
    body: str,
    *,
    exit_code: int,
    termination_reason: str | None,
    timeout: int | None = None,
    failure: str | None = None,
    spawn_error: str | None = None,
    unread_only: bool = False,
    truncation_detail: str | None = None,
) -> str:
    """Format terminal output text from an already-decided exit_code and termination_reason."""
    if termination_reason == "spawn_error":
        return f"Error executing command ({spawn_error})"
    if unread_only:
        output = body.rstrip() if body.strip() else "<no new output>"
    else:
        output = body
        if truncation_detail is not None:
            output = f"{output}\n\n[{truncation_detail}]"
    if termination_reason == "cancelled":
        return f"{output.rstrip()}\n\nCancelled by user.".strip()
    if termination_reason == "timeout":
        return f"{output.rstrip()}\n\nError: Command timed out after {timeout} seconds.".strip()
    if termination_reason == "sandbox_lost":
        return f"{output.rstrip()}\n\nError: {failure}".strip()
    if not unread_only and not output:
        output = "<no output>"
    if exit_code != 0:
        output = f"{output.rstrip()}\n\nExit code: {exit_code}"
    return output


def _run_process(
    command: list[str] | str,
    *,
    timeout: int | None,
    max_output_bytes: int,
    workspace: Path | None = None,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    shell: bool = False,
) -> ExecuteResponse:
    ctx = get_cancel_context()
    tool_call_id = ctx.tool_call_id if ctx is not None else ""
    owner = begin_command()
    try:
        process = subprocess.Popen(  # noqa: S603
            command,
            shell=shell,
            executable="/bin/sh" if shell else None,
            cwd=str(cwd) if cwd else None,
            env={**(os.environ if env is None else env), OWNER_VARIABLE: owner},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
            start_new_session=True,
        )
    except Exception as exc:  # noqa: BLE001
        end_command(owner)
        return LocalExecuteResponse(
            f"Error executing command ({type(exc).__name__}): {exc}", 1, False,
            termination_reason="spawn_error",
        )

    if ctx is not None:
        ctx.register_process(process)

    deadline = time.monotonic() + timeout if timeout is not None else None
    cancelled = False
    timed_out = False
    collector = _OutputCollector(
        tool_call_id=tool_call_id, max_output_bytes=max_output_bytes,
        workspace_root=(workspace or cwd or Path.cwd()).resolve(),
    )
    post_exit_idle_since: float | None = None

    assert process.stdout is not None
    assert process.stderr is not None
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ, "stdout")
    selector.register(process.stderr, selectors.EVENT_READ, "stderr")

    try:
        while True:
            if ctx is not None and ctx.cancelled:
                cancelled = True
                _kill_process_group_pid(process.pid)
            elif deadline is not None and not cancelled and time.monotonic() >= deadline:
                timed_out = True
                _kill_process_group_pid(process.pid)
            now = time.monotonic()
            stopping = cancelled or timed_out or process.poll() is not None
            if stopping:
                if not selector.get_map():
                    break
                if post_exit_idle_since is None:
                    post_exit_idle_since = now
                if now - post_exit_idle_since >= 0.1:
                    break
            wait = 0.1
            if deadline is not None and not cancelled and not timed_out:
                wait = max(0.0, min(0.1, deadline - now))
            if post_exit_idle_since is not None:
                wait = min(wait, max(0.0, 0.1 - (now - post_exit_idle_since)))
            if selector.get_map():
                events = selector.select(timeout=wait)
            else:
                time.sleep(wait)
                events = []
            if not events:
                if stopping and not selector.get_map():
                    break
                continue
            for key, _mask in events:
                try:
                    chunk = key.fileobj.read1(4096)  # type: ignore[union-attr]
                except Exception:  # noqa: BLE001
                    chunk = b""
                if chunk:
                    collector.append(chunk)
                    if stopping or process.poll() is not None:
                        post_exit_idle_since = time.monotonic()
                else:
                    try:
                        selector.unregister(key.fileobj)
                    except Exception:  # noqa: BLE001
                        pass
            if (cancelled or timed_out or process.poll() is not None) and not selector.get_map():
                break
        collector.flush()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            _kill_process_group_pid(process.pid)
            process.wait(timeout=1)
    finally:
        end_command(owner)
        selector.close()
        process.stdout.close()
        process.stderr.close()
        if ctx is not None:
            ctx.clear_process()
        collector.close()

    is_cancelled = cancelled or (ctx is not None and ctx.cancelled)
    if is_cancelled:
        exit_code, reason = 130, "cancelled"
    elif timed_out:
        exit_code, reason = 124, "timeout"
    else:
        exit_code, reason = int(process.returncode or 0), None
    meta = collector.log_metadata()
    output = format_terminal_output(
        collector.tail_text(),
        exit_code=exit_code,
        termination_reason=reason,
        timeout=timeout,
        unread_only=False,
        truncation_detail=collector.truncation_detail(),
    )
    return LocalExecuteResponse(
        output, exit_code, meta["truncated"],
        host_log_path=meta["host_log_path"],
        agent_log_path=meta["agent_log_path"],
        log_error=meta["log_error"],
        termination_reason=reason,
        max_output_bytes=meta["max_output_bytes"],
        output_delta=collector.tail_text(),
    )


def _run_in_sandbox(
    pool: SandboxPool,
    sandbox: PersistentSandbox,
    command: str,
    *,
    timeout: int | None,
    max_output_bytes: int,
    workspace: Path,
    yield_time: float | None = None,
    stdin_mode: str = "none",
    network: bool = False,
    sandbox_mode: str = "restricted",
    sandbox_env_provider: Callable[[str], dict[str, str]] | None = None,
    redaction_provider: Callable[[], Iterable[SecretRef]] | None = None,
    redaction_hold_hooks: tuple[Callable[[], None], Callable[[], Any]] | None = None,
) -> ExecuteResponse:
    """在持久沙箱里为一条命令启动新的 shell。

    取消和超时只杀掉该命令的进程组。Worker 若未及时确认 kill，视为已损坏，
    下一次 execute 会换新沙箱；本条命令不会重发。

    ``yield_time`` 为秒：到期后返回 ``execution_id`` 与当前输出，进程继续运行。
    同步与 yield 都只等待 ``CommandSession`` 状态；事件由后台 pump 独占消费。
    """
    from agent.execution.lifecycle import CommandSession
    from agent.execution.ownership import execution_thread_id, root_session_id

    if yield_time is not None and yield_time < 0:
        raise ValueError(f"yield_time must be non-negative, got {yield_time}")
    mode = stdin_mode if stdin_mode in {"none", "pipe", "pty"} else "none"
    thread_id = execution_thread_id()
    session_root = root_session_id()
    extra_env = (
        sandbox_env_provider(session_root)
        if sandbox_env_provider is not None and session_root
        else {}
    )
    # Pin injected credentials + start-time known refs on this execution so later
    # store read errors, deletion, or rotation never drop redaction for this process.
    pinned_list: list[SecretRef] = [
        SecretRef(name=k, value=v, raw=False) for k, v in extra_env.items() if k and v
    ]
    if redaction_provider is not None:
        try:
            for item in redaction_provider():
                if isinstance(item, SecretRef) and item.value:
                    pinned_list.append(item)
        except Exception:  # noqa: BLE001
            pass
    pinned_refs: tuple[SecretRef, ...] = tuple(pinned_list)

    effective_redactor: Callable[[], Iterable[SecretRef]] | None
    if pinned_refs or redaction_provider is not None:
        def _effective_refs(
            _pinned: tuple[SecretRef, ...] = pinned_refs,
            _dynamic: Callable[[], Iterable[SecretRef]] | None = redaction_provider,
        ) -> tuple[SecretRef, ...]:
            if _dynamic is None:
                return _pinned
            try:
                dyn = tuple(_dynamic())
            except Exception:  # noqa: BLE001
                return _pinned
            if not dyn:
                return _pinned
            return (*_pinned, *dyn) if _pinned else dyn
        effective_redactor = _effective_refs
    else:
        effective_redactor = None

    safe_command = replace_known_secrets(command, pinned_refs) if pinned_refs else command
    ctx = get_cancel_context()
    tool_call_id = ctx.tool_call_id if ctx is not None else ""
    emit = get_output_emitter()

    acquire_hold = redaction_hold_hooks[0] if redaction_hold_hooks is not None else None
    release_hold = redaction_hold_hooks[1] if redaction_hold_hooks is not None else None
    hold_acquired = False
    if acquire_hold is not None:
        acquire_hold()
        hold_acquired = True

    def _build_session(handle):
        collector = _OutputCollector(
            tool_call_id=tool_call_id,
            max_output_bytes=max_output_bytes,
            workspace_root=workspace,
            emit=emit,
            execution_id=handle.execution_id,
            thread_id=thread_id,
            redaction_provider=effective_redactor,
        )
        return CommandSession(
            handle=handle,
            pool=pool,
            collector=collector,
            thread_id=thread_id,
            timeout=timeout,
            deadline=time.monotonic() + timeout if timeout is not None else None,
            network=network,
            tool_call_id=tool_call_id,
            sandbox_mode=sandbox_mode,
            command=safe_command[:200],
            root_session_id=session_root,
            has_injected_secrets=bool(extra_env),
            emit=emit,
            cancel_context=ctx,
            on_release_redaction_hold=release_hold if hold_acquired else None,
        )

    try:
        session = sandbox.launch_isolated_command(
            pool,
            root_session_id=session_root,
            has_secrets=bool(extra_env),
            command=command,
            stdin_mode=mode,
            env=extra_env or None,
            build_session=_build_session,
        )
    except SandboxIsolationError as exc:
        if hold_acquired and release_hold is not None:
            release_hold()
        return LocalExecuteResponse(
            f"Error: {exc}.",
            1,
            False,
            termination_reason="spawn_error",
        )
    except SandboxLostError as exc:
        if hold_acquired and release_hold is not None:
            release_hold()
        pool.discard(sandbox, str(exc))
        return LocalExecuteResponse(
            f"Error: sandbox is unavailable ({exc}). The command was not run.", 125, False,
            termination_reason="sandbox_lost",
        )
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
    if not pid:
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
