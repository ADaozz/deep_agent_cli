"""Lazy offline and online Bubblewrap instances reused across sessions in one Runner."""

from __future__ import annotations

import atexit
import base64
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
import io
import itertools
import json
import logging
import os
import queue
import signal
import subprocess
import threading
import time
from typing import Any, Callable, TypeVar
import uuid
import weakref

from agent.execution.service_observation import begin_command, end_command

LOG = logging.getLogger(__name__)
T = TypeVar("T")

START_TIMEOUT_SECONDS = 15.0
STOP_TIMEOUT_SECONDS = 2.0
_STDERR_LIMIT = 8192
_EVENT_QUEUE_SIZE = 256
_STDIN_MODES = frozenset({"none", "pipe", "pty"})


class SandboxStartError(RuntimeError):
    """Bubblewrap or sandbox worker failed to start."""


class SandboxLostError(RuntimeError):
    """Sandbox worker failed; in-flight commands must not be retried automatically."""


class SandboxIsolationError(PermissionError):
    """Refuses sharing or injecting credentials across sessions in the same PID namespace."""


class StdinWriteUncertainError(TimeoutError):
    """stdin write outcome is uncertain (ACK timeout, partial write, or lost worker)."""

    def __init__(self, write_id: str, message: str, *, written_bytes: int | None = None) -> None:
        super().__init__(message)
        self.write_id = write_id
        self.written_bytes = written_bytes


@dataclass
class _PendingWriteAck:
    event: threading.Event = field(default_factory=threading.Event)
    ok: bool = False
    error: str = ""
    written: int = 0
    uncertain: bool = False


class _Launcher:
    """Spawn all Bubblewrap processes from one resident thread for PR_SET_PDEATHSIG safety."""

    def __init__(self) -> None:
        self._jobs: queue.SimpleQueue[tuple[Callable[[], Any], Future]] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def call(self, fn: Callable[[], T]) -> T:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="deep-agent-sandbox-launcher", daemon=True)
                self._thread.start()
        future: Future = Future()
        self._jobs.put((fn, future))
        return future.result()

    def _loop(self) -> None:
        while True:
            fn, future = self._jobs.get()
            try:
                future.set_result(fn())
            except BaseException as exc:  # noqa: BLE001
                future.set_exception(exc)


_LAUNCHER = _Launcher()


class RemoteCommand:
    """Host-side handle for one command running inside a persistent sandbox."""

    def __init__(self, sandbox: PersistentSandbox, request_id: int, *, stdin_mode: str = "none", generation: int = 0) -> None:
        self.sandbox = sandbox
        self.request_id = request_id
        self.stdin_mode = stdin_mode if stdin_mode in _STDIN_MODES else "none"
        self.generation = generation
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.released = False
        self.kill_requested = False
        self.owner_token = ""
        self._write_lock = threading.Lock()
        self._ack_lock = threading.Lock()
        self._write_ids = itertools.count(1)
        self._pending_acks: dict[str, _PendingWriteAck] = {}

    @property
    def execution_id(self) -> str:
        return f"{self.sandbox.id}:{self.generation}:{self.request_id}"

    def kill(self) -> None:
        self.kill_requested = True
        try:
            self.sandbox._send({"op": "kill", "id": self.request_id})
        except SandboxLostError:
            pass

    cancel_execution = kill

    def _require_open(self) -> None:
        if self.released or self.sandbox.lost_reason is not None:
            raise OSError(self.sandbox.lost_reason or "execution has finished")

    def interrupt(self, *, timeout: float = 15.0) -> None:
        """Send PTY Ctrl+C (VINTR) with priority ACK, without waiting on ``_write_lock``."""
        if self.stdin_mode != "pty":
            raise ValueError("interrupt requires pty stdin mode")
        self._require_open()
        write_id = f"{self.request_id}-int-{next(self._write_ids)}"
        self._send_with_ack({"op": "interrupt", "id": self.request_id, "write_id": write_id}, write_id=write_id, timeout=timeout, action="interrupt")

    def _send_with_ack(
        self, message: dict[str, Any], *, write_id: str, timeout: float, action: str, sent_bytes: int | None = None,
    ) -> None:
        pending = _PendingWriteAck()
        with self._ack_lock:
            if self.released or self.sandbox.lost_reason is not None:
                raise OSError(self.sandbox.lost_reason or "execution has finished")
            self._pending_acks[write_id] = pending
        try:
            self.sandbox._send(message)
        except SandboxLostError as exc:
            with self._ack_lock:
                self._pending_acks.pop(write_id, None)
            raise OSError(str(exc)) from exc
        completed = pending.event.wait(max(0.0, timeout))
        with self._ack_lock:
            self._pending_acks.pop(write_id, None)
            completed = completed or pending.event.is_set()
            ok, error, written, uncertain = pending.ok, pending.error, pending.written, pending.uncertain
        detail = f"{action} {write_id}"
        retry = "" if sent_bytes is None else " and was not retried"
        if not completed:
            hint = (
                "outcome is unknown (Ctrl+C may or may not have been delivered)"
                if sent_bytes is None
                else "outcome is unknown (bytes may have been partially or fully written and were not retried)"
            )
            raise StdinWriteUncertainError(write_id, f"{detail} timed out after {timeout:g}s waiting for acknowledgment; {hint}")
        if not ok:
            if written > 0:
                amount = f"{written} byte(s)" if sent_bytes is None else f"{written} of {sent_bytes} bytes"
                raise StdinWriteUncertainError(
                    write_id,
                    f"{detail} partially wrote {amount} before failing ({error or f'{action} failed'}); outcome is uncertain{retry}",
                    written_bytes=written,
                )
            if uncertain:
                raise StdinWriteUncertainError(
                    write_id,
                    f"{detail} interrupted before worker acknowledgment ({error or 'execution ended'}); outcome is unknown{retry}",
                )
            raise OSError(error or f"{action} failed")

    def write_stdin(self, data: bytes, *, timeout: float = 15.0) -> None:
        if self.stdin_mode == "none":
            raise ValueError("execution does not accept stdin")
        with self._write_lock:
            self._require_open()
            write_id = f"{self.request_id}-{next(self._write_ids)}"
            self._send_with_ack(
                {"op": "write", "id": self.request_id, "write_id": write_id, "data": base64.b64encode(data).decode("ascii")},
                write_id=write_id, timeout=timeout, action="stdin write", sent_bytes=len(data),
            )

    def _complete_write(self, *, write_id: str, ok: bool, error: str = "", written: int = 0) -> None:
        if not write_id:
            return
        with self._ack_lock:
            pending = self._pending_acks.get(write_id)
            if pending is None or pending.event.is_set():
                return
            pending.ok, pending.error = ok, error
            pending.written = max(0, int(written))
            pending.uncertain = (not ok) and pending.written > 0
            pending.event.set()

    def _fail_pending_writes(self, reason: str) -> None:
        with self._ack_lock:
            for pending in self._pending_acks.values():
                if not pending.event.is_set():
                    pending.ok, pending.error, pending.uncertain = False, reason, True
                    pending.event.set()

    def close_stdin(self) -> None:
        if self.stdin_mode == "none":
            raise ValueError("execution does not accept stdin")
        if self.stdin_mode == "pty":
            return
        self._require_open()
        self.sandbox._send({"op": "close_stdin", "id": self.request_id})

    def resize(self, rows: int, cols: int) -> None:
        if self.stdin_mode != "pty":
            raise ValueError("resize requires a PTY execution")
        self.sandbox._send({"op": "resize", "id": self.request_id, "rows": int(rows), "cols": int(cols)})

    def next_event(self, timeout: float) -> tuple[str, Any] | None:
        try:
            return self.events.get(timeout=timeout)
        except queue.Empty:
            return ("lost", self.sandbox.lost_reason) if self.sandbox.lost_reason is not None else None

    def release(self) -> None:
        with self._ack_lock:
            if self.released:
                return
            self.released = True
            for pending in self._pending_acks.values():
                if not pending.event.is_set():
                    pending.ok, pending.error, pending.uncertain = False, "execution has finished", True
                    pending.event.set()
        self.sandbox._forget(self.request_id)
        if self.owner_token:
            end_command(self.owner_token)

    def _deliver(self, event: tuple[str, Any]) -> None:
        if not self.released:
            self.events.put_nowait(event)


class PersistentSandbox:
    """One Bubblewrap instance whose PID-1 process is the command worker."""

    def __init__(
        self, args: list[str], *, network: bool, bootstrap_bytes: bytes = b"", id_prefix: str | None = None,
    ) -> None:
        self.args = args
        self.network = network
        self._bootstrap_bytes = bootstrap_bytes
        prefix = id_prefix or f"bwrap-{'net' if network else 'offline'}"
        self.id = f"{prefix}-{uuid.uuid4().hex[:8]}"
        self.process: subprocess.Popen[bytes] | None = None
        self.lost_reason: str | None = None
        self.generation = 0
        self._ids = itertools.count(1)
        self._commands: dict[int, RemoteCommand] = {}
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._launch_lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._tainted_sessions: set[str] = set()
        self._secret_tainted_sessions: set[str] = set()
        self._deferred_redaction_releases: list[Callable[[], Any]] = []
        self._destroy_confirmed = False
        self._idle_waiters: dict[int, tuple[threading.Event, list[bool]]] = {}
        self._rpc_waiters: dict[int, tuple[threading.Event, list[dict[str, Any]]]] = {}
        self._ready = threading.Event()
        self._stderr: deque[bytes] = deque()
        self._stderr_size = 0
        self._threads: list[threading.Thread] = []

    @property
    def host_pid(self) -> int | None:
        return self.process.pid if self.process is not None else None

    @property
    def alive(self) -> bool:
        return self.process is not None and self.lost_reason is None and self.process.poll() is None

    def start(self, timeout: float = START_TIMEOUT_SECONDS) -> None:
        try:
            self.process = _LAUNCHER.call(lambda: subprocess.Popen(  # noqa: S603
                self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                start_new_session=True, close_fds=True,
            ))
        except OSError as exc:
            raise SandboxStartError(f"{type(exc).__name__}: {exc}") from exc
        try:
            for target, name in ((self._read_control, "control"), (self._read_stderr, "stderr")):
                thread = threading.Thread(target=target, name=f"{self.id}-{name}", daemon=True)
                thread.start()
                self._threads.append(thread)
        except Exception:
            self.stop("thread startup failed")
            raise
        if self._bootstrap_bytes and self.process is not None and self.process.stdin is not None:
            try:
                with self._send_lock:
                    self.process.stdin.write(self._bootstrap_bytes)
                    self.process.stdin.flush()
            except (OSError, ValueError) as exc:
                self.stop("bootstrap write failed")
                raise SandboxStartError(f"failed to send worker bootstrap: {exc}") from exc
        deadline = time.monotonic() + timeout
        while not self._ready.wait(0.05):
            if self.lost_reason is not None or time.monotonic() >= deadline:
                break
        if self._ready.is_set() and self.lost_reason is None:
            return
        timed_out = self.lost_reason is None
        self.stop("startup failed")
        detail = self.stderr_text().strip() or "no diagnostic output"
        if timed_out:
            raise SandboxStartError(f"sandbox worker did not become ready within {timeout:g}s: {detail}")
        raise SandboxStartError(f"bubblewrap exited with code {self.process.returncode}: {detail}")

    @staticmethod
    def _run_redaction_releases(callbacks: list[Callable[[], Any]]) -> None:
        for cb in callbacks:
            try:
                cb()
            except Exception:  # noqa: BLE001
                pass

    def defer_redaction_release(self, callback: Callable[[], Any]) -> None:
        if not callable(callback):
            return
        with self._launch_lock:
            self._deferred_redaction_releases.append(callback)
            _, callbacks = self._try_reclaim_secret_taint_locked()
        self._run_redaction_releases(callbacks)

    def try_reclaim_secret_taint(self) -> bool:
        with self._launch_lock:
            reclaimed, callbacks = self._try_reclaim_secret_taint_locked()
        self._run_redaction_releases(callbacks)
        return reclaimed

    def _try_reclaim_secret_taint_locked(self) -> tuple[bool, list[Callable[[], Any]]]:
        if not self._deferred_redaction_releases and not self._secret_tainted_sessions:
            return True, []
        if self._destroy_confirmed:
            return True, self._release_secret_state_after_destroy_locked()
        if self.lost_reason is not None or not self.alive or not self.verify_pid_namespace_idle():
            return False, []
        self._tainted_sessions.clear()
        self._secret_tainted_sessions.clear()
        return True, self._take_deferred_redaction_releases_locked()

    def _release_secret_state_after_destroy_locked(self) -> list[Callable[[], Any]]:
        self._destroy_confirmed = True
        self._tainted_sessions.clear()
        self._secret_tainted_sessions.clear()
        return self._take_deferred_redaction_releases_locked()

    def _take_deferred_redaction_releases_locked(self) -> list[Callable[[], Any]]:
        callbacks, self._deferred_redaction_releases = self._deferred_redaction_releases, []
        return callbacks

    def verify_pid_namespace_idle(self, *, timeout: float = 2.0) -> bool:
        """Ask Worker PID 1 whether /proc contains zero non-Worker processes (fail-closed)."""
        with self._lock:
            if self.lost_reason is not None:
                return False
            req_id, event, box = next(self._ids), threading.Event(), [False]
            self._idle_waiters[req_id] = (event, box)
        try:
            self._send({"op": "check_idle", "id": req_id})
        except SandboxLostError:
            with self._lock:
                self._idle_waiters.pop(req_id, None)
            return False
        completed = event.wait(max(0.0, timeout))
        with self._lock:
            self._idle_waiters.pop(req_id, None)
            return bool(completed and box[0])

    def rpc(self, op: str, payload: dict[str, Any] | None = None, *, timeout: float = 15.0) -> dict[str, Any]:
        """Send one structured request/response RPC to a worker extension."""
        with self._lock:
            if self.lost_reason is not None:
                raise SandboxLostError(self.lost_reason)
            req_id, event, box = next(self._ids), threading.Event(), []
            self._rpc_waiters[req_id] = (event, box)
        try:
            self._send({**(payload or {}), "op": op, "id": req_id})
        except SandboxLostError:
            with self._lock:
                self._rpc_waiters.pop(req_id, None)
            raise
        completed = event.wait(max(0.0, timeout))
        with self._lock:
            self._rpc_waiters.pop(req_id, None)
            reply = box[0] if box else None
        if not completed or reply is None:
            if self.lost_reason is not None:
                raise SandboxLostError(self.lost_reason)
            raise TimeoutError(f"worker RPC {op!r} timed out after {timeout:g}s")
        return reply

    def launch_isolated_command(
        self, pool: SandboxPool, *, root_session_id: str, has_secrets: bool, command: str,
        stdin_mode: str, env: dict[str, str] | None, build_session: Callable[[RemoteCommand], Any],
    ) -> Any:
        """Atomically enforce cross-session /proc isolation, start process, and register session."""
        callbacks_to_run: list[Callable[[], Any]] = []
        try:
            with self._launch_lock:
                other_active = pool.executions.has_active_other_root_session(self.id, root_session_id)
                other_active_secrets = pool.executions.has_active_other_root_session(self.id, root_session_id, require_secrets=True)
                other_tainted = any(sid != root_session_id for sid in self._tainted_sessions)
                other_secret_tainted = any(sid != root_session_id for sid in self._secret_tainted_sessions)
                if has_secrets and other_active:
                    raise SandboxIsolationError(
                        "cannot inject sandbox credentials while another session has an active "
                        "process in the shared sandbox (same PID namespace /proc boundary)"
                    )
                if other_active_secrets:
                    raise SandboxIsolationError(
                        "cannot start a command in the shared sandbox while another session's "
                        "credential-bearing process is still running (same PID namespace /proc boundary)"
                    )
                if (has_secrets and other_tainted) or other_secret_tainted:
                    if not self.verify_pid_namespace_idle():
                        raise SandboxIsolationError(
                            "cannot share sandbox across sessions while surviving background "
                            "processes remain or PID namespace isolation cannot be confirmed "
                            "(same PID namespace /proc boundary)"
                        )
                    self._tainted_sessions.clear()
                    self._secret_tainted_sessions.clear()
                    callbacks_to_run.extend(self._take_deferred_redaction_releases_locked())
                elif self._deferred_redaction_releases:
                    _, reclaimed = self._try_reclaim_secret_taint_locked()
                    callbacks_to_run.extend(reclaimed)

                handle = self.start_command(command, stdin_mode=stdin_mode, env=env)
                self._tainted_sessions.add(root_session_id)
                if has_secrets:
                    self._secret_tainted_sessions.add(root_session_id)
                try:
                    session = build_session(handle)
                    pool.executions.register(session)
                except BaseException:
                    handle.kill()
                    handle.release()
                    raise
                return session
        finally:
            if callbacks_to_run:
                self._run_redaction_releases(callbacks_to_run)

    def start_command(self, command: str, *, stdin_mode: str = "none", env: dict[str, str] | None = None) -> RemoteCommand:
        mode = stdin_mode if stdin_mode in _STDIN_MODES else "none"
        payload: dict[str, Any] = {"op": "run", "command": command, "stdin_mode": mode}
        if env:
            payload["env"] = dict(env)
        return self._start(payload, stdin_mode=mode)

    def _start(self, request: dict[str, Any], *, stdin_mode: str = "none") -> RemoteCommand:
        with self._lock:
            if self.lost_reason is not None:
                raise SandboxLostError(self.lost_reason)
            handle = RemoteCommand(self, next(self._ids), stdin_mode=stdin_mode, generation=self.generation)
            self._commands[handle.request_id] = handle
        try:
            if request["op"] == "run":
                handle.owner_token = begin_command()
                request["owner"] = handle.owner_token
            self._send({**request, "id": handle.request_id})
        except SandboxLostError:
            handle.release()
            raise
        return handle

    def stop(self, reason: str = "sandbox stopped", timeout: float = STOP_TIMEOUT_SECONDS) -> bool:
        self._mark_lost(reason)
        callbacks: list[Callable[[], Any]] = []
        confirmed = False
        with self._stop_lock:
            if self._destroy_confirmed:
                return True
            process = self.process
            if process is None:
                with self._launch_lock:
                    callbacks = self._release_secret_state_after_destroy_locked()
                confirmed = True
            else:
                _close_stream(process.stdin)
                if process.poll() is None:
                    try:
                        process.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        if process.poll() is None:
                            _killpg(process.pid)
                        try:
                            process.wait(timeout=timeout)
                        except subprocess.TimeoutExpired:
                            LOG.warning("sandbox %s did not exit after SIGKILL", self.id)
                if process.poll() is None:
                    _killpg(process.pid)
                    try:
                        process.wait(timeout=min(0.5, max(0.0, timeout)))
                    except subprocess.TimeoutExpired:
                        pass
                if process.poll() is not None:
                    for thread in self._threads:
                        if thread is not threading.current_thread():
                            thread.join(timeout=timeout)
                    _close_stream(process.stdout)
                    _close_stream(process.stderr)
                    with self._launch_lock:
                        callbacks = self._release_secret_state_after_destroy_locked()
                    confirmed = True
                else:
                    LOG.warning("sandbox %s exit unconfirmed; retaining ownership, secret taint and redaction holds", self.id)
        if callbacks:
            self._run_redaction_releases(callbacks)
        return confirmed

    def stderr_text(self) -> str:
        with self._lock:
            return b"".join(self._stderr).decode("utf-8", errors="replace")

    def _send(self, message: dict[str, Any]) -> None:
        data = (json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8")
        process = self.process
        if process is None or process.stdin is None or self.lost_reason is not None:
            raise SandboxLostError(self.lost_reason or "sandbox is not running")
        with self._send_lock:
            try:
                process.stdin.write(data)
                process.stdin.flush()
            except (OSError, ValueError) as exc:
                self._mark_lost(f"sandbox control channel closed ({type(exc).__name__})")
                raise SandboxLostError(self.lost_reason or "sandbox is not running") from exc

    def _forget(self, request_id: int) -> None:
        with self._lock:
            self._commands.pop(request_id, None)

    def _mark_lost(self, reason: str) -> None:
        with self._lock:
            if self.lost_reason is None:
                self.lost_reason = reason
                self.generation += 1
            commands = list(self._commands.values())
            waiters = list(self._idle_waiters.values())
            self._idle_waiters.clear()
            rpc_waiters = list(self._rpc_waiters.values())
            self._rpc_waiters.clear()
        for event, box in waiters:
            box[0] = False
            event.set()
        for event, _ in rpc_waiters:
            event.set()
        for handle in commands:
            handle._fail_pending_writes(self.lost_reason or reason)
            try:
                handle.events.put_nowait(("lost", self.lost_reason))
            except queue.Full:
                pass

    def _read_control(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        reason = "sandbox worker exited unexpectedly"
        max_line = 32 * 1024 * 1024
        try:
            while True:
                line = self.process.stdout.readline(max_line + 1)
                if not line:
                    break
                if len(line) > max_line or (len(line) == max_line + 1 and not line.endswith(b"\n")):
                    reason = "sandbox worker control message exceeded size limit"
                    break
                try:
                    msg = json.loads(line)
                    op = msg["op"]
                except (ValueError, KeyError, TypeError):
                    reason = "sandbox worker sent a malformed control message"
                    break
                if op == "ready":
                    self._ready.set()
                    continue
                req_id = int(msg.get("id", -1))
                if op == "idle_status":
                    with self._lock:
                        waiter = self._idle_waiters.get(req_id)
                    if waiter is not None:
                        waiter[1][0] = bool(msg.get("idle"))
                        waiter[0].set()
                    continue
                if op == "rpc_result":
                    with self._lock:
                        rpc_waiter = self._rpc_waiters.get(req_id)
                    if rpc_waiter is not None:
                        rpc_waiter[1].append(msg)
                        rpc_waiter[0].set()
                    continue
                with self._lock:
                    handle = self._commands.get(req_id)
                if handle is None:
                    continue
                if op == "out":
                    handle._deliver(("err" if msg.get("stream") == "stderr" else "out", base64.b64decode(msg["data"])))
                elif op == "exit":
                    handle._deliver(("exit", int(msg["code"])))
                elif op == "spawn_error":
                    handle._deliver(("spawn_error", str(msg.get("message", ""))))
                elif op == "write_status":
                    wid = msg.get("write_id")
                    handle._complete_write(
                        write_id="" if wid is None else str(wid), ok=bool(msg.get("ok")),
                        error=str(msg.get("error") or ""), written=int(msg.get("written") or 0),
                    )
        except OSError:
            pass
        except (ValueError, KeyError, TypeError):
            reason = "sandbox worker sent a malformed control message"
        self._mark_lost(reason)
        with self._lock:
            if (proc := self.process) is not None and proc.poll() is None:
                _killpg(proc.pid)

    def _read_stderr(self) -> None:
        assert self.process is not None and isinstance(self.process.stderr, io.BufferedReader)
        stderr = self.process.stderr
        try:
            for chunk in iter(lambda: stderr.read1(4096), b""):
                with self._lock:
                    self._stderr.append(chunk)
                    self._stderr_size += len(chunk)
                    while self._stderr_size > _STDERR_LIMIT and len(self._stderr) > 1:
                        self._stderr_size -= len(self._stderr.popleft())
        except (OSError, ValueError):
            pass


class SandboxPool:
    """At most one offline and one online Bubblewrap instance per Runner."""

    def __init__(
        self, launch_args: Callable[[bool], list[str]], *,
        bootstrap_provider: Callable[[bool], bytes] | None = None,
        id_prefix: str | None = None, start_timeout: float = START_TIMEOUT_SECONDS,
    ) -> None:
        from agent.execution.lifecycle import ExecutionRegistry

        self._launch_args = launch_args
        self._bootstrap_provider = bootstrap_provider
        self._id_prefix = id_prefix
        self._start_timeout = start_timeout
        self._lock = threading.RLock()
        self._net_locks: dict[bool, threading.Lock] = {False: threading.Lock(), True: threading.Lock()}
        self._sandboxes: dict[bool, PersistentSandbox] = {}
        self._starting: dict[PersistentSandbox, threading.Event] = {}
        self._retiring: set[PersistentSandbox] = set()
        self._stop_epochs: dict[bool, int] = {False: 0, True: 0}
        self.executions = ExecutionRegistry()
        _POOLS.add(self)

    @property
    def has_pending_cleanup(self) -> bool:
        with self._lock:
            if self._retiring or any(sb.lost_reason is not None for sb in self._starting):
                return True
        return self.executions.has_unconfirmed()

    def sandbox(self, network: bool) -> PersistentSandbox | None:
        with self._lock:
            current = self._sandboxes.get(network)
            return current if current is not None and current.alive else None

    def run(self, network: bool, fn: Callable[[PersistentSandbox], T], *, deadline: float | None = None) -> T:
        net_lock = self._net_locks[network]
        if deadline is None:
            net_lock.acquire()
        elif not net_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise TimeoutError("sandbox acquisition timed out")
        try:
            sandbox = self._acquire(network, deadline=deadline)
        finally:
            net_lock.release()
        return fn(sandbox)

    def _stop_retiring_list(
        self,
        targets: list[PersistentSandbox],
        reason: str,
        *,
        timeout: float = STOP_TIMEOUT_SECONDS,
    ) -> bool:
        confirmed = True
        for sb in targets:
            stopped = False
            try:
                stopped = bool(sb.stop(reason, timeout=timeout))
            except Exception:  # noqa: BLE001
                LOG.warning("sandbox %s stop raised unexpectedly; retaining ownership", sb.id, exc_info=True)
                stopped = False
            if stopped:
                with self._lock:
                    self._retiring.discard(sb)
            else:
                confirmed = False
        return confirmed

    def _drain_starting(
        self,
        starting: list[tuple[PersistentSandbox, threading.Event]],
        reason: str,
        *,
        timeout: float | None = None,
    ) -> bool:
        if not starting:
            return True
        eff_timeout = STOP_TIMEOUT_SECONDS if timeout is None else timeout
        for sb, _ in starting:
            sb._mark_lost(reason)
        deadline = time.monotonic() + max(0.0, eff_timeout)
        all_finished = True
        for _sb, done_ev in starting:
            rem = max(0.0, deadline - time.monotonic())
            if not done_ev.wait(timeout=rem):
                all_finished = False
        with self._lock:
            retired_after = [sb for sb, _ in starting if sb in self._retiring]
        stopped_ok = self._stop_retiring_list(retired_after, reason, timeout=eff_timeout) if retired_after else True
        return bool(all_finished and stopped_ok)

    def discard(self, sandbox: PersistentSandbox, reason: str) -> bool:
        with self._lock:
            if self._sandboxes.get(sandbox.network) is sandbox:
                del self._sandboxes[sandbox.network]
            if not getattr(sandbox, "_destroy_confirmed", False):
                self._retiring.add(sandbox)
        return self._stop_retiring_list([sandbox], reason)

    def stop(self, network: bool, reason: str) -> bool:
        with self._lock:
            self._stop_epochs[network] = self._stop_epochs.get(network, 0) + 1
            sandbox = self._sandboxes.pop(network, None)
            if sandbox is not None:
                self._retiring.add(sandbox)
            targets = [sb for sb in self._retiring if sb.network == network]
            starting = [(sb, ev) for sb, ev in self._starting.items() if sb.network == network]
        all_stopped = self._stop_retiring_list(targets, reason) if targets else True
        starting_ok = self._drain_starting(starting, reason)
        with self._lock:
            remaining = any(sb.network == network for sb in self._retiring) or any(
                sb.network == network and sb.lost_reason is not None for sb in self._starting
            )
        return bool(all_stopped and starting_ok and not remaining)

    def shutdown(self, reason: str = "agent session ended") -> bool:
        exec_ok = self.executions.shutdown()
        with self._lock:
            for net in (False, True):
                self._stop_epochs[net] = self._stop_epochs.get(net, 0) + 1
            for sb in self._sandboxes.values():
                self._retiring.add(sb)
            self._sandboxes.clear()
            targets = list(self._retiring)
            starting = list(self._starting.items())
        sandboxes_ok = self._stop_retiring_list(targets, reason)
        starting_ok = self._drain_starting(starting, reason)
        if not exec_ok:
            exec_ok = self.executions.shutdown()
        with self._lock:
            remaining_retiring = bool(self._retiring) or any(
                sb.lost_reason is not None for sb in self._starting
            )
        return bool(exec_ok and sandboxes_ok and starting_ok and not remaining_retiring)

    def _acquire(self, network: bool, *, deadline: float | None = None) -> PersistentSandbox:
        with self._lock:
            current = self._sandboxes.get(network)
            retiring = [sb for sb in self._retiring if sb.network == network]
            start_epoch = self._stop_epochs.get(network, 0)
        if retiring:
            stop_timeout = STOP_TIMEOUT_SECONDS if deadline is None else min(STOP_TIMEOUT_SECONDS, max(0.0, deadline - time.monotonic()))
            if not self._stop_retiring_list(retiring, "cleaning up previous sandbox", timeout=stop_timeout):
                raise SandboxStartError("previous sandbox did not confirm termination; refusing to start a replacement worker")
        if current is not None and current.alive:
            return current
        if current is not None:
            LOG.warning("sandbox %s is unhealthy (%s); starting a new one", current.id, current.lost_reason)
            with self._lock:
                if self._sandboxes.get(network) is current:
                    del self._sandboxes[network]
                self._retiring.add(current)
            stop_timeout = STOP_TIMEOUT_SECONDS if deadline is None else min(STOP_TIMEOUT_SECONDS, max(0.0, deadline - time.monotonic()))
            if not self._stop_retiring_list([current], current.lost_reason or "sandbox unhealthy", timeout=stop_timeout):
                raise SandboxStartError(f"previous sandbox {current.id} did not confirm termination; refusing to start a replacement worker")
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("sandbox acquisition timed out")
        bootstrap = self._bootstrap_provider(network) if self._bootstrap_provider is not None else b""
        sandbox = PersistentSandbox(self._launch_args(network), network=network, bootstrap_bytes=bootstrap, id_prefix=self._id_prefix)
        timeout = self._start_timeout if deadline is None else min(self._start_timeout, max(0.0, deadline - time.monotonic()))
        start_done = threading.Event()
        with self._lock:
            if self._stop_epochs.get(network, 0) != start_epoch or any(sb.network == network for sb in self._retiring):
                raise SandboxLostError("sandbox pool was stopped during startup")
            self._starting[sandbox] = start_done
        try:
            sandbox.start(timeout=timeout)
        except BaseException:
            with self._lock:
                self._starting.pop(sandbox, None)
                if not sandbox._destroy_confirmed and sandbox.process is not None and sandbox.process.poll() is None:
                    self._retiring.add(sandbox)
                start_done.set()
            raise
        with self._lock:
            self._starting.pop(sandbox, None)
            epoch_changed = self._stop_epochs.get(network, 0) != start_epoch
            still_retiring = any(sb.network == network for sb in self._retiring)
            if not epoch_changed and not still_retiring and sandbox.lost_reason is None:
                self._sandboxes[network] = sandbox
                start_done.set()
                return sandbox
            self._retiring.add(sandbox)
            start_done.set()
        self._stop_retiring_list([sandbox], "sandbox pool stopped during startup")
        raise SandboxLostError("sandbox pool was stopped during startup")


def _close_stream(stream: Any) -> None:
    if stream is not None:
        try:
            stream.close()
        except OSError:
            pass


def _killpg(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


_POOLS: weakref.WeakSet[SandboxPool] = weakref.WeakSet()


@atexit.register
def _shutdown_all_pools() -> None:
    for pool in list(_POOLS):
        try:
            pool.shutdown("process exiting")
        except Exception:  # noqa: BLE001
            pass
