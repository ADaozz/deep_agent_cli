"""Bubblewrap PID-1 resident command worker (stdlib only, run with ``python3 -I -S``)."""
from __future__ import annotations

import base64
from collections import deque
import fcntl
import json
import os
import selectors
import signal
import subprocess
import sys
import threading
import time

WORKDIR = os.getcwd()
CHUNK_BYTES = 65536
POST_EXIT_DRAIN_SECONDS = 0.1
MAX_INPUT_BYTES = 1024 * 1024
_STDIN_MODES = frozenset({"none", "pipe", "pty"})
_RESERVED_CHILD_ENV = frozenset({
    "PATH", "HOME", "PWD", "TMPDIR", "USER", "LOGNAME", "SHELL", "TERM",
    "LANG", "LC_ALL", "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT",
    "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONINSPECT", "PYTHONUSERBASE",
    "NODE_OPTIONS", "NODE_EXTRA_CA_CERTS", "NODE_USE_ENV_PROXY",
    "BASH_ENV", "ENV", "IFS", "PROMPT_COMMAND", "SHELLOPTS", "BASHOPTS", "PS4", "CDPATH",
    "GIT_SSH_COMMAND", "GIT_EXEC_PATH", "PERL5OPT", "RUBYOPT",
    "JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS", "GCONV_PATH",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    "DEEP_AGENT_CONFIG", "DEEP_AGENT_EXECUTION_OWNER",
})


def _close_fd(fd: int | None) -> None:
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass


def _build_child_env(owner, extra_env):
    """Build per-command child env without mutating the persistent Worker's os.environ."""
    if not owner and not extra_env:
        return None
    merged = dict(os.environ)
    if isinstance(extra_env, dict):
        for key, val in extra_env.items():
            if isinstance(key, str) and isinstance(val, str) and key and key not in _RESERVED_CHILD_ENV and not key.startswith("LC_"):
                merged[key] = val
    if owner:
        merged["DEEP_AGENT_EXECUTION_OWNER"] = owner
    return merged


_send_lock = threading.Lock()
_running_lock = threading.RLock()
_running: dict[int, subprocess.Popen[bytes]] = {}
_running_commands: dict[int, str] = {}
_active_owners: dict[int, str] = {}
_stdin_modes: dict[int, str] = {}
_pty_masters: dict[int, int] = {}
_inputs: dict[int, _InputQueue] = {}
_killed_before_start: set[int] = set()
_max_seen_run_id = 0
_control_out = -1
_baseline_pids: frozenset[int] = frozenset()
_EXTRA_OPS: dict[str, object] = {}

_PTY_CHILD = (
    "import fcntl, os, signal, sys, termios\n"
    "status, slave = int(sys.argv[1]), int(sys.argv[2])\n"
    "os.setsid()\n"
    "try:\n"
    "    fcntl.ioctl(slave, termios.TIOCSCTTY, 0)\n"
    "except OSError as exc:\n"
    "    try: os.write(status, b'E' + str(exc).encode('utf-8', 'replace')[:200])\n"
    "    except OSError: pass\n"
    "    os._exit(71)\n"
    "for fn in (lambda: os.write(status, b'O'), lambda: os.close(status)):\n"
    "    try: fn()\n"
    "    except OSError: pass\n"
    "for fd in (0, 1, 2): os.dup2(slave, fd)\n"
    "if slave > 2: os.close(slave)\n"
    "for sig in (signal.SIGINT, signal.SIGQUIT, signal.SIGPIPE): signal.signal(sig, signal.SIG_DFL)\n"
    "os.execvp('/bin/sh', ['/bin/sh', '-lc', sys.argv[3]])\n"
)


class _InputQueue:
    """Per-command byte-bounded queue unifying pre-start, active, partial writes, interrupt, and EOF."""

    def __init__(self, stdin_mode: str) -> None:
        self.stdin_mode = stdin_mode
        self.items: deque[tuple[str, str | None, bytes, int]] = deque()
        self.queued_bytes = 0
        self.eof_enqueued = False
        self.closed_for_new = False
        self.close_error = "process not running"
        self.killed = False
        self.wake_r: int | None = None
        self.wake_w: int | None = None

    def attach_wake(self, wake_r: int, wake_w: int) -> None:
        self.wake_r, self.wake_w = wake_r, wake_w

    def wake(self) -> None:
        if (fd := self.wake_w) is not None:
            try:
                os.write(fd, b"\x01")
            except OSError:
                pass

    def requeue_partial(self, item: tuple[str, str | None, bytes, int]) -> None:
        if item[0] == "interrupt":
            self.items.appendleft(item)
            return
        idx = 0
        while idx < len(self.items) and self.items[idx][0] == "interrupt":
            idx += 1
        self.items.insert(idx, item)

    def drain_wake(self) -> None:
        if (fd := self.wake_r) is None:
            return
        while True:
            try:
                if not os.read(fd, 4096):
                    break
            except OSError:
                break

    def close_wake(self) -> None:
        for attr in ("wake_w", "wake_r"):
            fd = getattr(self, attr)
            setattr(self, attr, None)
            _close_fd(fd)


def _set_nonblocking(fd: int) -> None:
    fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_NONBLOCK)


def _send(message):
    data = (json.dumps(message, separators=(",", ":")) + "\n").encode("ascii")
    with _send_lock:
        view = memoryview(data)
        try:
            while view:
                view = view[os.write(_control_out, view):]
        except OSError:
            os._exit(0)


def _write_ack(request_id, write_id, *, ok, error="", written=0):
    payload = {"op": "write_status", "id": request_id, "write_id": "" if write_id is None else str(write_id), "ok": bool(ok), "error": error}
    if written:
        payload["written"] = int(written)
    _send(payload)


def _kill_group(pid):
    for fn in (os.killpg, os.kill):
        try:
            fn(pid, signal.SIGKILL)
            return
        except OSError:
            pass


def _register_input_queue(request_id: int, stdin_mode: str) -> _InputQueue:
    global _max_seen_run_id
    mode = stdin_mode if stdin_mode in _STDIN_MODES else "none"
    with _running_lock:
        if request_id > _max_seen_run_id:
            _max_seen_run_id = request_id
        state = _InputQueue(mode)
        if request_id in _killed_before_start:
            _killed_before_start.discard(request_id)
            state.killed = state.closed_for_new = True
            state.close_error = "process killed"
        _inputs[request_id] = state
        return state


def _fail_queue_items(request_id: int, state: _InputQueue, error: str, *, remove: bool = False) -> None:
    with _running_lock:
        state.closed_for_new, state.close_error = True, error
        pending = list(state.items)
        state.items.clear()
        state.queued_bytes = 0
        if remove and _inputs.get(request_id) is state:
            _inputs.pop(request_id, None)
    for kind, write_id, _payload, written in pending:
        if kind in {"write", "interrupt"}:
            _write_ack(request_id, write_id, ok=False, error=error, written=written)


def _spawn_pty(command: str, cwd: str, child_env: dict[str, str] | None) -> tuple[subprocess.Popen[bytes], int]:
    import pty as _pty

    master_fd, slave_fd = _pty.openpty()
    status_r, status_w = os.pipe()
    try:
        try:
            process = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", _PTY_CHILD, str(status_w), str(slave_fd), command],
                env=child_env, shell=False, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=False, close_fds=True, pass_fds=(slave_fd, status_w),
            )
        except Exception:
            _close_fd(status_r)
            _close_fd(status_w)
            raise
        _close_fd(slave_fd)
        slave_fd = None
        _close_fd(status_w)
        try:
            status = os.read(status_r, 256)
        except OSError:
            status = b""
        finally:
            _close_fd(status_r)
        if not status.startswith(b"O"):
            detail = status[1:].decode("utf-8", "replace") if status.startswith(b"E") else "controlling tty setup failed"
            try:
                process.kill()
            except OSError:
                pass
            try:
                process.wait(timeout=1)
            except Exception:  # noqa: BLE001
                pass
            raise OSError(detail)
        return process, master_fd
    except Exception:
        _close_fd(master_fd)
        _close_fd(slave_fd)
        raise


def _run(request_id, command, *, cwd=None, owner=None, stdin_mode="none", env=None):
    cwd = WORKDIR if cwd is None else cwd
    stdin_mode = stdin_mode if stdin_mode in _STDIN_MODES else "none"
    with _running_lock:
        state = _inputs.get(request_id) or _register_input_queue(request_id, stdin_mode)
        killed_before_spawn = state.killed
    if killed_before_spawn:
        _fail_queue_items(request_id, state, "process killed before start", remove=True)
        _send({"op": "exit", "id": request_id, "code": 137})
        return

    master_fd: int | None = None
    try:
        child_env = _build_child_env(owner, env)
        if stdin_mode == "pty":
            process, master_fd = _spawn_pty(command, cwd, child_env)
        else:
            process = subprocess.Popen(
                ["/bin/sh", "-lc", command], env=child_env, shell=False, cwd=cwd,
                stdin=subprocess.PIPE if stdin_mode == "pipe" else subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, close_fds=True,
            )
            for stream in (process.stdin if stdin_mode == "pipe" else None, process.stdout, process.stderr):
                if stream is not None:
                    _set_nonblocking(stream.fileno())
    except Exception as exc:  # noqa: BLE001
        _close_fd(master_fd)
        _fail_queue_items(request_id, state, f"spawn failed: {type(exc).__name__}", remove=True)
        _send({"op": "spawn_error", "id": request_id, "message": f"{type(exc).__name__}: {exc}"})
        return

    wake_r, wake_w = os.pipe()
    _set_nonblocking(wake_r)
    _set_nonblocking(wake_w)
    with _running_lock:
        _running[request_id] = process
        if command is not None:
            _running_commands[request_id] = str(command)
        if owner:
            _active_owners[request_id] = str(owner)
        _stdin_modes[request_id] = stdin_mode
        if master_fd is not None:
            _pty_masters[request_id] = master_fd
            _set_nonblocking(master_fd)
        state.attach_wake(wake_r, wake_w)
        if (killed_now := state.killed):
            _kill_group(process.pid)
    if killed_now:
        _fail_queue_items(request_id, state, "process killed before start")

    selector = selectors.DefaultSelector()
    open_read_fds: set[object] = set()
    selector.register(wake_r, selectors.EVENT_READ, "wake")
    if stdin_mode == "pty":
        selector.register(master_fd, selectors.EVENT_READ, "pty")
        open_read_fds.add(master_fd)
    else:
        for stream, tag in ((process.stdout, "stdout"), (process.stderr, "stderr")):
            selector.register(stream, selectors.EVENT_READ, tag)
            open_read_fds.add(stream)

    stdin_closed, stdin_broken_error, write_watched = False, None, False

    def set_write_watch(want: bool) -> None:
        nonlocal write_watched
        if want == write_watched:
            return
        if stdin_mode == "pty" and master_fd is not None and master_fd in open_read_fds:
            events = (selectors.EVENT_READ | selectors.EVENT_WRITE) if want else selectors.EVENT_READ
            try:
                selector.modify(master_fd, events, "pty")
            except (KeyError, ValueError, OSError):
                want = False
        elif stdin_mode == "pipe" and process.stdin is not None and not stdin_closed:
            try:
                if want:
                    selector.register(process.stdin.fileno(), selectors.EVENT_WRITE, "stdin_write")
                else:
                    selector.unregister(process.stdin.fileno())
            except (KeyError, ValueError, OSError):
                want = False
        else:
            want = False
        write_watched = want

    def _reject_active(write_id: str | None, unwritten: int, error: str, written: int) -> None:
        with _running_lock:
            state.queued_bytes = max(0, state.queued_bytes - unwritten)
        _write_ack(request_id, write_id, ok=False, error=error, written=written)

    def drain_input() -> bool:
        nonlocal stdin_closed, stdin_broken_error
        while True:
            with _running_lock:
                killed = state.killed
                item = None if killed else (state.items.popleft() if state.items else None)
            if killed:
                set_write_watch(False)
                _fail_queue_items(request_id, state, "process killed")
                return False
            if item is None:
                return False
            kind, write_id, payload, already_written = item
            if kind == "eof":
                if stdin_mode == "pipe" and process.stdin is not None and not stdin_closed:
                    set_write_watch(False)
                    try:
                        process.stdin.close()
                    except OSError:
                        pass
                    stdin_closed = True
                continue
            if kind not in {"write", "interrupt"}:
                continue
            active_unwritten = len(payload)
            if stdin_broken_error is not None:
                _reject_active(write_id, active_unwritten, stdin_broken_error, already_written)
                continue
            if stdin_closed:
                _reject_active(write_id, active_unwritten, "stdin already closed", already_written)
                continue
            if stdin_mode == "pty" and master_fd is not None:
                target_fd = master_fd
            elif kind == "write" and stdin_mode == "pipe" and process.stdin is not None:
                target_fd = process.stdin.fileno()
            else:
                _reject_active(write_id, active_unwritten, "interrupt requires pty" if kind == "interrupt" else "stdin not available", already_written)
                continue
            view, blocked = memoryview(payload), False
            try:
                while view:
                    try:
                        written = os.write(target_fd, view)
                    except BlockingIOError:
                        remainder = view.tobytes()
                        with _running_lock:
                            if (killed_during := state.killed):
                                state.queued_bytes = max(0, state.queued_bytes - active_unwritten)
                            else:
                                state.requeue_partial((kind, write_id, remainder, already_written))
                        if killed_during:
                            _write_ack(request_id, write_id, ok=False, error="process killed", written=already_written)
                            set_write_watch(False)
                            _fail_queue_items(request_id, state, "process killed")
                            return False
                        blocked = True
                        break
                    if written <= 0:
                        raise OSError("short write")
                    already_written += written
                    active_unwritten -= written
                    with _running_lock:
                        state.queued_bytes = max(0, state.queued_bytes - written)
                    view = view[written:]
            except OSError as exc:
                stdin_broken_error = str(exc.strerror or exc)
                _reject_active(write_id, active_unwritten, stdin_broken_error, already_written)
                continue
            if blocked:
                return True
            _write_ack(request_id, write_id, ok=True, written=already_written)

    drain_deadline = None
    try:
        while open_read_fds or process.poll() is None:
            exited = process.poll() is not None
            if state.killed or exited:
                set_write_watch(False)
                _fail_queue_items(request_id, state, "process killed" if state.killed else "process exited")
            else:
                set_write_watch(drain_input())
            if exited and drain_deadline is None:
                drain_deadline = time.monotonic() + POST_EXIT_DRAIN_SECONDS
            if drain_deadline is not None and time.monotonic() >= drain_deadline:
                break
            wait = 0.1 if drain_deadline is None else max(0.0, min(0.05, drain_deadline - time.monotonic()))
            for key, mask in selector.select(timeout=wait):
                if key.data == "wake":
                    state.drain_wake()
                elif key.data != "stdin_write" and (mask & selectors.EVENT_READ):
                    try:
                        chunk = os.read(key.fileobj, CHUNK_BYTES) if key.data == "pty" else key.fileobj.read1(CHUNK_BYTES)
                    except BlockingIOError:
                        continue
                    except Exception:  # noqa: BLE001
                        chunk = b""
                    if chunk:
                        _send({"op": "out", "id": request_id, "data": base64.b64encode(chunk).decode("ascii")})
                    else:
                        if key.data == "pty":
                            write_watched = False
                        try:
                            selector.unregister(key.fileobj)
                        except (KeyError, ValueError):
                            pass
                        open_read_fds.discard(key.fileobj)
        with _running_lock:
            _running.pop(request_id, None)
        code = process.wait()
    finally:
        set_write_watch(False)
        selector.close()
        _fail_queue_items(request_id, state, "process killed" if state.killed else "process exited", remove=True)
        with _running_lock:
            state.close_wake()
            if stdin_mode == "pty":
                _close_fd(_pty_masters.pop(request_id, None))
            for table in (_running, _running_commands, _active_owners, _stdin_modes, _pty_masters):
                table.pop(request_id, None)
        if stdin_mode != "pty":
            for stream in (process.stdout, process.stderr, None if stdin_closed else process.stdin):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
    _send({"op": "exit", "id": request_id, "code": 128 - code if code < 0 else code})


def _write(request_id, write_id, data_b64):
    wid = "" if write_id is None else str(write_id)
    try:
        payload = base64.b64decode(data_b64)
    except Exception:  # noqa: BLE001
        _write_ack(request_id, wid, ok=False, error="invalid base64")
        return
    reject = None
    with _running_lock:
        state = _inputs.get(request_id)
        if state is None:
            reject = "process not running"
        elif state.closed_for_new:
            reject = state.close_error
        elif state.stdin_mode == "none":
            reject = "stdin not available"
        elif state.eof_enqueued:
            reject = "stdin already closed"
        elif state.queued_bytes + len(payload) > MAX_INPUT_BYTES:
            reject = "stdin input buffer full"
        else:
            state.items.append(("write", wid, payload, 0))
            state.queued_bytes += len(payload)
            state.wake()
    if reject is not None:
        _write_ack(request_id, wid, ok=False, error=reject)


def _close_stdin(request_id):
    with _running_lock:
        state = _inputs.get(request_id)
        if state is None or state.closed_for_new or state.stdin_mode != "pipe" or state.eof_enqueued:
            return
        state.eof_enqueued = True
        state.items.append(("eof", None, b"", 0))
        state.wake()


def _resize(request_id, rows, cols):
    try:
        r, c = max(1, min(65535, int(rows))), max(1, min(65535, int(cols)))
    except (TypeError, ValueError):
        return
    import struct
    import termios
    with _running_lock:
        master = _pty_masters.get(request_id)
        if _stdin_modes.get(request_id, "none") == "pty" and master is not None:
            try:
                fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack("HHHH", r, c, 0, 0))
            except OSError:
                pass


def _interrupt(request_id, write_id):
    wid = "" if write_id is None else str(write_id)
    reject = None
    with _running_lock:
        state = _inputs.get(request_id)
        if state is None:
            reject = "process not running"
        elif state.closed_for_new:
            reject = state.close_error
        elif state.stdin_mode != "pty":
            reject = "interrupt requires pty"
        else:
            state.items.appendleft(("interrupt", wid, b"\x03", 0))
            state.queued_bytes += 1
            state.wake()
    if reject is not None:
        _write_ack(request_id, wid, ok=False, error=reject)


def _kill(request_id):
    with _running_lock:
        state, process = _inputs.get(request_id), _running.get(request_id)
        if state is not None:
            state.killed = state.closed_for_new = True
            state.close_error = "process killed"
            state.wake()
        if process is None:
            if state is None and request_id > _max_seen_run_id:
                _killed_before_start.add(request_id)
            return
        _kill_group(process.pid)


def _check_idle(request_id):
    with _running_lock:
        if _running or _inputs:
            reply = {"op": "idle_status", "id": request_id, "idle": False, "other_pids": max(len(_running), len(_inputs))}
        else:
            reply = None
            while True:
                try:
                    pid, _ = os.waitpid(-1, os.WNOHANG)
                    if pid <= 0:
                        break
                except (ChildProcessError, OSError):
                    break
            baseline = _baseline_pids or frozenset({os.getpid()})
    if reply is not None:
        _send(reply)
        return
    try:
        entries = os.listdir("/proc")
    except OSError:
        _send({"op": "idle_status", "id": request_id, "idle": False, "other_pids": -1})
        return
    other = sum(1 for name in entries if name.isdigit() and int(name) not in baseline)
    _send({"op": "idle_status", "id": request_id, "idle": other == 0, "other_pids": other})


def _shutdown():
    with _running_lock:
        for process in _running.values():
            _kill_group(process.pid)
    os._exit(0)


def _harden():
    if sys.platform != "linux":
        return
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    prctl.restype = ctypes.c_int
    if prctl(4, 0, 0, 0, 0) != 0 and os.getppid() == 1:  # PR_SET_DUMPABLE = 4
        os._exit(71)


def main():
    global _control_out, _baseline_pids
    my_pid = os.getpid()
    _baseline_pids = frozenset({my_pid, 1} if os.getppid() == 1 else {my_pid})
    control_in, _control_out = os.dup(0), os.dup(1)
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(null, 1)
    os.close(null)
    _harden()
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    reader = os.fdopen(control_in, "rb", buffering=0)
    buf, pos = bytearray(), 0
    _send({"op": "ready"})
    while True:
        try:
            data = reader.read(65536)
        except OSError:
            data = b""
        if not data:
            _shutdown()
        if pos > 0 and pos >= len(buf) // 2:
            del buf[:pos]
            pos = 0
        prev_len = len(buf)
        buf.extend(data)
        while (nl := buf.find(b"\n", max(pos, prev_len))) != -1:
            line = bytes(buf[pos:nl])
            pos = prev_len = nl + 1
            try:
                msg = json.loads(line)
                op, req_id = msg["op"], int(msg["id"])
            except Exception:  # noqa: BLE001
                sys.stderr.write("sandbox worker: malformed control message\n")
                _shutdown()
            if op == "run":
                mode = msg.get("stdin_mode", "none")
                _register_input_queue(req_id, mode)
                threading.Thread(
                    target=_run, args=(req_id, str(msg["command"])),
                    kwargs={"owner": msg.get("owner"), "stdin_mode": mode, "env": msg.get("env")}, daemon=True,
                ).start()
            elif op == "write":
                _write(req_id, msg.get("write_id"), msg.get("data", ""))
            elif op == "close_stdin":
                _close_stdin(req_id)
            elif op == "resize":
                _resize(req_id, msg.get("rows", 24), msg.get("cols", 80))
            elif op == "interrupt":
                _interrupt(req_id, msg.get("write_id"))
            elif op == "kill":
                _kill(req_id)
            elif op == "check_idle":
                _check_idle(req_id)
            elif op in _EXTRA_OPS:
                threading.Thread(target=_EXTRA_OPS[op], args=(req_id, msg), daemon=True).start()
        if pos == len(buf):
            buf.clear()
            pos = 0


if __name__ == "__main__":
    main()
