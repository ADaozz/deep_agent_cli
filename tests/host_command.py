"""Host process double for tests that need execute without Bubblewrap.

This is not a sandbox mode. Production execution always goes through Bubblewrap.
"""
from __future__ import annotations

import os
from pathlib import Path
import selectors
import subprocess
import time

from deepagents.backends import LocalShellBackend
from deepagents.backends.protocol import ExecuteResponse

from agent.execution.backend import sandbox_workspace_root
from agent.execution.policy import SandboxConfig
from agent.execution.process import (
    LocalExecuteResponse,
    _OutputCollector,
    _effective_timeout,
    _kill_process_group_pid,
    format_terminal_output,
)
from agent.execution.service_observation import OWNER_VARIABLE, begin_command, end_command
from agent.runtime.cancellation import get_cancel_context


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


class HostCommandBackend(LocalShellBackend):
    def __init__(self, workspace: Path, **kwargs: object) -> None:
        config = SandboxConfig(workspace=workspace, **kwargs)  # type: ignore[arg-type]
        super().__init__(
            root_dir=config.workspace,
            virtual_mode=True,
            timeout=config.timeout_seconds or 120,
            max_output_bytes=config.max_output_bytes,
            env={},
            inherit_env=False,
        )
        self.config = config
        self.workspace_root = sandbox_workspace_root(config.workspace)

    def execute(
        self,
        command: str,
        *,
        timeout: int | None = None,
        yield_time: float | None = None,
        stdin_mode: str = "none",
    ) -> ExecuteResponse:
        if not command or not isinstance(command, str):
            return ExecuteResponse("Error: Command must be a non-empty string.", 1, False)
        if yield_time is not None or stdin_mode != "none":
            return ExecuteResponse(
                "Error: HostCommandBackend does not support yield_time or interactive stdin.",
                1, False,
            )
        effective = _effective_timeout(timeout, self.config.timeout_seconds)
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": str(self.config.workspace),
            "TMPDIR": str(self.config.workspace),
            "LANG": "C.UTF-8",
        }
        return _run_process(
            command,
            timeout=effective,
            max_output_bytes=self.config.max_output_bytes,
            workspace=self.config.workspace,
            cwd=self.config.workspace,
            env=env,
            shell=True,
        )
