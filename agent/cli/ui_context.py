"""CLI UI infrastructure: dual executors, color detection, process stdin, and status/help formatters."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path
from typing import Any

from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.output import DummyOutput, Output
from prompt_toolkit.output.color_depth import ColorDepth
from prompt_toolkit.utils import get_cwidth

from agent.cli.completion import model_display_name
from agent.cli.formatting import _truncate_cells, format_context_meter, format_workspace_path
from agent.cli.lifecycle import TaskStop
from agent.prompts import resolve_agents_md
from agent.runtime.metrics import model_metric_groups, tool_usage_by_model
from agent.version import package_version

_TRUECOLOR_PROGRAMS = frozenset({"vscode", "iTerm.app", "WezTerm", "Alacritty", "ghostty", "WarpTerminal", "Hyper", "rio", "Tabby"})
_TRUECOLOR_TERMS = ("truecolor", "24bit", "kitty", "ghostty", "alacritty", "wezterm", "foot", "konsole", "gnome", "vte")
_HELP_SHORTCUTS = (
    ("Enter", "Submit"), ("Ctrl+J", "Insert a newline"), ("Alt+Enter", "Queue a follow-up"),
    ("Tab", "Accept completion or open subcommand completions"), ("Shift+Tab", "Step back in multi-step interactions"),
    ("Esc", "Cancel, close completion/dialog, or restore queued input"), ("PgUp / PgDn", "Scroll transcript, overflowing panel, or queue"),
    ("Ctrl+Home / End", "Jump to top or bottom of transcript"), ("← / →", "Jump between turns with empty input"),
    ("↑ / ↓", "Navigate completions/options or move cursor by display row"), ("Ctrl+→ / Ctrl+←", "Switch focus to / from Companion"),
    ("Ctrl+P / Alt+P", "Select the next or previous model"), ("Alt+Up", "Restore queued input"),
    ("Ctrl+O", "Expand tool output"), ("Ctrl+A", "Expand SubAgent results"), ("Ctrl+R", "Expand file changes"),
    ("F2", "Reopen a pending interaction"), ("Ctrl+T", "Toggle thinking"), ("Ctrl+B", "Toggle long messages"),
    ("Click card title", "Collapse or expand a tool card"), ("Mouse drag", "Select and copy transcript text"),
    ("Ctrl+V / Alt+V", "Paste image or text"), ("Ctrl+C", "Clear input or exit"), ("Ctrl+D", "Exit"),
)


class UiExecutors:
    """Split long-running agent/OAuth/compaction work from fast interactive UI I/O."""

    def __init__(self) -> None:
        self.run_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="deep-agent-run")
        self.ui_io_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="deep-agent-io")

    async def run_blocking(self, func: Any, /, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(self.run_pool, partial(func, *args, **kwargs))

    async def run_ui_io(self, func: Any, /, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(self.ui_io_pool, partial(func, *args, **kwargs))

    def shutdown(self) -> None:
        self.run_pool.shutdown(wait=False, cancel_futures=True)
        self.ui_io_pool.shutdown(wait=False, cancel_futures=True)


def detect_color_depth(output: Output | None) -> ColorDepth | None:
    if (env_depth := ColorDepth.from_env()) is not None:
        return env_depth
    if output is not None and (isinstance(output, DummyOutput) or getattr(output, "default_color_depth", None) is not None):
        return None
    term = os.environ.get("TERM", "").strip().lower()
    if term == "dumb":
        return ColorDepth.DEPTH_1_BIT
    if term in ("linux", "eterm-color"):
        return ColorDepth.DEPTH_4_BIT
    if (
        os.environ.get("COLORTERM", "").strip().lower() in ("truecolor", "24bit")
        or os.environ.get("WT_SESSION") or os.environ.get("WSL_DISTRO_NAME")
        or os.environ.get("TERM_PROGRAM", "").strip() in _TRUECOLOR_PROGRAMS
        or any(tok in term for tok in _TRUECOLOR_TERMS)
    ):
        return ColorDepth.DEPTH_24_BIT
    return None


class ProcessStdinController:
    """Attach/detach interactive process stdin, queue async writes, and sync PTY size."""

    def __init__(
        self, *, runner: Any, state: Any, dialogs: Any, run_view: Any, lifecycle: Callable[[], Any],
        set_status: Callable[..., None], invalidate: Callable[[], None],
        terminal_size: Callable[[], tuple[int, int]], width: Callable[[], int],
    ) -> None:
        self._runner, self._state, self._dialogs, self._run_view = runner, state, dialogs, run_view
        self._lifecycle, self._set_status, self._invalidate = lifecycle, set_status, invalidate
        self._terminal_size, self._width = terminal_size, width
        self.attached: tuple[str, str] | None = None
        self._pty_size: tuple[int, int] | None = None
        self._queue: deque[tuple[str, str, str, str]] = deque()
        self._task: asyncio.Task[None] | None = None

    @property
    def execution_id(self) -> str | None:
        return self.attached[0] if self.attached is not None else None

    def banner_text(self) -> FormattedText:
        if self.attached is None:
            return FormattedText([])
        exec_id, mode = self.attached
        text = f" ⌨ Process stdin · {exec_id} ({mode}) · Enter send · Ctrl+D EOF · Ctrl+C interrupt · Esc detach (plain input)"
        return FormattedText([("class:process-input-banner", _truncate_cells(text, self._width()))])

    def sync_pty_size(self) -> None:
        if self.attached is None or self.attached[1] != "pty":
            return
        cols, rows = self._terminal_size()
        if (dims := (rows, cols)) == self._pty_size:
            return
        try:
            self._runner.executions.resize(self.attached[0], dims[0], dims[1])
            self._pty_size = dims
        except Exception:  # noqa: BLE001
            pass

    def attach(self, execution_id: str, stdin_mode: str) -> None:
        self.attached, self._pty_size = (execution_id, stdin_mode), None
        self.sync_pty_size()
        self._set_status(f"Process input mode: {execution_id} ({stdin_mode}) · Esc to detach", transient=False)
        self._invalidate()

    def _drop_queued(self, execution_id: str | None = None, *, cancel_task: bool = False) -> None:
        self._queue = deque() if execution_id is None else deque(i for i in self._queue if i[0] != execution_id)
        if cancel_task and self._task is not None and not self._task.done():
            self._task.cancel()
            self._task = None

    def detach(self, *, announce: bool = True, reason: str = "", drop_pending: bool = False) -> None:
        if self.attached is None:
            if drop_pending:
                self._drop_queued(None, cancel_task=True)
            return
        exec_id = self.attached[0]
        self.attached = self._pty_size = None
        if drop_pending:
            self._drop_queued(exec_id, cancel_task=True)
        if announce:
            self._set_status(reason or f"Detached from process {exec_id} (still running)")
        self._invalidate()

    def on_execution_finished(self, execution_id: str) -> None:
        if execution_id:
            self._drop_queued(execution_id)
            if self.execution_id == execution_id:
                self.detach(reason=f"Process {execution_id} finished · returned to chat input", drop_pending=True)

    def handle_command(self, arg: str) -> None:
        text = arg.strip()
        if text.lower() in {"off", "detach"}:
            self._set_status("Not attached to any process") if self.attached is None else self.detach()
            return
        active = self._runner.executions.list_active()
        if text:
            matches = [it for it in active if (eid := str(it.get("execution_id") or "")) == text or eid.startswith(text)]
            if not matches:
                self._state.add_system(f"No active interactive process matching {text!r}.", error=True)
            elif len(matches) > 1:
                self._state.add_system(f"Multiple active processes match {text!r}; pass the full execution_id.", error=True)
            else:
                self.attach(str(matches[0]["execution_id"]), str(matches[0].get("stdin_mode") or "pipe"))
            return
        if not active:
            self._state.add_system("No active interactive process (pipe/pty) in this session.")
            return
        if len(active) == 1:
            self.attach(str(active[0]["execution_id"]), str(active[0].get("stdin_mode") or "pipe"))
            return
        if self._dialogs.current is not None:
            self._set_status("Finish the current interaction before attaching to a process")
            return

        def _on_pick(_c: Any, res: Any) -> None:
            if not res.submitted:
                self._set_status("Process attach cancelled")
                return
            eid = str(res.value or "")
            if (match := next((it for it in self._runner.executions.list_active() if it.get("execution_id") == eid), None)) is None:
                self._state.add_system(f"Process {eid or '<unknown>'} is no longer running.", error=True)
            else:
                self.attach(str(match["execution_id"]), str(match.get("stdin_mode") or "pipe"))

        self._dialogs.show_select(
            "Attach process stdin",
            [{"value": str(it["execution_id"]), "label": f"{it['execution_id']} ({it.get('stdin_mode')})", "description": str(it.get("command") or "")[:80]} for it in active],
            kind="process_attach", field_id="execution_id", label="Process",
            question="Select a running interactive process. Plain process input is not a secure credential channel.", on_finish=_on_pick,
        )

    def _send_sync(self, exec_id: str, chars: str, action: str) -> Exception | None:
        try:
            self._runner.executions.send_input(exec_id, chars=chars, action=action)
            return None
        except (KeyError, ValueError, OSError, TimeoutError, NotImplementedError) as exc:
            return exc

    def _finish_send(self, exec_id: str, mode: str, chars: str, action: str, error: Exception | None) -> bool:
        exiting = self._lifecycle().exiting
        if isinstance(error, KeyError):
            self._drop_queued(exec_id)
            if self.execution_id == exec_id:
                self.detach(reason=f"Process {exec_id} finished · returned to chat input")
            return False
        if error is not None:
            if not exiting:
                msg = str(error)
                self._state.add_system(f"Process input error ({exec_id}): {msg}", error=True)
                if any(tok in msg.lower() for tok in ("already finished", "not running", "has finished")):
                    self._drop_queued(exec_id)
                    if self.execution_id == exec_id:
                        self.detach(reason=f"Process {exec_id} ended · returned to chat input")
                else:
                    self._set_status(f"Process input error: {msg}")
            return False
        if not exiting:
            verb = "EOF" if (action == "close" or chars == "\x04") else "interrupt" if (action == "cancel" or chars == "\x03") else "input"
            self._set_status(f"Sent {verb} to {exec_id} ({mode})")
        return True

    def deliver_sync(self, exec_id: str, mode: str, chars: str, action: str) -> bool:
        return self._finish_send(exec_id, mode, chars, action, self._send_sync(exec_id, chars, action))

    async def _dispatch_item(self, exec_id: str, mode: str, chars: str, action: str) -> bool:
        return self._finish_send(exec_id, mode, chars, action, await asyncio.to_thread(self._send_sync, exec_id, chars, action))

    async def _drain_queue(self) -> None:
        try:
            while self._queue:
                if self._lifecycle().exiting:
                    self._queue.clear()
                    return
                exec_id, mode, chars, action = self._queue.popleft()
                if not await self._dispatch_item(exec_id, mode, chars, action) and self.execution_id != exec_id:
                    self._drop_queued(exec_id)
        finally:
            if self._task is asyncio.current_task():
                self._task = None

    async def flush(self) -> None:
        while self._task is not None and not self._task.done():
            try:
                await asyncio.shield(self._task)
            except asyncio.CancelledError:
                break

    def send(self, *, chars: str = "", action: str = "write") -> bool:
        if self.attached is None or self._lifecycle().exiting:
            return False
        exec_id, mode = self.attached
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = self._run_view.loop
        if loop is None or not loop.is_running():
            return self.deliver_sync(exec_id, mode, chars, action)
        if action == "cancel" or (action == "write" and chars == "\x03"):
            self._drop_queued(exec_id)
            self._set_status(f"Interrupting {exec_id} ({mode})…")
            self._lifecycle().spawn(self._dispatch_item(exec_id, mode, chars if action == "write" else "", action), stop=TaskStop.CANCEL, name="process-stdin-cancel")
            return True
        self._queue.append((exec_id, mode, chars, action))
        self._set_status(f"Sending {'EOF' if (action == 'close' or chars == '\x04') else 'input'} to {exec_id} ({mode})…")
        if self._task is None or self._task.done():
            self._task = self._lifecycle().spawn(self._drain_queue(), stop=TaskStop.CANCEL, name="process-stdin")
        return True


def format_help_panel(commands: Iterable[Any]) -> str:
    cmd_rows = [(f"/{item.name}", item.description) for item in commands]
    width = max(get_cwidth(lbl) for lbl, _ in [*_HELP_SHORTCUTS, *cmd_rows])
    rows = lambda entries: "\n".join(lbl + " " * (width - get_cwidth(lbl) + 2) + val for lbl, val in entries)
    return f"Keyboard shortcuts\n{rows(_HELP_SHORTCUTS)}\n\nCommands\n{rows(cmd_rows)}"


def format_status_panel(runner: Any, state: Any, workspace: Path, title: str) -> tuple[str, tuple[tuple[int, int, str], ...]]:
    model, sid = runner.current_model(), runner.thread_id
    perms, ssh = f"{runner.sandbox_mode()}/{runner.permission_mode().value}", runner.ssh_status()
    cfg_dir = (
        (runner.settings.config_dir if getattr(runner, "settings", None) is not None else None)
        or getattr(getattr(runner, "_sandbox_config", None), "protected_config_dir", None)
    )
    agents_md = resolve_agents_md(workspace, config_dir=cfg_dir)
    agents_lbl = f"{format_workspace_path(agents_md[1])} ({agents_md[0]})" if agents_md is not None else "<none>"
    if ssh.get("active"):
        server_lbl = f"SSH · {ssh['alias']} ({ssh['target']}){'' if ssh.get('connected') else ' [DISCONNECTED]'}"
        dir_lbl, perm_lbl = f"{ssh['remote_dir']} (local: {format_workspace_path(workspace)})", f"{perms} (ssh-scope/permission, no bwrap)"
    else:
        server_lbl, dir_lbl, perm_lbl = "local AgentRuntime", format_workspace_path(workspace), f"{perms} (sandbox/permission)"
    rows = [
        ("Model", f"{model.model if model else 'fixed model'} (reasoning {runner.reasoning_effort()})"),
        ("Model provider", model.source if model and model.source else "<unknown>"),
        ("Directory", dir_lbl), ("Permissions", perm_lbl),
        ("AGENTS.md", agents_lbl),
        ("Thread name", title if title and title != sid else "<none>"), ("Session", sid or "<none>"),
    ]
    if ssh.get("active") and ssh.get("forwards"):
        rows.append(("SSH forwards", ", ".join(f"127.0.0.1:{lp}→:{rp}" for lp, rp in sorted(ssh["forwards"].items()))))
    heading, row = f">_ DeepAgent CLI (v{package_version()})", lambda lbl, val: f"{lbl + ':':<21}{val}"
    ctx = format_context_meter(state.usage, runner.context_window(), empty_session=state.context_pristine and not state.running)
    lines = [heading, "", "Visit https://github.com/ADaozz/deep_agent_cli to view project.", "", row("Server", server_lbl), "", *(row(l, v) for l, v in rows), "", row("Context window", ctx)]
    return "\n".join(lines), ((0, 2, "brand"), (2, len(heading), "bold"))


def format_model_metrics(runner: Any, state: Any) -> str:
    model = runner.current_model()
    groups = model_metric_groups(state.model_metrics_history) or model_metric_groups([{"model": model.model if model is not None else "unknown", "reasoning_effort": runner.reasoning_effort()}])
    sections = []
    for g in groups:
        label = f"{g['model']}-{g['reasoning_effort']}" if g["reasoning_effort"] != "default" else g["model"]
        metrics = "\n".join(f"  {n}: {f'{v:.1f}' if v is not None else '--'}" for n, v in (("5% low TPS", g["tps_low"]), ("5% top TPS", g["tps_top"]), ("Average TPS", g["tps_average"])))
        sections.append(f"{label}\n{metrics}")
    return "\n\n".join(sections)


def format_tool_usage(state: Any) -> str:
    models, rows = tool_usage_by_model(state.model_metrics_history)
    if not rows:
        return "Tool usage: none yet"
    table = [["Tool", *models], *([name, *(str(r.get(m, 0)) for m in models)] for name, r in rows)]
    widths = [max(get_cwidth(line[i]) for line in table) for i in range(len(table[0]))]
    return "Tool usage\n" + "\n".join(
        "  " + "  ".join([line[0] + " " * (widths[0] - get_cwidth(line[0])), *(" " * (widths[i] - get_cwidth(c)) + c for i, c in enumerate(line[1:], 1))]).rstrip()
        for line in table
    )


def format_status_details_panel(runner: Any, state: Any) -> str:
    names = runner.prepared.model_tool_names
    tool_line = f"Tools: {len(names)}" + (f" · {', '.join(names)}" if names else "")
    model, p_model, p_effort = runner.current_model(), runner.pending_model(), runner.pending_reasoning_effort()
    model_line = (
        f"Model: {model_display_name(model)} · reasoning: {runner.reasoning_effort()}"
        + (f" → {model_display_name(p_model)} (pending)" if p_model else "")
        + f"\nInputs: {', '.join(model.input)}\n"
        if model is not None else "Model: (fixed)\n"
    )
    if p_effort is not None:
        model_line += f"Reasoning: {runner.reasoning_effort()} → {p_effort} (pending)\n"
    return f"Status: {'running' if state.running else 'idle'}\n{model_line}{tool_line}\n{format_model_metrics(runner, state)}\n\n{format_tool_usage(state)}"
