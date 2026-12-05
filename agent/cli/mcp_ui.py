"""`/mcp` command, operation controller, and ModalHost add wizard."""

from __future__ import annotations

import asyncio
from functools import partial
from typing import Any

from agent.cli.lifecycle import TaskStop
from agent.cli.modal_host import ModalResult
from agent.mcp.contracts import ServerStatus
from agent.runtime.contracts import InterruptKind
from agent.runtime.permissions import PermissionMode

_USAGE = "Usage: /mcp, /mcp enable, /mcp disable, /mcp add, /mcp remove <name>, /mcp test <name>, /mcp tools <name>"
_DISABLED_HINT = "MCP is disabled. Run /mcp enable first."
_MCP_OPERATION_RUNNING = "MCP operation running"


class MCPController:
    """Owns MCP background operation generation, busy state, and publish coalescing."""

    def __init__(self) -> None:
        self.busy = False
        self.operation_id = 0
        self.operation: asyncio.Task[object] | None = None
        self.quiet_settled = False
        self.publish_revision: int | None = None
        self.publish_outcome: str | None = None
        self._switch_lock: asyncio.Lock | None = None
        self._publish_lock: asyncio.Lock | None = None

    @property
    def switch_lock(self) -> asyncio.Lock:
        if self._switch_lock is None:
            self._switch_lock = asyncio.Lock()
        return self._switch_lock

    def try_begin(self, *, force: bool = False) -> int | None:
        if self.busy and not force:
            return None
        self.busy = True
        self.quiet_settled = False
        self.operation_id += 1
        return self.operation_id

    def finish(self, operation_id: int) -> None:
        if self.operation_id == operation_id:
            self.busy = False

    def owns(self, operation_id: int) -> bool:
        return self.operation_id == operation_id

    @property
    def publish_lock(self) -> asyncio.Lock:
        if self._publish_lock is None:
            self._publish_lock = asyncio.Lock()
        return self._publish_lock

    def cached_publish(self, revision: int, *, dirty: bool) -> str | None:
        if self.publish_revision != revision:
            return None
        if self.publish_outcome == "failed":
            return "failed"
        if self.publish_outcome == "applied" and not dirty:
            return "applied"
        return None

    def remember_publish(self, revision: int, outcome: str, *, current_revision: int) -> None:
        if current_revision == revision:
            self.publish_revision = revision
            self.publish_outcome = outcome


async def handle_mcp_command(app: Any, arg: str) -> None:
    manager = getattr(app.runner, "mcp", None)
    if manager is None:
        app.state.add_system("MCP is not available in this session.", error=True)
        return
    text = arg.strip()
    if not text:
        _show_mcp_status(app, manager, panel=True)
        return
    command, _, rest = text.partition(" ")
    rest = rest.strip()
    if command in {"enable", "disable"}:
        if rest:
            app.state.add_system(f"Usage: /mcp {command}", error=True)
            return
        await _set_mcp_enabled(app, command == "enable")
        return
    if manager.config_error:
        app.state.add_system(manager.describe(), error=True)
        return
    if not manager.enabled:
        app.state.add_system(_DISABLED_HINT, error=True)
        return
    if command == "add":
        if rest:
            app.state.add_system("Usage: /mcp add", error=True)
        elif app.mcp_controller.busy:
            app.set_status("MCP operation still running")
        else:
            _begin_add(app)
        return
    if command == "remove":
        if not rest or " " in rest:
            app.state.add_system("Usage: /mcp remove <name>", error=True)
            return
        await _wait_operation(app, _start_operation(app, partial(manager.remove, rest)))
        return
    if command in {"test", "tools"}:
        if not rest or " " in rest:
            app.state.add_system(f"Usage: /mcp {command} <name>", error=True)
            return
        if command == "tools":
            _show_tools(app, manager, rest)
        else:
            await _wait_operation(app, _start_operation(app, partial(manager.test, rest)))
        return
    app.state.add_system(_USAGE, error=True)


def _cancel_add(app: Any) -> None:
    app.set_status("MCP add cancelled")


def _begin_add(app: Any) -> None:
    if app.dialogs.current is not None:
        app.set_status("Finish the current interaction before adding an MCP server")
        return

    def _after_name(_ctrl: Any, res: ModalResult[str]) -> None:
        if not res.submitted:
            _cancel_add(app)
            return
        _step_transport(app, {"name": res.value or ""})

    app.dialogs.show_prompt(
        "Add MCP server",
        kind="mcp_name", field_id="name", label="Name",
        question="Unique server name.", on_finish=_after_name,
    )


def _step_transport(app: Any, draft: dict[str, str]) -> None:
    def _after_transport(_ctrl: Any, res: ModalResult[Any]) -> None:
        if not res.submitted:
            _cancel_add(app)
            return
        transport = str(res.value or "")
        next_draft = {**draft, "transport": transport}
        if transport == "stdio":
            question, label = "Host command, outside the sandbox. Example: python server.py", "Host command"
        else:
            question, label = "URL, for example https://mcp.example.com/mcp", "URL"

        def _after_target(_c: Any, target_res: ModalResult[str]) -> None:
            if not target_res.submitted:
                _cancel_add(app)
                return
            with_target = {**next_draft, "target": target_res.value or ""}
            if transport == "stdio":
                _ask_confirm(app, with_target)
            else:
                _step_auth(app, with_target)

        app.dialogs.show_prompt(
            "Add MCP server",
            kind="mcp_target", field_id="target", label=label,
            question=question, on_finish=_after_target,
        )

    app.dialogs.show_select(
        "Add MCP server",
        [
            {"value": "streamable_http", "label": "Streamable HTTP", "description": "Remote URL"},
            {"value": "stdio", "label": "stdio", "description": "Command on this host"},
        ],
        kind="mcp_transport", field_id="transport", label="Transport",
        question=f"How should {draft['name']} connect?", on_finish=_after_transport,
    )


def _step_auth(app: Any, draft: dict[str, str]) -> None:
    def _after_auth(_ctrl: Any, res: ModalResult[Any]) -> None:
        if not res.submitted:
            _cancel_add(app)
            return
        auth = str(res.value or "none")
        next_draft = {**draft, "auth": auth}
        if auth != "bearer":
            _ask_confirm(app, next_draft)
            return

        def _after_token(_c: Any, tok_res: ModalResult[str]) -> None:
            if not tok_res.submitted:
                _cancel_add(app)
                return
            _ask_confirm(app, {**next_draft, "token_env": tok_res.value or ""})

        app.dialogs.show_prompt(
            "Add MCP server",
            kind="mcp_token", field_id="token_env", label="Environment variable",
            question="Environment variable name. Do not paste the token.", on_finish=_after_token,
        )

    app.dialogs.show_select(
        "Add MCP server",
        [
            {"value": "none", "label": "None", "description": ""},
            {"value": "bearer", "label": "Bearer token", "description": "Read from an environment variable"},
            {"value": "oauth", "label": "OAuth", "description": "FastMCP opens a browser"},
        ],
        kind="mcp_auth", field_id="auth", label="Auth",
        question="Bearer uses an environment variable. OAuth opens a browser.", on_finish=_after_auth,
    )


def _ask_confirm(app: Any, draft: dict[str, str]) -> None:
    if app.runner.permission_mode() is PermissionMode.ALLOW:
        _commit_add(app, draft)
        return

    def _after_confirm(_ctrl: Any, res: ModalResult[bool]) -> None:
        if not res.submitted or not res.value:
            _cancel_add(app)
            return
        _commit_add(app, draft)

    app.dialogs.show_confirm(
        "Add this MCP server?", _summary(draft),
        kind="mcp_confirm", label="Save",
        confirm_label="Add server", cancel_label="Cancel",
        confirm_description="Save and connect", cancel_description="No change",
        confirm_value="add", cancel_value="cancel", on_finish=_after_confirm,
    )


def _summary(draft: dict[str, str]) -> str:
    lines = [f"Name: {draft.get('name', '')}", f"Transport: {draft.get('transport', '')}"]
    if draft.get("transport") == "stdio":
        lines.extend(["Host command, outside the sandbox:", draft.get("target") or "<missing command>"])
    else:
        auth = draft.get("auth") or "none"
        lines.extend(["URL: " + draft.get("target", ""), f"Auth: {auth}"])
        if auth == "bearer":
            lines.append(f"Token variable: {draft.get('token_env', '')}")
        elif auth == "oauth":
            lines.append("OAuth opens a browser.")
    return "\n".join(lines)


def _commit_add(app: Any, draft: dict[str, str]) -> None:
    transport = draft.get("transport") or ""
    fields: dict[str, Any] = {
        "name": draft.get("name") or "",
        "transport": transport,
        "auth_type": draft.get("auth") or "none",
        "token_env": draft.get("token_env") or "",
        ("command" if transport == "stdio" else "url"): draft.get("target") or "",
    }
    _start_operation(app, partial(app.runner.mcp.add_from_fields, authorize_secrets=True, **fields))


def _cli_exiting(app: Any) -> bool:
    lifecycle = getattr(app, "lifecycle", None)
    return lifecycle is not None and lifecycle.exiting


def _start_operation(
    app: Any, operation: Any, *, quiet_success: bool = False, force: bool = False,
) -> asyncio.Task | None:
    if _cli_exiting(app):
        return None
    controller: MCPController = app.mcp_controller
    op_id = controller.try_begin(force=force)
    if op_id is None:
        app.set_status("MCP operation still running")
        return None
    app.set_status(_MCP_OPERATION_RUNNING, transient=False)
    epoch = app.runner.mcp.switch_epoch

    async def run() -> None:
        try:
            result = await (asyncio.to_thread(operation) if quiet_success else app._run_blocking(operation))
            if _cli_exiting(app):
                return
            if app.runner.mcp.switch_epoch != epoch:
                if app.runner.mcp.toolset_dirty():
                    await _coalesced_publish(app)
                return
            if quiet_success:
                if not result.ok:
                    app.state.add_system(result.message, error=True)
                if app.runner.mcp.toolset_dirty():
                    await _coalesced_publish(app)
                    if app.runner.mcp.switch_epoch == epoch:
                        _announce_published_switch(app)
                _finish_quiet_success(app, op_id, epoch)
                return
            app.state.add_system(result.message, error=not result.ok)
            if not _switch_status_visible(app):
                app.set_status("MCP operation finished" if result.ok else "MCP operation failed; you can retry", transient=False)
            if app.runner.mcp.toolset_dirty():
                await _apply_when_idle(app)
        except Exception as exc:  # noqa: BLE001
            if _cli_exiting(app) or app.runner.mcp.switch_epoch != epoch:
                return
            app.state.add_system(f"MCP operation failed: {str(exc)[:400]}", error=True)
            app.set_status("MCP operation failed; you can retry", transient=False)
        finally:
            controller.finish(op_id)
            if not _cli_exiting(app):
                app.application.invalidate()

    lifecycle = getattr(app, "lifecycle", None)
    controller.operation = (
        asyncio.create_task(run())
        if lifecycle is None
        else lifecycle.spawn(run(), stop=TaskStop.OBSERVE, name="mcp-operation")
    )
    return controller.operation


async def _wait_operation(app: Any, task: asyncio.Task | None) -> None:
    if task is None:
        return
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        if not _cli_exiting(app):
            app.state.add_system("Wait cancelled. The MCP operation is still running.")


def _apply_when_idle_worker(runner: Any) -> list[Any] | None:
    events: list[Any] = []
    return events if runner.apply_pending_config_if_idle(events.append, lock_timeout=5) else None


def disabled_status_text(manager: Any) -> str:
    count = len(manager.list_servers()) + len(manager.invalid_servers())
    summary = "No MCP servers are configured." if count == 0 else ("1 server configured." if count == 1 else f"{count} servers configured.")
    return "\n".join(["MCP: Disabled", "", summary, "Connections and tools are inactive."])


def _queued_switch_text(enabled: bool, *, approval: bool) -> str:
    lines = [f"MCP {'enable' if enabled else 'disable'} queued until the next safe point.", "Finish the current operation first."]
    if approval:
        lines.append("Resolve the pending approval first.")
    return "\n".join(lines)


def _switch_block_reason(app: Any) -> str | None:
    if getattr(app.state, "running", False):
        return "running"
    current = app.runner.current_interrupt()
    if current is None:
        return None
    return "approval" if current.kind is InterruptKind.WAITING_CONFIRMATION else "busy"


async def _set_mcp_enabled(app: Any, enabled: bool) -> None:
    async with app.mcp_controller.switch_lock:
        manager = app.runner.mcp
        if manager.config_error:
            app.state.add_system(manager.describe(), error=True)
            return
        if manager.enabled is enabled:
            epoch, changed = manager.switch_epoch, False
        else:
            result = await app._run_blocking(partial(manager.set_enabled, enabled))
            if not result.ok:
                app.state.add_system(result.message, error=True)
                app.set_status("MCP update failed", transient=False)
                return
            epoch, changed = manager.switch_epoch, True
    if manager.switch_epoch != epoch:
        return
    if not changed:
        _show_mcp_status(app, manager)
        return
    if enabled:
        if app.runner.mcp.switch_epoch == epoch:
            _start_operation(app, app.runner.mcp.connect_pending, quiet_success=True, force=True)
        if manager.switch_epoch != epoch:
            return
    await _report_switch(app, enabled, epoch)


def _shown_status(app: Any) -> str:
    state = getattr(app, "state", None)
    return (getattr(state, "status", None) if state is not None else None) or getattr(app, "status", "") or ""


def _finish_quiet_success(app: Any, op_id: int, epoch: int) -> None:
    manager = getattr(app.runner, "mcp", None)
    if not app.mcp_controller.owns(op_id) or manager is None or manager.switch_epoch != epoch or getattr(app.state, "running", False):
        return
    app.mcp_controller.quiet_settled = True
    if _shown_status(app) == _MCP_OPERATION_RUNNING:
        app.set_status("Ready", transient=False)


def _switch_status_visible(app: Any) -> bool:
    texts = [getattr(app, "status", "") or "", getattr(getattr(app, "state", None), "status", "") or ""]
    return any(
        t.startswith(("MCP:", "MCP enable", "MCP disable", "MCP update failed", "MCP tool update"))
        for t in texts
    )


def _announce_published_switch(app: Any) -> None:
    manager = app.runner.mcp
    if manager.consume_switch_notice() is not None:
        _show_mcp_status(app, manager)


async def _coalesced_publish(app: Any) -> str:
    async with app.mcp_controller.publish_lock:
        manager = app.runner.mcp
        revision = manager.toolset_revision
        if (cached := app.mcp_controller.cached_publish(revision, dirty=manager.toolset_dirty())) is not None:
            return cached
        outcome = await _publish_mcp_toolset(app)
        app.mcp_controller.remember_publish(revision, outcome, current_revision=manager.toolset_revision)
        return outcome


async def _publish_mcp_toolset(app: Any) -> str:
    if _switch_block_reason(app) is not None:
        return "queued"
    events = await app._run_blocking(_apply_when_idle_worker, app.runner)
    if events is None:
        return "queued"
    for event in events:
        app.run_events._apply_event(event, announce=False)
    if any(getattr(event, "type", "") == "runtime_config_failed" for event in events):
        return "failed"
    return "queued" if app.runner.mcp.toolset_dirty() else "applied"


async def _report_switch(app: Any, enabled: bool, epoch: int) -> None:
    manager = app.runner.mcp
    if manager.switch_epoch != epoch:
        return
    outcome = await _coalesced_publish(app)
    if manager.switch_epoch != epoch:
        return
    if outcome == "failed":
        app.set_status("MCP tool update failed; retry at the next safe point", transient=False)
    elif outcome != "applied":
        app.state.add_system(_queued_switch_text(enabled, approval=_switch_block_reason(app) == "approval"))
        app.set_status(f"MCP {'enable' if enabled else 'disable'} queued", transient=False)
    else:
        _announce_published_switch(app)


def _show_mcp_switch_notice(app: Any, text: str) -> None:
    if _shown_status(app) in {
        _MCP_OPERATION_RUNNING, "MCP enable queued", "MCP disable queued",
        "MCP change queued until the current run reaches a safe point",
        "MCP update failed", "MCP tool update failed; retry at the next safe point", "MCP config error",
    }:
        previous = "Working…  Esc to cancel" if app.state.running else ("Waiting for input" if app.dialogs.current is not None else "Ready")
        app.set_status(previous, transient=False)
    app.set_status(text)


def _show_mcp_status(app: Any, manager: Any, *, panel: bool = False) -> None:
    if manager.config_error:
        app.state.add_system(manager.describe(), error=True)
        app.set_status("MCP config error", transient=False)
        return
    if not manager.enabled and manager.toolset_dirty():
        app.state.add_system(_queued_switch_text(False, approval=_switch_block_reason(app) == "approval"))
        app.set_status("MCP disable queued", transient=False)
        return
    if not manager.enabled:
        text = disabled_status_text(manager)
        (app.state.add_command_panel("/mcp", text) if panel else app.state.add_system(text))
        _show_mcp_switch_notice(app, "MCP: Disabled")
        return
    text, spans = _enabled_listing(manager)
    (app.state.add_command_panel("/mcp", text, styled_spans=spans) if panel else app.state.add_system(text, styled_spans=spans))
    _show_mcp_switch_notice(app, "MCP: Enabled")


def _enabled_listing(manager: Any) -> tuple[str, tuple[tuple[int, int, str], ...]]:
    rows = [
        (s.config.name, "failed" if s.status is ServerStatus.ERROR else s.status.value, s.tool_count if s.status is ServerStatus.CONNECTED else 0)
        for s in manager.list_servers()
    ]
    rows.extend((name, "failed", 0) for name in manager.invalid_servers())
    lines = ["MCP: Enabled", "", "Servers:"]
    spans: list[tuple[int, int, str]] = []
    if not rows:
        lines.append("  (none)")
    else:
        name_w = max(len(n) for n, _, _ in rows)
        status_w = max(len(st) for _, st, _ in rows)
        offset = len("\n".join(lines)) + 1
        for name, status, count in rows:
            prefix = f"  {name:<{name_w}}  "
            line = f"{prefix}{status}{' ' * (status_w - len(status) + 2)}{count} tools"
            spans.append((offset + len(prefix), offset + len(prefix) + len(status), "green" if status == "connected" else "red"))
            lines.append(line)
            offset += len(line) + 1
    return "\n".join(lines), tuple(spans)


def _show_tools(app: Any, manager: Any, name: str) -> None:
    state = manager.get(name)
    if state is None:
        app.state.add_system(manager.invalid_message(name) or f"No MCP server named {name}.", error=True)
        return
    if not state.tools:
        app.state.add_command_panel(f"/mcp tools {name}", "\n".join([
            f"{name} is {state.status.value}. {state.error}".strip(),
            *(f"Warning: {note}" for note in state.warnings),
        ]))
        return
    lines = [f"{name} · {state.status.value} · {len(state.tools)} tools"]
    lines.extend(f"- {t.name}: {' '.join((t.description or '').split())[:180]}" for t in state.tools)
    lines.extend(f"Warning: {note}" for note in state.warnings)
    app.state.add_command_panel(f"/mcp tools {name}", "\n".join(lines))


async def _apply_when_idle(app: Any, *, announce_status: bool = True) -> bool:
    events = None if app.state.running else await app._run_blocking(_apply_when_idle_worker, app.runner)
    if events is None:
        if announce_status and not _switch_status_visible(app):
            app.set_status("MCP change queued until the current run reaches a safe point", transient=False)
        return False
    for event in events:
        app.run_events._apply_event(event, announce=False)
    if any(getattr(event, "type", "") == "runtime_config_failed" for event in events):
        if announce_status and not _switch_status_visible(app):
            app.set_status("MCP tool update failed; retry at the next safe point", transient=False)
        return False
    if announce_status and not _switch_status_visible(app):
        app.set_status("MCP tools updated", transient=False)
    return not app.runner.mcp.toolset_dirty()
