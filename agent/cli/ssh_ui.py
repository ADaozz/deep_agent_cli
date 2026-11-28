"""`/ssh` management modal, subcommands, TOFU host-key confirmation, and SecretStore auth."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import shlex
from typing import Any

from agent.cli.interactions import InteractionController
from agent.cli.lifecycle import TaskStop
from agent.secrets.store import ManagedStorage, SecretAccessError
from agent.ssh.askpass import KnownHostStatus
from agent.ssh.config import SSHConfigError, SSHHostProfile, validate_alias, validate_scope
from agent.ssh.transport import SSHAuthRequiredError, SSHDisconnectedError, SSHError


_USAGE = (
    "Usage: /ssh, /ssh [connect] <alias|user@host[:port][:/dir]>, "
    "/ssh disconnect [--force] [--keep-bg|--stop-services], /ssh reconnect, "
    "/ssh status, /ssh add, /ssh remove <alias>, "
    "/ssh upload <local> <remote>, /ssh download <remote> <local>, "
    "/ssh forward [local:]remote, /ssh unforward <local>"
)


def _ssh_busy(app: Any) -> bool:
    task = getattr(app, "_ssh_task", None)
    return task is not None and not task.done()


def _format_status(app: Any) -> str:
    runner = app.runner
    status = runner.ssh_status()
    profiles, errors = runner.ssh.list_profiles()
    lines: list[str] = []
    if status.get("active"):
        state = "connected" if status.get("connected") else f"DISCONNECTED ({status.get('disconnect_reason') or 'lost'})"
        lines.append(f"Active target: {status['alias']} ({status['target']}) · {state}")
        lines.append(f"Remote dir:    {status['remote_dir']} · scope={status['scope']} (no local bwrap sandbox)")
        lines.append(f"Remote host:   {status.get('os_name', 'unknown')} · user={status.get('user', 'unknown')}")
        forwards = status.get("forwards") or {}
        if forwards:
            fwd_text = ", ".join(f"127.0.0.1:{lp}→remote:{rp}" for lp, rp in sorted(forwards.items()))
            lines.append(f"Port forwards: {fwd_text}")
        else:
            lines.append("Port forwards: none")
        services = getattr(app.companion, "services", ()) or ()
        remote_svcs = [s for s in services if str(getattr(s, "target", "")).startswith("ssh:")]
        if remote_svcs:
            svc_text = ", ".join(
                f"{s.name}(PID {s.pid}{''.join(f' :{p}' for p in s.ports)})"
                for s in remote_svcs[:6]
            )
            lines.append(f"Remote services: {svc_text}")
    else:
        lines.append("Active target: local workspace (not connected to SSH)")
    if profiles:
        lines.append("")
        lines.append("Available hosts:")
        for item in profiles:
            cred = " · cred" if item.credential_ref else ""
            lines.append(
                f"  {item.alias}  {item.display_target()}  dir={item.remote_dir}  [{item.source}{cred}]"
            )
    for alias, err in errors.items():
        lines.append(f"Config error ({alias}): {err}")
    return "\n".join(lines)


def _open_menu(app: Any) -> None:
    runner = app.runner
    status = runner.ssh_status()
    profiles, _errors = runner.ssh.list_profiles()
    options: list[dict[str, str]] = []
    if status.get("active"):
        alias = status["alias"]
        if not status.get("connected"):
            options.append({
                "value": "reconnect",
                "label": f"Reconnect · {alias}",
                "description": f"Reconnect to {status['target']}",
            })
        options.append({
            "value": "disconnect",
            "label": f"Disconnect · {alias}",
            "description": "Return to local workspace execution",
        })
        options.append({
            "value": "status",
            "label": "Show SSH status & forwards",
            "description": f"{status['remote_dir']} · scope={status['scope']}",
        })
    for item in profiles:
        marker = " · active" if status.get("active") and status.get("alias") == item.alias else ""
        options.append({
            "value": f"connect:{item.alias}",
            "label": f"Connect · {item.alias}{marker}",
            "description": f"{item.display_target()} ({item.remote_dir}) [{item.source}]",
        })
    options.append({
        "value": "add",
        "label": "Add SSH host profile",
        "description": "Save non-sensitive host metadata to ~/.deep-agent/ssh.json",
    })
    if any(item.source == "saved" for item in profiles):
        options.append({
            "value": "remove",
            "label": "Remove saved SSH host",
            "description": "Delete a saved host from ~/.deep-agent/ssh.json",
        })
    title = f"SSH ({status['alias']})" if status.get("active") else "SSH remote hosts"
    question = (
        f"Connected to {status['alias']} ({status['target']})."
        if status.get("active") and status.get("connected")
        else (
            f"Disconnected from {status['alias']}. Reconnect or return to local."
            if status.get("active")
            else "Connect to a remote SSH host or manage saved profiles."
        )
    )
    app.dialogs.current = InteractionController(
        kind="ssh_menu",
        title=title,
        question=question,
        fields=[{
            "id": "action",
            "type": "single_select",
            "label": "Action",
            "required": True,
            "options": options,
        }],
    )
    app.set_status("Select an SSH action", transient=False, panel_hint=True)
    app.application.invalidate()


def _parse_port_forward(spec: str) -> tuple[int, int]:
    text = spec.strip()
    if ":" in text:
        left, right = text.split(":", 1)
        lp, rp = int(left), int(right)
    else:
        lp = rp = int(text)
    if not (1 <= lp <= 65535 and 1 <= rp <= 65535):
        raise ValueError("Ports must be between 1 and 65535")
    return lp, rp


async def handle_ssh_command(app: Any, arg: str) -> None:
    if app.sessions.waiting:
        app.set_status(app.sessions.wait_status(), transient=False)
        return
    text = arg.strip()
    if not text:
        if app.dialogs.current is not None:
            app.set_status("Finish the current interaction before opening /ssh")
            return
        _open_menu(app)
        return
    try:
        tokens = shlex.split(text)
    except ValueError as exc:
        app.state.add_system(f"Invalid /ssh arguments: {exc}", error=True)
        return
    if not tokens:
        _open_menu(app)
        return

    cmd = tokens[0].lower()
    rest = tokens[1:]

    if cmd == "status":
        app.state.add_command_panel("/ssh status", _format_status(app))
        return

    if cmd in {"disconnect", "off", "local"}:
        force = "--force" in rest
        keep_bg = "--keep-bg" in rest
        stop_services = "--stop-services" in rest
        unknown = [tok for tok in rest if tok not in {"--force", "--keep-bg", "--stop-services"}]
        if unknown or (keep_bg and stop_services):
            app.state.add_system("Usage: /ssh disconnect [--force] [--keep-bg|--stop-services]", error=True)
            return
        await _begin_disconnect(app, force=force, keep_bg=keep_bg, stop_services=stop_services)
        return

    if cmd == "reconnect":
        if rest:
            app.state.add_system("Usage: /ssh reconnect", error=True)
            return
        active_backend = app.runner.active_ssh_backend()
        if active_backend is None:
            app.state.add_system("No active SSH target to reconnect.", error=True)
            return
        _spawn_connect(app, active_backend.profile, is_reconnect=True)
        return

    if cmd == "add":
        if app.dialogs.current is not None:
            app.set_status("Finish the current interaction before adding an SSH host")
            return
        _begin_add_wizard(app)
        return

    if cmd in {"remove", "rm"}:
        if not rest:
            if app.dialogs.current is not None:
                app.set_status("Finish the current interaction before removing an SSH host")
                return
            _begin_remove_picker(app)
            return
        if len(rest) != 1:
            app.state.add_system("Usage: /ssh remove <alias>", error=True)
            return
        if app.runner.ssh.remove_profile(rest[0]):
            app.state.add_system(f"Removed saved SSH host '{rest[0]}'.")
        else:
            app.state.add_system(f"No saved SSH host named '{rest[0]}'.", error=True)
        return

    if cmd == "scope":
        if len(rest) != 1:
            app.state.add_system("Usage: /ssh scope <restricted|full-access>", error=True)
            return
        if not app.runner.is_ssh_active():
            app.state.add_system("Not connected to SSH. Use /sandbox for local workspace scope.", error=True)
            return
        await app.access_selection.select_sandbox(rest[0])
        return

    if cmd in {"upload", "download"}:
        if len(rest) != 2:
            app.state.add_system(f"Usage: /ssh {cmd} <src> <dst>", error=True)
            return
        if app.runner.active_ssh_backend() is None:
            app.state.add_system("Connect to an SSH host first before transferring files.", error=True)
            return
        await _run_transfer(app, cmd, rest[0], rest[1])
        return

    if cmd == "forward":
        if len(rest) != 1:
            app.state.add_system("Usage: /ssh forward [local_port:]remote_port", error=True)
            return
        if not app.runner.is_ssh_active():
            app.state.add_system("Connect to an SSH host first before forwarding ports.", error=True)
            return
        try:
            lp, rp = _parse_port_forward(rest[0])
            await app._run_blocking(app.runner.ssh.forward_port, lp, rp)
        except Exception as exc:  # noqa: BLE001
            app.state.add_system(f"SSH port forward failed: {exc}", error=True)
            return
        app.state.add_system(f"SSH port forward active: 127.0.0.1:{lp} → remote:{rp}")
        app.set_status(f"Forwarding 127.0.0.1:{lp} → :{rp}")
        return

    if cmd == "unforward":
        if len(rest) != 1:
            app.state.add_system("Usage: /ssh unforward <local_port>", error=True)
            return
        try:
            lp = int(rest[0])
        except ValueError:
            app.state.add_system("Local port must be an integer.", error=True)
            return
        try:
            removed = await app._run_blocking(app.runner.ssh.unforward_port, lp)
        except Exception as exc:  # noqa: BLE001
            app.state.add_system(f"SSH port unforward failed: {exc}", error=True)
            return
        if removed:
            app.state.add_system(f"Cancelled SSH port forward on local port {lp}.")
        else:
            app.state.add_system(f"No active SSH port forward on local port {lp}.", error=True)
        return

    if cmd == "connect":
        if len(rest) != 1:
            app.state.add_system("Usage: /ssh connect <alias|user@host[:port][:/dir]>", error=True)
            return
        spec = rest[0]
    elif len(tokens) == 1:
        spec = tokens[0]
    else:
        app.state.add_system(_USAGE, error=True)
        return

    if app.dialogs.current is not None:
        app.set_status("Finish the current interaction before connecting to SSH")
        return
    if _ssh_busy(app):
        app.set_status("An SSH operation is already running")
        return
    try:
        profile = app.runner.ssh.resolve_spec(spec)
    except SSHConfigError as exc:
        app.state.add_system(str(exc), error=True)
        return
    _spawn_connect(app, profile)


async def _run_transfer(app: Any, direction: str, src: str, dst: str) -> None:
    backend = app.runner.active_ssh_backend()
    assert backend is not None
    app.set_status(f"SSH {direction}…", transient=False)
    try:
        if direction == "upload":
            info = await app._run_blocking(backend.upload_local_file, src, dst)
            app.state.add_system(
                f"Uploaded {info['bytes']} byte(s): {info['local_path']} → {backend.profile.alias}:{info['remote_path']}"
            )
        else:
            info = await app._run_blocking(backend.download_remote_file, src, dst)
            app.state.add_system(
                f"Downloaded {info['bytes']} byte(s): {backend.profile.alias}:{info['remote_path']} → {info['local_path']}"
            )
        app.set_status(f"SSH {direction} complete")
    except Exception as exc:  # noqa: BLE001
        app.state.add_system(f"SSH {direction} failed: {exc}", error=True)
        app.set_status(f"SSH {direction} failed")


async def _begin_disconnect(app: Any, *, force: bool, keep_bg: bool, stop_services: bool) -> None:
    active_backend = app.runner.active_ssh_backend()
    if active_backend is None:
        app.state.add_system("Not connected to any SSH host.")
        return
    if (app.state.running or app.runner.list_active_executions()) and not force:
        app.state.add_system(
            "An agent run or interactive remote command is still active. "
            "Wait/cancel it first, or run /ssh disconnect --force.",
            error=True,
        )
        return
    if keep_bg or stop_services:
        await _execute_disconnect(app, stop_services=stop_services, force=force)
        return

    services = await app._run_blocking(active_backend.list_remote_services)
    if not services:
        await _execute_disconnect(app, stop_services=False, force=force)
        return

    listing = "\n".join(
        f"  • {svc.name} (PID {svc.pid}{''.join(f' :{p}' for p in svc.ports)})"
        for svc in services[:8]
    )
    extra = f"\n  … and {len(services) - 8} more" if len(services) > 8 else ""
    alias = active_backend.profile.alias
    app._ssh_draft = {"force": force, "alias": alias, "service_count": len(services)}
    app.dialogs.current = InteractionController(
        kind="ssh_disconnect_services",
        title=f"Disconnect SSH ({alias})",
        question=f"Remote background services started by this CLI are still running:\n{listing}{extra}",
        fields=[{
            "id": "choice",
            "type": "single_select",
            "label": "Remote background services",
            "required": True,
            "options": [
                {"value": "keep", "label": "Keep remote background services running and disconnect (Recommended)", "description": ""},
                {"value": "stop", "label": "Stop all CLI-started remote services and disconnect", "description": ""},
                {"value": "cancel", "label": "Cancel disconnect", "description": ""},
            ],
        }],
    )
    app.set_status("Confirm remote background services before disconnecting", transient=False)
    app.application.invalidate()


async def _execute_disconnect(app: Any, *, stop_services: bool, force: bool = False) -> None:
    active_backend = app.runner.active_ssh_backend()
    alias = (
        active_backend.profile.alias
        if active_backend is not None
        else (app.runner.ssh.active_profile.alias if app.runner.ssh.active_profile else "remote")
    )
    app.detach_process_input(announce=False, drop_pending=True)
    if force:
        if app.state.running:
            app.runner.request_cancel()
        if active_backend is not None:
            await app._run_blocking(active_backend.cleanup_executions, app.runner.thread_id)
    app.runner.request_ssh_deactivate(stop_services=stop_services)
    events: list[Any] = []
    applied = await app._run_blocking(app.runner.apply_pending_config_if_idle, events.append, lock_timeout=1.0)
    for event in events:
        app.run_events._apply_event(event, announce=False)
    if applied:
        if stop_services:
            msg = f"Disconnected SSH [{alias}] (stopped CLI-started remote services). Returned to local workspace."
        else:
            msg = f"Disconnected SSH [{alias}]. Returned to local workspace."
        app.state.add_system(msg)
        app.set_status(f"SSH disconnected · local mode")
        _trigger_git_refresh(app)
    else:
        app.state.add_system(f"SSH disconnect from [{alias}] queued for the next safe point.")
        app.set_status("SSH disconnect queued")
    app.application.invalidate()


def _trigger_git_refresh(app: Any) -> None:
    async def _refresh() -> None:
        summary = await app._git.refresh()
        app.companion.git_changed(summary)
        app._git_summary = summary
        app.application.invalidate()
    app.lifecycle.spawn(_refresh(), stop=TaskStop.CANCEL, name="ssh-git-refresh")


def _spawn_connect(
    app: Any,
    profile: SSHHostProfile,
    *,
    secret: str | None = None,
    save_storage: ManagedStorage | None = None,
    verified_fingerprint: str = "",
    skip_host_check: bool = False,
    is_reconnect: bool = False,
) -> None:
    async def _run() -> None:
        app.set_status(f"Connecting to SSH {profile.alias} ({profile.display_target()})…", transient=False)
        app.application.invalidate()
        fp = verified_fingerprint
        active_profile = profile
        if not skip_host_check:
            status: KnownHostStatus = await app._run_blocking(app.runner.ssh.check_host_key, active_profile)
            if status.status == "changed":
                app.state.add_system(status.error, error=True)
                app.set_status("SSH host key verification failed")
                app.application.invalidate()
                return
            if status.status == "error":
                app.state.add_system(status.error, error=True)
                app.set_status("SSH host unreachable")
                app.application.invalidate()
                return
            if status.status == "unknown":
                app._ssh_draft = {"profile": active_profile, "host_status": status, "is_reconnect": is_reconnect}
                app.dialogs.current = InteractionController(
                    kind="ssh_tofu",
                    title="Verify SSH host key (TOFU)",
                    question=(
                        f"Host {status.host}:{status.port} is not in ~/.ssh/known_hosts.\n"
                        f"Key type: {status.key_type}\n"
                        f"Fingerprint: {status.fingerprint}\n"
                        "Verify this fingerprint before trusting."
                    ),
                    fields=[{
                        "id": "confirm",
                        "type": "single_select",
                        "label": "Host key",
                        "required": True,
                        "options": [
                            {"value": "trust", "label": "Trust key, save to ~/.ssh/known_hosts, and connect", "description": ""},
                            {"value": "cancel", "label": "Cancel connection", "description": ""},
                        ],
                    }],
                )
                app.set_status("Confirm SSH host key fingerprint", transient=False)
                app.application.invalidate()
                return
            fp = status.fingerprint

        backend = None
        try:
            if is_reconnect:
                backend = await app._run_blocking(
                    app.runner.ssh.prepare_reconnect,
                    session_id=app.runner.thread_id,
                    secret=secret,
                    save_storage=save_storage,
                )
            else:
                backend = await app._run_blocking(
                    app.runner.ssh.prepare_connection,
                    active_profile,
                    session_id=app.runner.thread_id,
                    secret=secret,
                    save_storage=save_storage,
                    verified_fingerprint=fp,
                )
        except (SSHAuthRequiredError, SecretAccessError) as exc:
            if isinstance(exc, SecretAccessError):
                reason = f"Saved credential was rejected ({exc}). Enter password or key passphrase."
            elif secret is not None:
                reason = f"Authentication failed for {active_profile.display_target()}. Enter password or key passphrase again (Esc to cancel)."
            else:
                reason = f"Authentication required for {active_profile.display_target()}. Enter password or key passphrase."
            app._ssh_draft = {
                "profile": active_profile,
                "verified_fingerprint": fp,
                "is_reconnect": is_reconnect,
            }
            app.dialogs.current = InteractionController(
                kind="ssh_auth_secret",
                source="ssh_auth",
                title=f"SSH authentication ({active_profile.alias})",
                question=reason,
                fields=[{
                    "id": "secret",
                    "type": "secret",
                    "label": f"SSH credential ({active_profile.default_credential_ref()})",
                    "required": True,
                    "secret_name": active_profile.default_credential_ref(),
                    "secret_scope": "host",
                    "options": [],
                }],
            )
            app.set_status("Enter SSH password or passphrase", transient=False)
            app.application.invalidate()
            return
        except (SSHError, SSHDisconnectedError, ValueError, OSError) as exc:
            app.state.add_system(f"SSH connection failed: {exc}", error=True)
            app.set_status("SSH connection failed")
            app.application.invalidate()
            return

        try:
            app.runner.request_ssh_activate(backend)
        except BaseException:
            backend.close(stop_services=False)
            raise
        events: list[Any] = []
        applied = await app._run_blocking(app.runner.apply_pending_config_if_idle, events.append, lock_timeout=1.0)
        for event in events:
            app.run_events._apply_event(event, announce=False)
        notices: list[str] = []
        failures: list[str] = []
        ssh_changed = False
        for event in events:
            if event.type == "runtime_config_applied" and isinstance(event.result, dict):
                notices.extend(event.result.get("ssh_notices") or ())
                if event.result.get("ssh_changed"):
                    ssh_changed = True
            elif event.type == "runtime_config_failed":
                failures.append(str(event.content or "Failed to activate SSH backend"))
        if applied and ssh_changed:
            summary = (
                f"Connected to SSH [{backend.profile.alias}] ({backend.profile.display_target()}) "
                f"at {backend.workspace_root} (scope={backend.scope}, no local bwrap sandbox)."
            )
            app.state.add_system(summary)
            for note in notices:
                app.state.add_system(note)
            app.set_status(f"SSH connected: {backend.profile.alias}")
            _trigger_git_refresh(app)
        elif applied and failures:
            app.state.add_system(
                f"SSH activation failed for [{backend.profile.alias}]: {'; '.join(failures)}",
                error=True,
            )
            app.set_status("SSH activation failed")
        else:
            app.state.add_system(
                f"SSH connection to [{backend.profile.alias}] ready; switch queued for the next safe point."
            )
            app.set_status(f"SSH switch queued: {backend.profile.alias}")
        app.application.invalidate()

    app._ssh_task = app.lifecycle.spawn(_run(), stop=TaskStop.CANCEL, name="ssh-connect")


def _begin_add_wizard(app: Any) -> None:
    app._ssh_draft = {}
    app.dialogs.current = InteractionController(
        kind="ssh_add_alias",
        title="Add SSH host",
        question="Enter a short alias (e.g. gpu-box, prod).",
        fields=[{"id": "alias", "type": "text", "label": "Alias", "required": True, "options": []}],
    )
    app.set_status("Add SSH host", transient=False)
    app.application.invalidate()


def _begin_remove_picker(app: Any) -> None:
    profiles, _ = app.runner.ssh.list_profiles()
    saved = [item for item in profiles if item.source == "saved"]
    if not saved:
        app.state.add_system("No saved SSH hosts to remove.")
        return
    app.dialogs.current = InteractionController(
        kind="ssh_remove",
        title="Remove saved SSH host",
        question="Select a saved host profile to remove from ~/.deep-agent/ssh.json.",
        fields=[{
            "id": "alias",
            "type": "single_select",
            "label": "Host",
            "required": True,
            "options": [
                {"value": item.alias, "label": item.alias, "description": f"{item.display_target()} ({item.remote_dir})"}
                for item in saved
            ],
        }],
    )
    app.set_status("Select host to remove", transient=False)
    app.application.invalidate()


def finish_ssh_interaction(app: Any, interaction: InteractionController, *, cancelled: bool) -> None:
    kind = interaction.kind
    draft = dict(getattr(app, "_ssh_draft", {}) or {})
    if cancelled:
        interaction.clear_secrets()
        app._clear_secret_buffer()
        app.dialogs.current = None
        app._ssh_draft = {}
        app.set_status("SSH action cancelled")
        app.application.invalidate()
        return

    if kind == "ssh_menu":
        action = str(interaction.values.get("action") or "")
        app.dialogs.current = None
        if action == "disconnect":
            app.lifecycle.spawn(_begin_disconnect(app, force=False, keep_bg=False, stop_services=False), stop=TaskStop.CANCEL, name="ssh-disconnect")
        elif action == "reconnect":
            profile = app.runner.ssh.active_profile
            if profile is not None:
                _spawn_connect(app, profile, is_reconnect=True)
        elif action == "status":
            app.state.add_command_panel("/ssh status", _format_status(app))
        elif action == "add":
            _begin_add_wizard(app)
        elif action == "remove":
            _begin_remove_picker(app)
        elif action.startswith("connect:"):
            alias = action.removeprefix("connect:")
            try:
                profile = app.runner.ssh.resolve_spec(alias)
            except SSHConfigError as exc:
                app.state.add_system(str(exc), error=True)
            else:
                _spawn_connect(app, profile)
        app.application.invalidate()
        return

    if kind == "ssh_tofu":
        choice = str(interaction.values.get("confirm") or "cancel")
        app.dialogs.current = None
        app._ssh_draft = {}
        if choice != "trust":
            app.set_status("SSH connection cancelled")
            app.application.invalidate()
            return
        profile = draft.get("profile")
        host_status = draft.get("host_status")
        is_reconnect = bool(draft.get("is_reconnect"))
        if isinstance(profile, SSHHostProfile) and isinstance(host_status, KnownHostStatus):
            try:
                updated = app.runner.ssh.trust_host_key(host_status, profile)
            except Exception as exc:  # noqa: BLE001
                app.state.add_system(f"Failed to save host key: {exc}", error=True)
                app.application.invalidate()
                return
            _spawn_connect(
                app,
                updated,
                verified_fingerprint=host_status.fingerprint,
                skip_host_check=True,
                is_reconnect=is_reconnect,
            )
        return

    if kind == "ssh_auth_secret":
        submissions = interaction.secret_submissions()
        submission = submissions.get("secret")
        interaction.clear_secrets()
        app._clear_secret_buffer()
        app.dialogs.current = None
        app._ssh_draft = {}
        profile = draft.get("profile")
        fp = str(draft.get("verified_fingerprint") or "")
        is_reconnect = bool(draft.get("is_reconnect"))
        if submission is None or not submission.value or not isinstance(profile, SSHHostProfile):
            app.set_status("SSH authentication cancelled")
            app.application.invalidate()
            return
        _spawn_connect(
            app,
            profile,
            secret=submission.value,
            save_storage=submission.storage,
            verified_fingerprint=fp,
            skip_host_check=True,
            is_reconnect=is_reconnect,
        )
        return

    if kind == "ssh_disconnect_services":
        choice = str(interaction.values.get("choice") or "cancel")
        force = bool(draft.get("force"))
        app.dialogs.current = None
        app._ssh_draft = {}
        if choice == "cancel":
            app.set_status("SSH disconnect cancelled")
            app.application.invalidate()
            return
        app.lifecycle.spawn(
            _execute_disconnect(app, stop_services=(choice == "stop"), force=force),
            stop=TaskStop.CANCEL,
            name="ssh-disconnect",
        )
        return

    if kind == "ssh_add_alias":
        raw_alias = str(interaction.values.get("alias") or "").strip()
        try:
            alias = validate_alias(raw_alias)
        except SSHConfigError as exc:
            interaction.error = str(exc)
            return
        app._ssh_draft = {"alias": alias}
        app.dialogs.current = InteractionController(
            kind="ssh_add_target",
            title=f"Add SSH host ({alias})",
            question="Enter target: user@host[:port][:/remote_dir] or an existing ~/.ssh/config alias.",
            fields=[{"id": "target", "type": "text", "label": "Target", "required": True, "options": []}],
        )
        app.application.invalidate()
        return

    if kind == "ssh_add_target":
        raw_target = str(interaction.values.get("target") or "").strip()
        alias = str(draft.get("alias") or "")
        try:
            parsed = app.runner.ssh.resolve_spec(raw_target)
            candidate = replace(parsed, alias=alias, source="saved")
        except SSHConfigError as exc:
            interaction.error = str(exc)
            return
        app._ssh_draft = {"profile": candidate}
        app.dialogs.current = InteractionController(
            kind="ssh_add_options",
            title=f"Add SSH host ({alias})",
            question="Optional identity file path (leave empty to use ssh-agent / ~/.ssh/config) and default remote scope.",
            fields=[
                {"id": "identity_file", "type": "text", "label": "Identity file (optional)", "required": False, "options": []},
                {
                    "id": "scope",
                    "type": "single_select",
                    "label": "Default remote scope",
                    "required": True,
                    "options": [
                        {"value": "restricted", "label": "restricted · confine file tools to remote_dir (Recommended)", "description": ""},
                        {"value": "full-access", "label": "full-access · allow file tools across the remote host", "description": ""},
                    ],
                },
            ],
        )
        app.application.invalidate()
        return

    if kind == "ssh_add_options":
        candidate = draft.get("profile")
        app.dialogs.current = None
        app._ssh_draft = {}
        if not isinstance(candidate, SSHHostProfile):
            return
        ident = str(interaction.values.get("identity_file") or "").strip() or None
        scope = validate_scope(interaction.values.get("scope") or "restricted")
        try:
            saved = app.runner.ssh.add_profile(replace(candidate, identity_file=ident, scope=scope, source="saved"))
        except Exception as exc:  # noqa: BLE001
            app.state.add_system(f"Failed to save SSH host: {exc}", error=True)
        else:
            app.state.add_system(
                f"Saved SSH host '{saved.alias}' ({saved.display_target()}, dir={saved.remote_dir}, scope={saved.scope}). "
                f"Run /ssh {saved.alias} to connect."
            )
            app.set_status(f"Saved SSH host: {saved.alias}")
        app.application.invalidate()
        return

    if kind == "ssh_remove":
        alias = str(interaction.values.get("alias") or "").strip()
        app.dialogs.current = None
        if alias and app.runner.ssh.remove_profile(alias):
            app.state.add_system(f"Removed saved SSH host '{alias}'.")
            app.set_status(f"Removed SSH host: {alias}")
        app.application.invalidate()
