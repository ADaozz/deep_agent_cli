"""`/ssh` management modal, subcommands, TOFU host-key confirmation, and SecretStore auth built on ModalHost."""

from __future__ import annotations

from dataclasses import replace
import shlex
from typing import Any

from agent.cli.interactions import InteractionController
from agent.cli.lifecycle import TaskStop
from agent.cli.modal_host import ModalResult
from agent.secrets.store import ManagedStorage, SecretAccessError
from agent.ssh.askpass import AskPassPromptKind
from agent.ssh.known_hosts import KnownHostStatus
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
    return (task := getattr(app, "_ssh_task", None)) is not None and not task.done()


def _format_status(app: Any) -> str:
    status = app.runner.ssh_status()
    profiles, errors = app.runner.ssh.list_profiles()
    lines: list[str] = []
    if status.get("active"):
        state = "connected" if status.get("connected") else f"DISCONNECTED ({status.get('disconnect_reason') or 'lost'})"
        forwards = status.get("forwards") or {}
        lines.extend([
            f"Active target: {status['alias']} ({status['target']}) · {state}",
            f"Remote dir:    {status['remote_dir']} · scope={status['scope']} (no local bwrap sandbox)",
            f"Remote host:   {status.get('os_name', 'unknown')} · user={status.get('user', 'unknown')}",
            "Port forwards: " + (", ".join(f"127.0.0.1:{lp}→remote:{rp}" for lp, rp in sorted(forwards.items())) if forwards else "none"),
        ])
        if (remote_svcs := [s for s in (getattr(app.companion, "services", ()) or ()) if str(getattr(s, "target", "")).startswith("ssh:")]):
            lines.append("Remote services: " + ", ".join(f"{s.name}(PID {s.pid}{''.join(f' :{p}' for p in s.ports)})" for s in remote_svcs[:6]))
    else:
        lines.append("Active target: local workspace (not connected to SSH)")
    if profiles:
        lines.extend(["", "Available hosts:", *(f"  {p.alias}  {p.display_target()}  dir={p.remote_dir}  [{p.source}{' · cred' if p.credential_ref else ''}]" for p in profiles)])
    lines.extend(f"Config error ({alias}): {err}" for alias, err in errors.items())
    return "\n".join(lines)


def _open_menu(app: Any) -> None:
    status = app.runner.ssh_status()
    profiles, _ = app.runner.ssh.list_profiles()
    options: list[dict[str, str]] = []
    if status.get("active"):
        alias = status["alias"]
        if not status.get("connected"):
            options.append({"value": "reconnect", "label": f"Reconnect · {alias}", "description": f"Reconnect to {status['target']}"})
        options.extend([
            {"value": "disconnect", "label": f"Disconnect · {alias}", "description": "Return to local workspace execution"},
            {"value": "status", "label": "Show SSH status & forwards", "description": f"{status['remote_dir']} · scope={status['scope']}"},
        ])
    for p in profiles:
        mark = " · active" if status.get("active") and status.get("alias") == p.alias else ""
        options.append({"value": f"connect:{p.alias}", "label": f"Connect · {p.alias}{mark}", "description": f"{p.display_target()} ({p.remote_dir}) [{p.source}]"})
    options.append({"value": "add", "label": "Add SSH host profile", "description": "Save non-sensitive host metadata to ~/.deep-agent/ssh.json"})
    if any(p.source == "saved" for p in profiles):
        options.append({"value": "remove", "label": "Remove saved SSH host", "description": "Delete a saved host from ~/.deep-agent/ssh.json"})
    title = f"SSH ({status['alias']})" if status.get("active") else "SSH remote hosts"
    question = (
        f"Connected to {status['alias']} ({status['target']})." if status.get("active") and status.get("connected")
        else (f"Disconnected from {status['alias']}. Reconnect or return to local." if status.get("active")
              else "Connect to a remote SSH host or manage saved profiles.")
    )

    def _on_action(_ctrl: Any, res: ModalResult[Any]) -> None:
        if not res.submitted:
            app.set_status("SSH action cancelled")
            return
        act = str(res.value or "")
        if act == "disconnect":
            if _ssh_busy(app):
                app.set_status("An SSH operation is already running")
                return
            app.lifecycle.spawn(_begin_disconnect(app, force=False, keep_bg=False, stop_services=False), stop=TaskStop.CANCEL, name="ssh-disconnect")
        elif act == "reconnect" and (prof := app.runner.ssh.active_profile) is not None:
            if _ssh_busy(app):
                app.set_status("An SSH operation is already running")
                return
            _spawn_connect(app, prof, is_reconnect=True)
        elif act == "status":
            app.state.add_command_panel("/ssh status", _format_status(app))
        elif act == "add":
            _begin_add_wizard(app)
        elif act == "remove":
            _begin_remove_picker(app)
        elif act.startswith("connect:"):
            if _ssh_busy(app):
                app.set_status("An SSH operation is already running")
                return
            try:
                _spawn_connect(app, app.runner.ssh.resolve_spec(act.removeprefix("connect:")))
            except SSHConfigError as exc:
                app.state.add_system(str(exc), error=True)

    app.dialogs.show_select(title, options, kind="ssh_menu", field_id="action", label="Action", question=question, on_finish=_on_action, status="Select an SSH action", panel_hint=True)


def _parse_port_forward(spec: str) -> tuple[int, int]:
    text = spec.strip()
    lp, rp = (int(x) for x in text.split(":", 1)) if ":" in text else (int(text), int(text))
    if not (1 <= lp <= 65535 and 1 <= rp <= 65535):
        raise ValueError("Ports must be between 1 and 65535")
    return lp, rp


async def handle_ssh_command(app: Any, arg: str) -> None:
    if app.sessions.waiting:
        app.set_status(app.sessions.wait_status(), transient=False)
        return
    if not (text := arg.strip()):
        app.set_status("Finish the current interaction before opening /ssh") if app.dialogs.current is not None else _open_menu(app)
        return
    try:
        tokens = shlex.split(text)
    except ValueError as exc:
        app.state.add_system(f"Invalid /ssh arguments: {exc}", error=True)
        return
    if not tokens:
        _open_menu(app)
        return
    cmd, rest = tokens[0].lower(), tokens[1:]
    if cmd == "status":
        app.state.add_command_panel("/ssh status", _format_status(app))
        return
    if cmd in {"disconnect", "off", "local"}:
        force, keep_bg, stop_services = "--force" in rest, "--keep-bg" in rest, "--stop-services" in rest
        if any(t not in {"--force", "--keep-bg", "--stop-services"} for t in rest) or (keep_bg and stop_services):
            app.state.add_system("Usage: /ssh disconnect [--force] [--keep-bg|--stop-services]", error=True)
        elif _ssh_busy(app):
            app.set_status("An SSH operation is already running")
        else:
            await _begin_disconnect(app, force=force, keep_bg=keep_bg, stop_services=stop_services)
        return
    if cmd == "reconnect":
        if rest:
            app.state.add_system("Usage: /ssh reconnect", error=True)
        elif _ssh_busy(app):
            app.set_status("An SSH operation is already running")
        elif (active := app.runner.active_ssh_backend()) is None:
            app.state.add_system("No active SSH target to reconnect.", error=True)
        else:
            _spawn_connect(app, active.profile, is_reconnect=True)
        return
    if cmd == "add":
        app.set_status("Finish the current interaction before adding an SSH host") if app.dialogs.current is not None else _begin_add_wizard(app)
        return
    if cmd in {"remove", "rm"}:
        if not rest:
            app.set_status("Finish the current interaction before removing an SSH host") if app.dialogs.current is not None else _begin_remove_picker(app)
        elif len(rest) != 1:
            app.state.add_system("Usage: /ssh remove <alias>", error=True)
        else:
            ok = app.runner.ssh.remove_profile(rest[0])
            app.state.add_system(f"Removed saved SSH host '{rest[0]}'." if ok else f"No saved SSH host named '{rest[0]}'.", error=not ok)
        return
    if cmd == "scope":
        if len(rest) != 1:
            app.state.add_system("Usage: /ssh scope <restricted|full-access>", error=True)
        elif not app.runner.is_ssh_active():
            app.state.add_system("Not connected to SSH. Use /sandbox for local workspace scope.", error=True)
        else:
            await app.access_selection.select_sandbox(rest[0])
        return
    if cmd in {"upload", "download"}:
        if len(rest) != 2:
            app.state.add_system(f"Usage: /ssh {cmd} <src> <dst>", error=True)
        elif app.runner.active_ssh_backend() is None:
            app.state.add_system("Connect to an SSH host first before transferring files.", error=True)
        else:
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
        app.state.add_system(f"Cancelled SSH port forward on local port {lp}." if removed else f"No active SSH port forward on local port {lp}.", error=not removed)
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
    elif _ssh_busy(app):
        app.set_status("An SSH operation is already running")
    else:
        try:
            _spawn_connect(app, app.runner.ssh.resolve_spec(spec))
        except SSHConfigError as exc:
            app.state.add_system(str(exc), error=True)


async def _run_transfer(app: Any, direction: str, src: str, dst: str) -> None:
    backend = app.runner.active_ssh_backend()
    assert backend is not None
    app.set_status(f"SSH {direction}…", transient=False)
    try:
        if direction == "upload":
            info = await app._run_blocking(backend.upload_local_file, src, dst)
            app.state.add_system(f"Uploaded {info['bytes']} byte(s): {info['local_path']} → {backend.profile.alias}:{info['remote_path']}")
        else:
            info = await app._run_blocking(backend.download_remote_file, src, dst)
            app.state.add_system(f"Downloaded {info['bytes']} byte(s): {backend.profile.alias}:{info['remote_path']} → {info['local_path']}")
        app.set_status(f"SSH {direction} complete")
    except Exception as exc:  # noqa: BLE001
        app.state.add_system(f"SSH {direction} failed: {exc}", error=True)
        app.set_status(f"SSH {direction} failed")


async def _begin_disconnect(app: Any, *, force: bool, keep_bg: bool, stop_services: bool) -> None:
    if (active := app.runner.active_ssh_backend()) is None:
        app.state.add_system("Not connected to any SSH host.")
        return
    if (app.state.running or app.runner.executions.list_active()) and not force:
        app.state.add_system("An agent run or interactive remote command is still active. Wait/cancel it first, or run /ssh disconnect --force.", error=True)
        return
    if keep_bg or stop_services or not (services := await app._run_blocking(active.list_remote_services)):
        await _execute_disconnect(app, stop_services=stop_services, force=force)
        return
    listing = "\n".join(f"  • {s.name} (PID {s.pid}{''.join(f' :{p}' for p in s.ports)})" for s in services[:8])
    extra = f"\n  … and {len(services) - 8} more" if len(services) > 8 else ""

    def _on_choice(_ctrl: Any, res: ModalResult[Any]) -> None:
        choice = str(res.value or "cancel") if res.submitted else "cancel"
        if choice == "cancel":
            app.set_status("SSH disconnect cancelled" if res.submitted else "SSH action cancelled")
            return
        app.lifecycle.spawn(_execute_disconnect(app, stop_services=(choice == "stop"), force=force), stop=TaskStop.CANCEL, name="ssh-disconnect")

    app.dialogs.show_select(
        f"Disconnect SSH ({active.profile.alias})",
        [
            {"value": "keep", "label": "Keep remote background services running and disconnect (Recommended)", "description": ""},
            {"value": "stop", "label": "Stop all CLI-started remote services and disconnect", "description": ""},
            {"value": "cancel", "label": "Cancel disconnect", "description": ""},
        ],
        kind="ssh_disconnect_services", field_id="choice", label="Remote background services",
        question=f"Remote background services started by this CLI are still running:\n{listing}{extra}",
        on_finish=_on_choice, status="Confirm remote background services before disconnecting",
    )


async def _execute_disconnect(app: Any, *, stop_services: bool, force: bool = False) -> None:
    active = app.runner.active_ssh_backend()
    alias = active.profile.alias if active is not None else (app.runner.ssh.active_profile.alias if app.runner.ssh.active_profile else "remote")
    app.detach_process_input(announce=False, drop_pending=True)
    if force:
        if app.state.running:
            app.runner.request_cancel()
        if active is not None:
            await app._run_blocking(active.cleanup_executions, app.runner.thread_id)
    app.runner.request_ssh_deactivate(stop_services=stop_services)
    events: list[Any] = []
    applied = await app._run_blocking(app.runner.apply_pending_config_if_idle, events.append, lock_timeout=1.0)
    for event in events:
        app.run_events._apply_event(event, announce=False)
    if applied:
        app.state.add_system(f"Disconnected SSH [{alias}]{' (stopped CLI-started remote services)' if stop_services else ''}. Returned to local workspace.")
        app.set_status("SSH disconnected · local mode")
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
    app: Any, profile: SSHHostProfile, *, secret: str | None = None, secret_kind: AskPassPromptKind | None = None,
    secret_key_path: str = "", expected_prompt: str = "",
    save_storage: ManagedStorage | None = None, verified_fingerprint: str = "",
    skip_host_check: bool = False, is_reconnect: bool = False,
) -> None:
    async def _run() -> None:
        app.set_status(f"Connecting to SSH {profile.alias} ({profile.display_target()})…", transient=False)
        app.application.invalidate()
        fp = verified_fingerprint
        if not skip_host_check:
            status: KnownHostStatus = await app._run_blocking(app.runner.ssh.check_host_key, profile)
            if status.status in {"changed", "error"}:
                app.state.add_system(status.error, error=True)
                app.set_status("SSH host key verification failed" if status.status == "changed" else "SSH host unreachable")
                app.application.invalidate()
                return
            if status.status == "unknown":
                def _on_tofu(_c: Any, res: ModalResult[bool]) -> None:
                    if not res.submitted or not res.value:
                        app.set_status("SSH connection cancelled" if res.submitted else "SSH action cancelled")
                        return
                    try:
                        updated = app.runner.ssh.trust_host_key(status, profile)
                    except Exception as exc:  # noqa: BLE001
                        app.state.add_system(f"Failed to save host key: {exc}", error=True)
                        return
                    _spawn_connect(app, updated, verified_fingerprint=status.fingerprint, skip_host_check=True, is_reconnect=is_reconnect)

                app.dialogs.show_confirm(
                    "Verify SSH host key (TOFU)",
                    f"Host {status.host}:{status.port} is not in ~/.ssh/known_hosts.\nKey type: {status.key_type}\nFingerprint: {status.fingerprint}\nVerify this fingerprint before trusting.",
                    kind="ssh_tofu", label="Host key", confirm_label="Trust key, save to ~/.ssh/known_hosts, and connect",
                    cancel_label="Cancel connection", confirm_value="trust", cancel_value="cancel",
                    on_finish=_on_tofu, status="Confirm SSH host key fingerprint",
                )
                return
            fp = status.fingerprint
        try:
            if is_reconnect:
                backend = await app._run_blocking(
                    app.runner.ssh.prepare_reconnect,
                    session_id=app.runner.thread_id, secret=secret, secret_kind=secret_kind,
                    secret_key_path=secret_key_path, expected_prompt=expected_prompt, save_storage=save_storage,
                )
            else:
                backend = await app._run_blocking(
                    app.runner.ssh.prepare_connection,
                    profile, session_id=app.runner.thread_id, secret=secret, secret_kind=secret_kind,
                    secret_key_path=secret_key_path, expected_prompt=expected_prompt,
                    save_storage=save_storage, verified_fingerprint=fp,
                )
        except (SSHAuthRequiredError, SecretAccessError) as exc:
            prompt_kind: AskPassPromptKind | None = (
                exc.auth_kind if isinstance(exc, SSHAuthRequiredError) and exc.auth_kind != "host_confirm" else None
            )
            req_key_path = exc.key_path if isinstance(exc, SSHAuthRequiredError) else ""
            req_prompt = exc.prompt if isinstance(exc, SSHAuthRequiredError) else ""
            if isinstance(exc, SecretAccessError):
                reason = f"Saved credential was rejected ({exc}). Enter password or key passphrase to re-authorize."
                prompt_kind = None
            elif prompt_kind == "passphrase":
                key_note = f" ({req_key_path})" if req_key_path else ""
                reason = f"Enter private key passphrase{key_note} for {profile.display_target()}."
            elif prompt_kind == "keyboard_interactive":
                prompt_text = f": {req_prompt}" if req_prompt else ""
                reason = f"Keyboard-interactive challenge for {profile.display_target()}{prompt_text} (one-time, not saved)."
            elif prompt_kind == "unknown" and req_prompt:
                reason = f"SSH authentication prompt for {profile.display_target()}: {req_prompt} (one-time, not saved)."
            elif secret is not None:
                reason = f"Authentication failed for {profile.display_target()}. Enter password or key passphrase again (Esc to cancel)."
            else:
                reason = f"Authentication required for {profile.display_target()}. Enter password or key passphrase."

            def _on_secret(ctrl: InteractionController, res: ModalResult[Any]) -> None:
                sub = ctrl.secret_submissions().get("secret") if res.submitted else None
                if sub is None or not sub.value:
                    app.set_status("SSH authentication cancelled" if res.submitted else "SSH action cancelled")
                    return
                eff_storage = sub.storage if prompt_kind in {"password", "passphrase"} else None
                eff_kind = prompt_kind if (prompt_kind != "unknown" or req_prompt) else None
                _spawn_connect(
                    app, profile, secret=sub.value, secret_kind=eff_kind,
                    secret_key_path=req_key_path, expected_prompt=req_prompt, save_storage=eff_storage,
                    verified_fingerprint=fp, skip_host_check=True, is_reconnect=is_reconnect,
                )

            secret_source = "runtime_auth" if prompt_kind in {"keyboard_interactive", "unknown"} else "ssh_auth"
            app.dialogs.show_secret(
                f"SSH authentication ({profile.alias})",
                [{"id": "secret", "type": "secret", "required": True, "label": f"SSH credential ({profile.default_credential_ref()})", "secret_name": profile.default_credential_ref(), "secret_scope": "host", "options": []}],
                kind="ssh_auth_secret", source=secret_source, question=reason, on_finish=_on_secret, status="Enter SSH password or passphrase",
            )
            return
        except (SSHError, SSHDisconnectedError, ValueError, OSError) as exc:
            app.state.add_system(f"SSH connection failed: {exc}", error=True)
            app.set_status("SSH connection failed")
            app.application.invalidate()
            return
        if app.lifecycle.exiting:
            backend.close(stop_services=False)
            return
        try:
            app.runner.request_ssh_activate(backend)
        except BaseException:
            backend.close(stop_services=False)
            raise
        events: list[Any] = []
        applied = await app._run_blocking(app.runner.apply_pending_config_if_idle, events.append, lock_timeout=1.0)
        for ev in events:
            app.run_events._apply_event(ev, announce=False)
        notices = [n for ev in events if ev.type == "runtime_config_applied" and isinstance(ev.result, dict) for n in (ev.result.get("ssh_notices") or ())]
        ssh_changed = any(ev.type == "runtime_config_applied" and isinstance(ev.result, dict) and ev.result.get("ssh_changed") for ev in events)
        failures = [str(ev.content or "Failed to activate SSH backend") for ev in events if ev.type == "runtime_config_failed"]
        if applied and ssh_changed:
            app.state.add_system(f"Connected to SSH [{backend.profile.alias}] ({backend.profile.display_target()}) at {backend.workspace_root} (scope={backend.scope}, no local bwrap sandbox).")
            for note in notices:
                app.state.add_system(note)
            app.set_status(f"SSH connected: {backend.profile.alias}")
            _trigger_git_refresh(app)
        elif applied and failures:
            app.state.add_system(f"SSH activation failed for [{backend.profile.alias}]: {'; '.join(failures)}", error=True)
            app.set_status("SSH activation failed")
        else:
            app.state.add_system(f"SSH connection to [{backend.profile.alias}] ready; switch queued for the next safe point.")
            app.set_status(f"SSH switch queued: {backend.profile.alias}")
        app.application.invalidate()

    app._ssh_task = app.lifecycle.spawn(_run(), stop=TaskStop.CANCEL, name="ssh-connect")


def _begin_add_wizard(app: Any) -> None:
    def _val_alias(ctrl: InteractionController) -> str | None:
        try:
            validate_alias(str(ctrl.values.get("alias") or "").strip())
            return None
        except SSHConfigError as exc:
            return str(exc)

    app.dialogs.show_prompt(
        "Add SSH host", kind="ssh_add_alias", field_id="alias", label="Alias",
        question="Enter a short alias (e.g. gpu-box, prod).", validator=_val_alias,
        on_finish=lambda _c, res: _step_target(app, validate_alias(res.value or "")) if res.submitted else app.set_status("SSH action cancelled"),
        status="Add SSH host",
    )


def _step_target(app: Any, alias: str) -> None:
    resolved_holder: list[SSHHostProfile] = []

    def _val_target(ctrl: InteractionController) -> str | None:
        try:
            resolved_holder[:] = [replace(app.runner.ssh.resolve_spec(str(ctrl.values.get("target") or "").strip()), alias=alias, source="saved")]
            return None
        except SSHConfigError as exc:
            return str(exc)

    def _after_target(_ctrl: Any, res: ModalResult[str]) -> None:
        if not res.submitted or not resolved_holder:
            app.set_status("SSH action cancelled")
            return
        cand = resolved_holder[0]

        def _after_opts(c: InteractionController, opt_res: ModalResult[Any]) -> None:
            if not opt_res.submitted:
                app.set_status("SSH action cancelled")
                return
            ident = str(c.values.get("identity_file") or "").strip() or None
            scope = validate_scope(c.values.get("scope") or "restricted")
            try:
                saved = app.runner.ssh.add_profile(replace(cand, identity_file=ident, scope=scope, source="saved"))
            except Exception as exc:  # noqa: BLE001
                app.state.add_system(f"Failed to save SSH host: {exc}", error=True)
            else:
                app.state.add_system(f"Saved SSH host '{saved.alias}' ({saved.display_target()}, dir={saved.remote_dir}, scope={saved.scope}). Run /ssh {saved.alias} to connect.")
                app.set_status(f"Saved SSH host: {saved.alias}")

        app.dialogs.show(InteractionController(
            kind="ssh_add_options", title=f"Add SSH host ({alias})",
            question="Optional identity file path (leave empty to use ssh-agent / ~/.ssh/config) and default remote scope.",
            fields=[
                {"id": "identity_file", "type": "text", "label": "Identity file (optional)", "required": False, "options": []},
                {"id": "scope", "type": "single_select", "label": "Default remote scope", "required": True, "options": [
                    {"value": "restricted", "label": "restricted · confine file tools to remote_dir (Recommended)", "description": ""},
                    {"value": "full-access", "label": "full-access · allow file tools across the remote host", "description": ""},
                ]},
            ],
        ), on_finish=_after_opts)

    app.dialogs.show_prompt(
        f"Add SSH host ({alias})", kind="ssh_add_target", field_id="target", label="Target",
        question="Enter target: user@host[:port][:/remote_dir] or an existing ~/.ssh/config alias.",
        validator=_val_target, on_finish=_after_target,
    )


def _begin_remove_picker(app: Any) -> None:
    saved = [p for p in app.runner.ssh.list_profiles()[0] if p.source == "saved"]
    if not saved:
        app.state.add_system("No saved SSH hosts to remove.")
        return

    def _on_remove(_ctrl: Any, res: ModalResult[Any]) -> None:
        if not res.submitted:
            app.set_status("SSH action cancelled")
            return
        if (alias := str(res.value or "").strip()) and app.runner.ssh.remove_profile(alias):
            app.state.add_system(f"Removed saved SSH host '{alias}'.")
            app.set_status(f"Removed SSH host: {alias}")

    app.dialogs.show_select(
        "Remove saved SSH host",
        [{"value": p.alias, "label": p.alias, "description": f"{p.display_target()} ({p.remote_dir})"} for p in saved],
        kind="ssh_remove", field_id="alias", label="Host",
        question="Select a saved host profile to remove from ~/.deep-agent/ssh.json.",
        on_finish=_on_remove, status="Select host to remove",
    )
