"""`/secrets` management built on ModalHost — never displays plaintext."""

from __future__ import annotations

from typing import Any

from agent.cli.interactions import InteractionController
from agent.cli.modal_host import ModalResult
from agent.secrets.store import (
    ManagedStorage,
    SecretExistsError,
    SecretMetadata,
    SecretScope,
    validate_secret_name,
    validate_secret_scope,
)

_USAGE = "Usage: /secrets, /secrets list, /secrets set [name], /secrets update [name], /secrets delete [name]"


def format_secrets_table(items: list[SecretMetadata]) -> str:
    """Render metadata-only credential table (never includes secret values)."""
    if not items:
        return "No managed credentials stored for this session or persistently."
    lines = ["Name  Scope  Storage  Authorized consumers"]
    for item in items:
        lines.append(f"{item.name}  {item.scope}  {item.storage}  {', '.join(item.consumers) if item.consumers else 'none'}")
    return "\n".join(lines)


async def handle_secrets_command(app: Any, arg: str) -> None:
    text = arg.strip()
    if not text or text == "list":
        app.state.add_command_panel("/secrets", format_secrets_table(app.runner.secrets.list()))
        return
    command, _, rest = text.partition(" ")
    rest = rest.strip()
    if command in {"set", "update"}:
        if " " in rest:
            app.state.add_system(f"Usage: /secrets {command} [name]", error=True)
            return
        if app.dialogs.current is not None:
            app.set_status("Finish the current interaction before managing credentials")
            return
        if command == "update" and not rest:
            _begin_pick(app, action="update")
            return
        if rest:
            try:
                name = validate_secret_name(rest)
            except ValueError as exc:
                app.state.add_system(str(exc), error=True)
                return
            _continue_after_name(app, name, is_rotate=(command == "update"))
            return
        _begin_name_prompt(app)
        return
    if command == "delete":
        if " " in rest:
            app.state.add_system("Usage: /secrets delete [name]", error=True)
            return
        if app.dialogs.current is not None:
            app.set_status("Finish the current interaction before managing credentials")
            return
        if not rest:
            _begin_pick(app, action="delete")
            return
        try:
            name = validate_secret_name(rest)
        except ValueError as exc:
            app.state.add_system(str(exc), error=True)
            return
        existing = [item for item in app.runner.secrets.list() if item.name == name]
        if not existing:
            app.state.add_system(f"No managed credential named {name}.", error=True)
            return
        _begin_delete_confirm(app, name, existing)
        return
    app.state.add_system(_USAGE, error=True)


def _continue_after_name(app: Any, name: str, *, is_rotate: bool = False) -> None:
    existing = app.runner.secret_store.get_metadata(name, session_id=app.runner.thread_id)
    if existing is not None:
        _open_secret_value_prompt(
            app, name=name, scope=existing.scope, default_storage=existing.storage, is_rotate=is_rotate,
        )
    else:
        _begin_scope_prompt(app, name=name)


def _begin_name_prompt(app: Any) -> None:
    def _validate(ctrl: InteractionController) -> str | None:
        try:
            validate_secret_name(str(ctrl.values.get("name") or "").strip())
            return None
        except ValueError as exc:
            return str(exc)

    def _on_finish(_ctrl: InteractionController, res: ModalResult[str]) -> None:
        if not res.submitted:
            app.set_status("Credential action cancelled")
            return
        _continue_after_name(app, validate_secret_name(res.value or ""))

    app.dialogs.show_prompt(
        "Add or update credential",
        kind="secret_name", source="secret_manage", field_id="name", label="Reference name",
        question="Enter the credential reference name (e.g. GITHUB_TOKEN). Do not paste the secret value here.",
        validator=_validate, on_finish=_on_finish, status="Waiting for input",
    )


def _begin_scope_prompt(app: Any, *, name: str) -> None:
    def _on_finish(_ctrl: InteractionController, res: ModalResult[Any]) -> None:
        if not res.submitted:
            app.set_status("Credential action cancelled")
            return
        _begin_storage_prompt(app, name=name, scope=validate_secret_scope(res.value))

    app.dialogs.show_select(
        f"Scope for {name}",
        [
            {"value": "host", "label": "Host", "description": "Trusted host consumers (e.g. authorized MCP)"},
            {"value": "sandbox", "label": "Sandbox", "description": "Authorized sandbox commands"},
        ],
        kind="secret_scope", source="secret_manage", field_id="scope", label="Scope",
        question="Choose where this credential may be used.",
        on_finish=_on_finish, status="Waiting for input",
    )


def _begin_storage_prompt(app: Any, *, name: str, scope: SecretScope) -> None:
    question = (
        f"Choose how to store {name} ({scope}). Global MCP requires encrypted storage on this device."
        if scope == "host" else f"Choose how to store {name} ({scope})."
    )

    def _on_finish(_ctrl: InteractionController, res: ModalResult[Any]) -> None:
        if not res.submitted:
            app.set_status("Credential action cancelled")
            return
        storage: ManagedStorage = "persistent" if str(res.value or "") == "persistent" else "session"
        _open_secret_value_prompt(app, name=name, scope=scope, default_storage=storage)

    app.dialogs.show_select(
        "Credential storage",
        [
            {"value": "session", "label": "This session only", "description": ""},
            {"value": "persistent", "label": "Store encrypted on this device", "description": ""},
        ],
        kind="secret_storage", source="secret_manage", field_id="storage", label="Storage",
        question=question, on_finish=_on_finish, status="Waiting for input",
    )


def _open_secret_value_prompt(
    app: Any, *, name: str, scope: SecretScope, default_storage: ManagedStorage = "session",
    is_rotate: bool = False,
) -> None:
    def _on_finish(ctrl: InteractionController, res: ModalResult[Any]) -> Any:
        if not res.submitted:
            app.set_status("Credential action cancelled")
            return None
        status = ctrl.prepare_secret_submission(app.runner.secrets.find_conflicts)
        if status == "declined":
            app.set_status("Credential update cancelled")
            return None
        if status == "needs_overwrite":
            app.set_status("Credential exists · confirm overwrite", transient=False)
            return False
        submission = ctrl.secret_submissions().get("value")
        if submission is None:
            return None
        try:
            if is_rotate and submission.storage == default_storage:
                meta = app.runner.secrets.rotate(name, submission.value, storage=submission.storage)
            else:
                meta = app.runner.secrets.set(
                    name, submission.value, scope=scope, storage=submission.storage,
                    overwrite=submission.overwrite, preserve_consumers=False,
                )
        except (SecretExistsError, KeyError, ValueError, OSError) as exc:
            app.state.add_system(f"Could not save credential {name}: {exc}", error=True)
        else:
            verb = "Rotated" if is_rotate and submission.storage == default_storage else "Saved"
            app.state.add_system(f"{verb} credential {meta.name} ({meta.scope}, {meta.storage}).")
        return None

    app.dialogs.show_secret(
        "Credential required",
        [{
            "id": "value", "type": "secret", "label": name, "required": True,
            "secret_name": name, "secret_scope": scope, "options": [],
        }],
        kind="secret_value", source="secret_manage", question="Enter the credential value.",
        fixed_storages={"value": default_storage}, on_finish=_on_finish, status="Waiting for input",
    )


def _begin_pick(app: Any, *, action: str) -> None:
    items = app.runner.secrets.list()
    if not items:
        msg = "No managed credentials to update. Use /secrets set to add one." if action == "update" else "No managed credentials to delete."
        app.state.add_system(msg)
        return
    seen: dict[str, SecretMetadata] = {}
    for item in items:
        seen.setdefault(item.name, item)

    def _on_finish(_ctrl: InteractionController, res: ModalResult[Any]) -> None:
        if not res.submitted:
            app.set_status("Credential action cancelled")
            return
        name = str(res.value or "")
        if not name:
            return
        if action == "update":
            existing = app.runner.secret_store.get_metadata(name, session_id=app.runner.thread_id)
            if existing is None:
                app.state.add_system(f"No managed credential named {name}.", error=True)
            else:
                _open_secret_value_prompt(
                    app, name=name, scope=existing.scope, default_storage=existing.storage, is_rotate=True,
                )
        else:
            matches = [it for it in app.runner.secrets.list() if it.name == name]
            if not matches:
                app.state.add_system(f"No managed credential named {name}.", error=True)
            else:
                _begin_delete_confirm(app, name, matches)

    app.dialogs.show_select(
        "Update credential" if action == "update" else "Delete credential",
        [{"value": m.name, "label": m.name, "description": f"{m.scope} · {m.storage}"} for m in seen.values()],
        kind=f"secret_pick_{action}", source="secret_manage", field_id="name", label="Credential",
        question=f"Select a credential to {action}.", on_finish=_on_finish, status="Waiting for input",
    )


def _begin_delete_confirm(app: Any, name: str, items: list[SecretMetadata]) -> None:
    detail = ", ".join(f"{item.scope}/{item.storage}" for item in items)

    def _on_finish(_ctrl: InteractionController, res: ModalResult[bool]) -> None:
        if not res.submitted or not res.value:
            app.set_status("Credential delete cancelled" if res.submitted else "Credential action cancelled")
            return
        if app.runner.secrets.delete(name):
            app.state.add_system(f"Deleted credential {name}.")
        else:
            app.state.add_system(f"No managed credential named {name}.", error=True)

    app.dialogs.show_confirm(
        f"Delete credential {name}?",
        f"Remove {name} ({detail})? Active processes keep existing values until they exit.",
        kind="secret_delete_confirm", source="secret_manage", label="Delete",
        confirm_label="Delete", cancel_label="Cancel",
        confirm_description=f"Remove {name}", cancel_description="Keep credential",
        confirm_value="delete", cancel_value="cancel",
        on_finish=_on_finish, status="Waiting for input",
    )
