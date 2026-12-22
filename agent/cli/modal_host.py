"""Unified programmable modal host, stack lifecycle, draft preservation, and secret wiping."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar

from agent.cli.interactions import InteractionController
from agent.cli.pasted_content import PastedContentDraft
from agent.cli.skills import SkillDraft
from agent.secrets.store import ManagedStorage, SecretSubmission

T = TypeVar("T")
ModalStatus = Literal["submitted", "cancelled", "dismissed"]


@dataclass(frozen=True, slots=True)
class ModalResult(Generic[T]):
    status: ModalStatus
    value: T | None = None

    @property
    def submitted(self) -> bool:
        return self.status == "submitted"


@dataclass(frozen=True, slots=True)
class ModalOption(Generic[T]):
    value: T
    label: str
    description: str = ""
    right_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "label": self.label, "description": self.description, **({"right_label": self.right_label} if self.right_label else {})}


@dataclass
class _ModalEntry:
    controller: InteractionController
    on_finish: Callable[[InteractionController, ModalResult[Any]], Any] | None = None
    on_dismiss: Callable[[InteractionController], None] | None = None
    on_resume: Callable[[], None] | None = None
    validator: Callable[[InteractionController], str | None] | None = None
    extract: Callable[[InteractionController], Any] | None = None
    saved_draft: Any = None
    restore_draft: bool = True


def _normalize_options(options: Sequence[ModalOption[Any] | Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [opt.to_dict() if isinstance(opt, ModalOption) else dict(opt) for opt in options]


class ModalHost:
    """Single programmatic host for all CLI modals, pickers, confirmations, and wizards."""

    def __init__(
        self, *, buffer: Any = None, drafts: Any = None, invalidate: Callable[[], None] | None = None,
        set_status: Callable[..., None] | None = None, clear_secret_buffer: Callable[[], None] | None = None,
    ) -> None:
        self._buffer, self._drafts = buffer, drafts
        self._invalidate = invalidate or (lambda: None)
        self._set_status = set_status or (lambda *_a, **_kw: None)
        self._clear_secret_buffer = clear_secret_buffer or (lambda: None)
        self._stack: list[_ModalEntry] = []
        self._approval_draft: Any = None
        self._skill_picker_draft: tuple[str, int] | None = None

    @property
    def current(self) -> InteractionController | None:
        return self._stack[-1].controller if self._stack else None

    @current.setter
    def current(self, controller: InteractionController | None) -> None:
        if controller is None:
            if self._stack:
                self._stack.pop()
            return
        entry = _ModalEntry(controller=controller)
        if self._stack:
            self._stack[-1] = entry
        else:
            self._stack.append(entry)

    @property
    def deferred(self) -> InteractionController | None:
        return self._stack[-2].controller if len(self._stack) >= 2 else None

    @deferred.setter
    def deferred(self, controller: InteractionController | None) -> None:
        if controller is None:
            if len(self._stack) >= 2:
                self._stack.pop(-2)
            return
        entry = _ModalEntry(controller=controller)
        if len(self._stack) >= 2:
            self._stack[-2] = entry
        elif len(self._stack) == 1:
            self._stack.insert(0, entry)
        else:
            self._stack.append(entry)

    @property
    def approval_draft(self) -> Any:
        return self._approval_draft

    @approval_draft.setter
    def approval_draft(self, value: Any) -> None:
        self._approval_draft = value

    @property
    def skill_picker_draft(self) -> tuple[str, int] | None:
        return self._skill_picker_draft

    @skill_picker_draft.setter
    def skill_picker_draft(self, value: tuple[str, int] | None) -> None:
        self._skill_picker_draft = value

    def has_handler(self) -> bool:
        return bool(self._stack) and self._stack[-1].on_finish is not None

    def _capture_editor_draft(self) -> Any:
        buf, drafts = self._buffer, self._drafts
        if buf is not None and drafts is not None and (buf.text or drafts.pasted.has_blocks or drafts.skill.has_blocks):
            saved = (buf.document, drafts.pasted, drafts.skill)
            drafts.pasted, drafts.skill = PastedContentDraft(), SkillDraft()
            buf.reset()
            return saved
        return None

    def _restore_editor_draft(self, saved: Any) -> None:
        if saved is not None and self._buffer is not None and self._drafts is not None:
            doc, pasted, skill = saved
            self._drafts.pasted, self._drafts.skill = pasted, skill
            self._buffer.set_document(doc)

    def _wipe_entry_secrets(self, controller: InteractionController) -> None:
        needs_wipe = controller.has_secret_fields or controller.source in {"runtime_auth", "secret_manage", "ssh_auth"} or bool(controller._secret_values)
        controller.clear_secrets()
        if needs_wipe:
            self._clear_secret_buffer()

    def show(
        self, controller: InteractionController, *,
        on_finish: Callable[[InteractionController, ModalResult[Any]], Any] | None = None,
        on_dismiss: Callable[[InteractionController], None] | None = None,
        on_resume: Callable[[], None] | None = None,
        validator: Callable[[InteractionController], str | None] | None = None,
        extract: Callable[[InteractionController], Any] | None = None,
        status: str | None = None, panel_hint: bool = False,
        preserve_draft: bool = False, restore_draft: bool = True, push: bool = False,
    ) -> InteractionController:
        saved = self._capture_editor_draft() if preserve_draft else None
        entry = _ModalEntry(controller, on_finish, on_dismiss, on_resume, validator, extract, saved, restore_draft)
        if not push and self._stack:
            replaced = self._stack.pop()
            if replaced.on_dismiss is not None:
                replaced.on_dismiss(replaced.controller)
            elif replaced.controller.source == "runtime_auth" and callable(cb := replaced.controller.auth_callback):
                replaced.controller.auth_callback = None
                cb(None)
            self._wipe_entry_secrets(replaced.controller)
            if replaced.saved_draft is not None and entry.saved_draft is None:
                entry.saved_draft = replaced.saved_draft
        self._stack.append(entry)
        if status is not None:
            self._set_status(status, transient=False, panel_hint=panel_hint)
        self._invalidate()
        return controller

    def show_select(
        self, title: str, options: Sequence[ModalOption[Any] | Mapping[str, Any]], *,
        kind: str = "picker", field_id: str = "value", label: str = "", question: str = "",
        initial: int = 0, values: dict[str, Any] | None = None, source: str = "agent_input",
        on_preview: Callable[[dict[str, Any]], None] | None = None,
        on_finish: Callable[[InteractionController, ModalResult[Any]], Any] | None = None,
        on_dismiss: Callable[[InteractionController], None] | None = None,
        on_resume: Callable[[], None] | None = None, status: str | None = None,
        panel_hint: bool = False, preserve_draft: bool = False, push: bool = False,
    ) -> InteractionController:
        opts = _normalize_options(options)
        ctrl = InteractionController(
            kind=kind, source=source, title=title, question=question, values=dict(values or {}),
            fields=[{"id": field_id, "type": "single_select", "label": label, "required": True, "options": opts}],
            on_option_change=on_preview,
        )
        if opts and 0 <= initial < len(opts):
            ctrl.option_index = initial
        return self.show(
            ctrl, on_finish=on_finish, on_dismiss=on_dismiss, on_resume=on_resume,
            extract=lambda c: c.values.get(field_id), status=status, panel_hint=panel_hint, preserve_draft=preserve_draft, push=push,
        )

    def show_prompt(
        self, title: str, *, kind: str = "prompt", field_id: str = "value", label: str = "",
        question: str = "", required: bool = True, multiline: bool = False,
        values: dict[str, Any] | None = None, source: str = "agent_input",
        validator: Callable[[InteractionController], str | None] | None = None,
        on_finish: Callable[[InteractionController, ModalResult[str]], Any] | None = None,
        on_dismiss: Callable[[InteractionController], None] | None = None,
        on_resume: Callable[[], None] | None = None, status: str | None = None,
        panel_hint: bool = False, push: bool = False,
    ) -> InteractionController:
        ctrl = InteractionController(
            kind=kind, source=source, title=title, question=question, values=dict(values or {}),
            fields=[{"id": field_id, "type": "textarea" if multiline else "text", "label": label, "required": required, "options": []}],
        )
        return self.show(
            ctrl, on_finish=on_finish, on_dismiss=on_dismiss, on_resume=on_resume, validator=validator,
            extract=lambda c: str(c.values.get(field_id) or "").strip(), status=status, panel_hint=panel_hint, push=push,
        )

    def show_confirm(
        self, title: str, question: str, *, kind: str = "confirm", field_id: str = "confirm",
        label: str = "Confirm", confirm_label: str = "Confirm", cancel_label: str = "Cancel",
        confirm_description: str = "", cancel_description: str = "", confirm_value: str = "confirm",
        cancel_value: str = "cancel", source: str = "agent_input",
        on_finish: Callable[[InteractionController, ModalResult[bool]], Any] | None = None,
        on_dismiss: Callable[[InteractionController], None] | None = None, status: str | None = None,
    ) -> InteractionController:
        return self.show_select(
            title,
            [{"value": cancel_value, "label": cancel_label, "description": cancel_description}, {"value": confirm_value, "label": confirm_label, "description": confirm_description}],
            kind=kind, field_id=field_id, label=label, question=question, source=source,
            on_finish=(lambda c, res: on_finish(c, ModalResult(res.status, res.value == confirm_value if res.submitted else None))) if on_finish is not None else None,
            on_dismiss=on_dismiss, status=status,
        )

    def show_secret(
        self, title: str, fields: Sequence[Mapping[str, Any]], *, kind: str = "secret", question: str = "",
        source: str = "secret_manage", consumers: Mapping[str, Sequence[str]] | None = None,
        fixed_storages: Mapping[str, ManagedStorage] | None = None,
        on_finish: Callable[[InteractionController, ModalResult[dict[str, SecretSubmission]]], Any] | None = None,
        on_dismiss: Callable[[InteractionController], None] | None = None, status: str | None = None,
        preserve_draft: bool = False, push: bool = False,
    ) -> InteractionController:
        ctrl = InteractionController(
            kind=kind, source=source, title=title, question=question, fields=[dict(i) for i in fields],
            _secret_consumers={str(k): tuple(v) for k, v in (consumers or {}).items()},
            _secret_fixed_storages=dict(fixed_storages or {}),
        )
        return self.show(ctrl, on_finish=on_finish, on_dismiss=on_dismiss, extract=lambda c: c.secret_submissions(), status=status, preserve_draft=preserve_draft, push=push)

    async def _await_modal(self, show_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> ModalResult[Any]:
        fut: asyncio.Future[ModalResult[Any]] = asyncio.get_running_loop().create_future()
        show_fn(
            *args,
            on_finish=lambda _c, res: fut.set_result(res) if not fut.done() else None,
            on_dismiss=lambda _c: fut.set_result(ModalResult("dismissed")) if not fut.done() else None,
            **kwargs,
        )
        return await fut

    async def open(self, controller: InteractionController, **kwargs: Any) -> ModalResult[Any]:
        return await self._await_modal(self.show, controller, **kwargs)

    async def select(self, title: str, options: Sequence[ModalOption[T] | Mapping[str, Any]], **kwargs: Any) -> ModalResult[T]:
        return await self._await_modal(self.show_select, title, options, **kwargs)

    async def prompt(self, title: str, **kwargs: Any) -> ModalResult[str]:
        return await self._await_modal(self.show_prompt, title, **kwargs)

    async def confirm(self, title: str, question: str, **kwargs: Any) -> ModalResult[bool]:
        return await self._await_modal(self.show_confirm, title, question, **kwargs)

    async def secret(self, title: str, fields: Sequence[Mapping[str, Any]], **kwargs: Any) -> ModalResult[dict[str, SecretSubmission]]:
        return await self._await_modal(self.show_secret, title, fields, **kwargs)

    def promote_deferred(self) -> bool:
        if len(self._stack) < 2:
            return False
        deferred_entry = self._stack.pop(-2)
        replaced = self._stack.pop()
        if replaced.on_dismiss is not None:
            replaced.on_dismiss(replaced.controller)
        elif replaced.controller.source == "runtime_auth" and callable(cb := replaced.controller.auth_callback):
            replaced.controller.auth_callback = None
            cb(None)
        self._wipe_entry_secrets(replaced.controller)
        if replaced.saved_draft is not None and deferred_entry.saved_draft is None:
            deferred_entry.saved_draft = replaced.saved_draft
        self._stack.append(deferred_entry)
        self._invalidate()
        return True

    def finish(self, *, cancelled: bool = False) -> bool:
        if not self._stack:
            return True
        entry = self._stack[-1]
        if not cancelled and entry.validator is not None and (err := entry.validator(entry.controller)):
            entry.controller.error = err
            self._invalidate()
            return False
        self._stack.pop()
        below = self._stack[-1] if self._stack else None
        value = None if cancelled else (entry.extract(entry.controller) if entry.extract is not None else dict(entry.controller.values))
        result = ModalResult("cancelled" if cancelled else "submitted", value=value)
        try:
            if entry.on_finish is not None and entry.on_finish(entry.controller, result) is False:
                self._stack.append(entry)
                self._invalidate()
                return False
            if entry.restore_draft and entry.saved_draft is not None:
                self._restore_editor_draft(entry.saved_draft)
        finally:
            if not self._stack or self._stack[-1] is not entry:
                self._wipe_entry_secrets(entry.controller)
        if below is not None and self._stack and self._stack[-1] is below and below.on_resume is not None:
            below.on_resume()
        self._invalidate()
        return True

    def dismiss(self, *, clear_stack: bool = False) -> None:
        entries = list(reversed(self._stack)) if clear_stack else ([self._stack.pop()] if self._stack else [])
        if clear_stack:
            self._stack.clear()
        for entry in entries:
            if entry.restore_draft and entry.saved_draft is not None:
                self._restore_editor_draft(entry.saved_draft)
            if entry.on_dismiss is not None:
                entry.on_dismiss(entry.controller)
            elif entry.controller.source == "runtime_auth" and callable(cb := entry.controller.auth_callback):
                entry.controller.auth_callback = None
                cb(None)
            self._wipe_entry_secrets(entry.controller)
        self._invalidate()

    def wipe_secrets(self) -> None:
        for entry in self._stack:
            if entry.controller.source == "runtime_auth" and callable(cb := entry.controller.auth_callback):
                entry.controller.auth_callback = None
                cb(None)
            entry.controller.clear_secrets()
        self._clear_secret_buffer()
