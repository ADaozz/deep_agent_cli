"""Unified programmable modal host, stack lifecycle, draft preservation, and secret wiping."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

from agent.cli.interactions import InteractionController
from agent.cli.pasted_content import PastedContentDraft
from agent.cli.skills import SkillDraft
from agent.secrets.store import ManagedStorage, SecretSubmission

T = TypeVar("T")
ModalStatus = Literal["submitted", "cancelled", "dismissed"]


@dataclass(frozen=True, slots=True)
class ModalResult(Generic[T]):
    """Outcome returned by a modal lifecycle or awaited from ``ModalHost``."""

    status: ModalStatus
    value: T | None = None

    @property
    def submitted(self) -> bool:
        return self.status == "submitted"


@dataclass(frozen=True, slots=True)
class ModalOption(Generic[T]):
    """Typed option for ``ModalHost.select`` / ``ModalHost.show_select``."""

    value: T
    label: str
    description: str = ""
    right_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        item: dict[str, Any] = {
            "value": self.value,
            "label": self.label,
            "description": self.description,
        }
        if self.right_label:
            item["right_label"] = self.right_label
        return item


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
    """Single programmatic host for all CLI modals, pickers, confirmations, and wizards.

    Owns the modal stack (replacing single-slot deferred dialogs), editor draft
    save/restore, secret buffer + kill-ring wiping, and sync/async lifecycles.
    Can be instantiated with zero arguments in lightweight unit-test stubs.
    """

    def __init__(
        self,
        *,
        buffer: Any = None,
        drafts: Any = None,
        invalidate: Callable[[], None] | None = None,
        set_status: Callable[..., None] | None = None,
        clear_secret_buffer: Callable[[], None] | None = None,
    ) -> None:
        self._buffer = buffer
        self._drafts = drafts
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
        if buf is None or drafts is None:
            return None
        if buf.text or drafts.pasted.has_blocks or drafts.skill.has_blocks:
            saved = (buf.document, drafts.pasted, drafts.skill)
            drafts.pasted = PastedContentDraft()
            drafts.skill = SkillDraft()
            buf.reset()
            return saved
        return None

    def _restore_editor_draft(self, saved: Any) -> None:
        if saved is None or self._buffer is None or self._drafts is None:
            return
        document, pasted, skill = saved
        self._drafts.pasted = pasted
        self._drafts.skill = skill
        self._buffer.set_document(document)

    def _wipe_entry_secrets(self, controller: InteractionController) -> None:
        needs_wipe = (
            controller.has_secret_fields
            or controller.source in {"runtime_auth", "secret_manage", "ssh_auth"}
            or bool(controller._secret_values)
        )
        controller.clear_secrets()
        if needs_wipe:
            self._clear_secret_buffer()

    def show(
        self,
        controller: InteractionController,
        *,
        on_finish: Callable[[InteractionController, ModalResult[Any]], Any] | None = None,
        on_dismiss: Callable[[InteractionController], None] | None = None,
        on_resume: Callable[[], None] | None = None,
        validator: Callable[[InteractionController], str | None] | None = None,
        extract: Callable[[InteractionController], Any] | None = None,
        status: str | None = None,
        panel_hint: bool = False,
        preserve_draft: bool = False,
        restore_draft: bool = True,
        push: bool = False,
    ) -> InteractionController:
        saved = self._capture_editor_draft() if preserve_draft else None
        entry = _ModalEntry(
            controller=controller,
            on_finish=on_finish,
            on_dismiss=on_dismiss,
            on_resume=on_resume,
            validator=validator,
            extract=extract,
            saved_draft=saved,
            restore_draft=restore_draft,
        )
        if not push and self._stack:
            replaced = self._stack.pop()
            self._wipe_entry_secrets(replaced.controller)
            if replaced.saved_draft is not None and entry.saved_draft is None:
                entry.saved_draft = replaced.saved_draft
        self._stack.append(entry)
        if status is not None:
            self._set_status(status, transient=False, panel_hint=panel_hint)
        self._invalidate()
        return controller

    def show_select(
        self,
        title: str,
        options: Sequence[ModalOption[Any] | Mapping[str, Any]],
        *,
        kind: str = "picker",
        field_id: str = "value",
        label: str = "",
        question: str = "",
        initial: int = 0,
        values: dict[str, Any] | None = None,
        source: str = "agent_input",
        on_preview: Callable[[dict[str, Any]], None] | None = None,
        on_finish: Callable[[InteractionController, ModalResult[Any]], Any] | None = None,
        on_dismiss: Callable[[InteractionController], None] | None = None,
        on_resume: Callable[[], None] | None = None,
        status: str | None = None,
        panel_hint: bool = False,
        preserve_draft: bool = False,
        push: bool = False,
    ) -> InteractionController:
        opts = _normalize_options(options)
        controller = InteractionController(
            kind=kind,
            source=source,
            title=title,
            question=question,
            values=dict(values or {}),
            fields=[{
                "id": field_id,
                "type": "single_select",
                "label": label,
                "required": True,
                "options": opts,
            }],
            on_option_change=on_preview,
        )
        if opts and 0 <= initial < len(opts):
            controller.option_index = initial
        return self.show(
            controller,
            on_finish=on_finish,
            on_dismiss=on_dismiss,
            on_resume=on_resume,
            extract=lambda c: c.values.get(field_id),
            status=status,
            panel_hint=panel_hint,
            preserve_draft=preserve_draft,
            push=push,
        )

    def show_prompt(
        self,
        title: str,
        *,
        kind: str = "prompt",
        field_id: str = "value",
        label: str = "",
        question: str = "",
        required: bool = True,
        multiline: bool = False,
        values: dict[str, Any] | None = None,
        source: str = "agent_input",
        validator: Callable[[InteractionController], str | None] | None = None,
        on_finish: Callable[[InteractionController, ModalResult[str]], Any] | None = None,
        on_dismiss: Callable[[InteractionController], None] | None = None,
        on_resume: Callable[[], None] | None = None,
        status: str | None = None,
        panel_hint: bool = False,
        push: bool = False,
    ) -> InteractionController:
        controller = InteractionController(
            kind=kind,
            source=source,
            title=title,
            question=question,
            values=dict(values or {}),
            fields=[{
                "id": field_id,
                "type": "textarea" if multiline else "text",
                "label": label,
                "required": required,
                "options": [],
            }],
        )
        return self.show(
            controller,
            on_finish=on_finish,
            on_dismiss=on_dismiss,
            on_resume=on_resume,
            validator=validator,
            extract=lambda c: str(c.values.get(field_id) or "").strip(),
            status=status,
            panel_hint=panel_hint,
            push=push,
        )

    def show_confirm(
        self,
        title: str,
        question: str,
        *,
        kind: str = "confirm",
        field_id: str = "confirm",
        label: str = "Confirm",
        confirm_label: str = "Confirm",
        cancel_label: str = "Cancel",
        confirm_description: str = "",
        cancel_description: str = "",
        confirm_value: str = "confirm",
        cancel_value: str = "cancel",
        source: str = "agent_input",
        on_finish: Callable[[InteractionController, ModalResult[bool]], Any] | None = None,
        on_dismiss: Callable[[InteractionController], None] | None = None,
        status: str | None = None,
    ) -> InteractionController:
        return self.show_select(
            title,
            [
                {"value": cancel_value, "label": cancel_label, "description": cancel_description},
                {"value": confirm_value, "label": confirm_label, "description": confirm_description},
            ],
            kind=kind,
            field_id=field_id,
            label=label,
            question=question,
            source=source,
            on_finish=(
                (lambda c, res: on_finish(c, ModalResult(res.status, res.value == confirm_value if res.submitted else None)))
                if on_finish is not None else None
            ),
            on_dismiss=on_dismiss,
            status=status,
        )

    def show_secret(
        self,
        title: str,
        fields: Sequence[Mapping[str, Any]],
        *,
        kind: str = "secret",
        question: str = "",
        source: str = "secret_manage",
        consumers: Mapping[str, Sequence[str]] | None = None,
        fixed_storages: Mapping[str, ManagedStorage] | None = None,
        on_finish: Callable[[InteractionController, ModalResult[dict[str, SecretSubmission]]], Any] | None = None,
        on_dismiss: Callable[[InteractionController], None] | None = None,
        status: str | None = None,
        preserve_draft: bool = False,
        push: bool = False,
    ) -> InteractionController:
        controller = InteractionController(
            kind=kind,
            source=source,
            title=title,
            question=question,
            fields=[dict(item) for item in fields],
            _secret_consumers={str(k): tuple(v) for k, v in (consumers or {}).items()},
            _secret_fixed_storages=dict(fixed_storages or {}),
        )
        return self.show(
            controller,
            on_finish=on_finish,
            on_dismiss=on_dismiss,
            extract=lambda c: c.secret_submissions(),
            status=status,
            preserve_draft=preserve_draft,
            push=push,
        )

    async def open(
        self,
        controller: InteractionController,
        *,
        extract: Callable[[InteractionController], T] | None = None,
        validator: Callable[[InteractionController], str | None] | None = None,
        status: str | None = None,
        panel_hint: bool = False,
        preserve_draft: bool = False,
        push: bool = False,
    ) -> ModalResult[T]:
        fut: asyncio.Future[ModalResult[T]] = asyncio.get_running_loop().create_future()

        def _done(_ctrl: InteractionController, res: ModalResult[T]) -> None:
            if not fut.done():
                fut.set_result(res)

        def _dismissed(_ctrl: InteractionController) -> None:
            if not fut.done():
                fut.set_result(ModalResult("dismissed"))

        self.show(
            controller,
            on_finish=_done,
            on_dismiss=_dismissed,
            validator=validator,
            extract=extract,
            status=status,
            panel_hint=panel_hint,
            preserve_draft=preserve_draft,
            push=push,
        )
        return await fut

    async def select(
        self,
        title: str,
        options: Sequence[ModalOption[T] | Mapping[str, Any]],
        **kwargs: Any,
    ) -> ModalResult[T]:
        fut: asyncio.Future[ModalResult[T]] = asyncio.get_running_loop().create_future()
        self.show_select(
            title,
            options,
            on_finish=lambda _c, res: fut.set_result(res) if not fut.done() else None,
            on_dismiss=lambda _c: fut.set_result(ModalResult("dismissed")) if not fut.done() else None,
            **kwargs,
        )
        return await fut

    async def prompt(self, title: str, **kwargs: Any) -> ModalResult[str]:
        fut: asyncio.Future[ModalResult[str]] = asyncio.get_running_loop().create_future()
        self.show_prompt(
            title,
            on_finish=lambda _c, res: fut.set_result(res) if not fut.done() else None,
            on_dismiss=lambda _c: fut.set_result(ModalResult("dismissed")) if not fut.done() else None,
            **kwargs,
        )
        return await fut

    async def confirm(self, title: str, question: str, **kwargs: Any) -> ModalResult[bool]:
        fut: asyncio.Future[ModalResult[bool]] = asyncio.get_running_loop().create_future()
        self.show_confirm(
            title,
            question,
            on_finish=lambda _c, res: fut.set_result(res) if not fut.done() else None,
            on_dismiss=lambda _c: fut.set_result(ModalResult("dismissed")) if not fut.done() else None,
            **kwargs,
        )
        return await fut

    async def secret(
        self,
        title: str,
        fields: Sequence[Mapping[str, Any]],
        **kwargs: Any,
    ) -> ModalResult[dict[str, SecretSubmission]]:
        fut: asyncio.Future[ModalResult[dict[str, SecretSubmission]]] = asyncio.get_running_loop().create_future()
        self.show_secret(
            title,
            fields,
            on_finish=lambda _c, res: fut.set_result(res) if not fut.done() else None,
            on_dismiss=lambda _c: fut.set_result(ModalResult("dismissed")) if not fut.done() else None,
            **kwargs,
        )
        return await fut

    def finish(self, *, cancelled: bool = False) -> bool:
        """Complete or cancel the active modal. Returns False if kept open (validation/confirm)."""
        if not self._stack:
            return True
        entry = self._stack[-1]
        if not cancelled and entry.validator is not None:
            err = entry.validator(entry.controller)
            if err:
                entry.controller.error = err
                self._invalidate()
                return False
        self._stack.pop()
        below = self._stack[-1] if self._stack else None
        if entry.restore_draft and entry.saved_draft is not None:
            self._restore_editor_draft(entry.saved_draft)
        value = None
        if not cancelled:
            value = entry.extract(entry.controller) if entry.extract is not None else dict(entry.controller.values)
        result = ModalResult("cancelled" if cancelled else "submitted", value=value)
        keep_open = False
        if entry.on_finish is not None:
            keep_open = entry.on_finish(entry.controller, result) is False
        if keep_open:
            self._stack.append(entry)
            self._invalidate()
            return False
        self._wipe_entry_secrets(entry.controller)
        if below is not None and self._stack and self._stack[-1] is below and below.on_resume is not None:
            below.on_resume()
        self._invalidate()
        return True

    def dismiss(self, *, clear_stack: bool = False) -> None:
        """Dismiss the top modal (or entire stack), firing on_dismiss hooks and wiping secrets."""
        entries = list(reversed(self._stack)) if clear_stack else ([self._stack.pop()] if self._stack else [])
        if clear_stack:
            self._stack.clear()
        for entry in entries:
            if entry.restore_draft and entry.saved_draft is not None:
                self._restore_editor_draft(entry.saved_draft)
            callback = entry.controller.auth_callback
            if entry.on_dismiss is not None:
                entry.on_dismiss(entry.controller)
            elif entry.controller.source == "runtime_auth" and callable(callback):
                entry.controller.auth_callback = None
                callback(None)
            self._wipe_entry_secrets(entry.controller)
        self._invalidate()

    def wipe_secrets(self) -> None:
        for entry in self._stack:
            callback = entry.controller.auth_callback
            if entry.controller.source == "runtime_auth" and callable(callback):
                entry.controller.auth_callback = None
                callback(None)
            entry.controller.clear_secrets()
        self._clear_secret_buffer()
