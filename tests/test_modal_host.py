"""Contract tests for the unified ModalHost programmable API, stack, and security invariants."""

from __future__ import annotations

import asyncio
import pytest
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document

from agent.cli.interactions import resolve_secret_storage_policy
from agent.cli.modal_host import ModalHost, ModalOption
from agent.cli.view_state import InputDrafts


def test_modal_host_async_select_prompt_confirm_and_cancel() -> None:
    async def scenario() -> None:
        buf = Buffer()
        drafts = InputDrafts()
        wiped: list[bool] = []
        host = ModalHost(buffer=buf, drafts=drafts, clear_secret_buffer=lambda: wiped.append(True))

        # 1) Async select
        sel_task = asyncio.create_task(host.select(
            "Choose color",
            [ModalOption("red", "Red"), ModalOption("blue", "Blue")],
            initial=1,
        ))
        await asyncio.sleep(0)
        assert host.current is not None and host.current.option_index == 1
        assert host.current.accept("") is True
        host.finish(cancelled=False)
        res = await sel_task
        assert res.submitted and res.value == "blue"

        # 2) Async prompt with validator
        prompt_task = asyncio.create_task(host.prompt(
            "Alias",
            validator=lambda c: "too short" if len(str(c.values.get("value") or "")) < 3 else None,
        ))
        await asyncio.sleep(0)
        assert host.current is not None
        assert host.current.accept("ab") is True
        assert host.finish(cancelled=False) is False  # validator keeps open
        assert host.current is not None and host.current.error == "too short"
        assert host.current.accept("prod") is True
        assert host.finish(cancelled=False) is True
        pres = await prompt_task
        assert pres.submitted and pres.value == "prod"

        # 3) Async confirm cancelled -> status="cancelled"
        conf_task = asyncio.create_task(host.confirm("Delete?", "Are you sure?"))
        await asyncio.sleep(0)
        host.finish(cancelled=True)
        cres = await conf_task
        assert cres.status == "cancelled" and cres.value is None

    asyncio.run(scenario())


def test_modal_host_stack_push_resume_draft_and_secret_wipe() -> None:
    buf = Buffer(document=Document("draft text", cursor_position=10))
    drafts = InputDrafts()
    resumed: list[bool] = []
    wiped: list[bool] = []
    host = ModalHost(buffer=buf, drafts=drafts, clear_secret_buffer=lambda: wiped.append(True))

    first = host.show_prompt("First", kind="first", on_resume=lambda: resumed.append(True))
    second = host.show_secret(
        "Secret",
        [{"id": "tok", "type": "secret", "label": "TOK", "required": True, "secret_name": "TOK", "secret_scope": "sandbox"}],
        kind="sec", preserve_draft=True, push=True,
    )
    assert buf.text == ""
    assert host.current is second
    assert host.deferred is first
    second._secret_values["tok"] = "top-secret-123"

    host.finish(cancelled=True)
    assert second._secret_values == {}
    assert wiped
    assert buf.text == "draft text"
    assert host.current is first
    assert host.deferred is None
    assert resumed == [True]


def test_resolve_secret_storage_policy_rejects_unknown_scope() -> None:
    with pytest.raises(ValueError, match="Unsupported secret_scope"):
        resolve_secret_storage_policy({"secret_scope": "global", "secret_name": "X"})
