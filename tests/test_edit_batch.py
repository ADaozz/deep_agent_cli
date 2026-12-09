"""Tests for atomic same-batch same-file edit merging across disk and StateBackend."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import threading
from unittest.mock import patch

import pytest
from deepagents.backends import StateBackend
from langchain_core.messages import AIMessage, ToolMessage

from agent.bootstrap.config import Settings
from agent.bootstrap.factory import create_agent
from agent.cli.interactions import InteractionController
from agent.cli.rendering import render_transcript
from agent.cli.state import CliState
from agent.execution.backend import BackendSelection
from agent.execution.filesystem import LineNumberedFilesystemBackend, WorkspaceCompositeBackend
from agent.execution.mutations import EditOp, apply_edit_batch
from agent.execution.policy import SandboxConfig
from agent.execution.types import ExecutionMode
from agent.runtime.approval_policy import Decision
from agent.runtime.runner import AgentRunner
from tests.cli_support import plain as _plain
from tests.conftest import scripted_model


def _disk_backend(root: Path) -> LineNumberedFilesystemBackend:
    return LineNumberedFilesystemBackend(root_dir=root, virtual_mode=True, max_file_size_mb=10)


def _sandbox_agent(model, backend, *, thread_id: str):
    return create_agent(
        model=model,
        backend_selection=BackendSelection(backend, ExecutionMode.SANDBOXED),
        permission_mode="allow",
        skills=[],
        thread_id=thread_id,
    )


def test_apply_edit_batch_pure_sequential_and_all_or_nothing() -> None:
    content = "a = 1\nb = 2\nc = 3\nd = 4\n"
    ok = apply_edit_batch(content, [
        EditOp("a = 1", "a = 1\na2 = 10"),
        EditOp("d = 4", "d = 40"),
    ])
    assert isinstance(ok[0], str)
    new_content, outcomes = ok
    assert new_content == "a = 1\na2 = 10\nb = 2\nc = 3\nd = 40\n"
    assert outcomes[0].start_lines == (1,)
    assert outcomes[1].start_lines == (5,)

    fail = apply_edit_batch(content, [
        EditOp("a = 1", "a = 99"),
        EditOp("missing", "x"),
        EditOp("d = 4", "d = 40"),
    ])
    assert isinstance(fail[0], int)
    failed_idx, error = fail
    assert failed_idx == 1
    assert "String not found" in error


def test_same_file_edit_batch_commits_once_with_real_lines_and_single_tui_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "app.py"
    target.write_text("a = 1\nb = 2\nc = 3\nd = 4\n", encoding="utf-8")
    backend = _disk_backend(tmp_path)

    open_modes: list[int] = []
    replaces: list[str] = []
    real_open = os.open
    real_replace = os.replace

    def counting_open(path, flags, *args, **kwargs):
        dir_fd = kwargs.get("dir_fd")
        if dir_fd is not None:
            if str(path) == target.name:
                open_modes.append(flags)
        elif Path(path).resolve() == target.resolve():
            open_modes.append(flags)
        return real_open(path, flags, *args, **kwargs)

    def counting_replace(src, dst, *args, **kwargs):
        if str(dst) == target.name or Path(dst).resolve() == target.resolve():
            replaces.append(str(dst))
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "open", counting_open)
    monkeypatch.setattr(os, "replace", counting_replace)

    model = scripted_model([
        AIMessage(content="", tool_calls=[
            {"id": "e1", "name": "edit", "args": {"file_path": "/app.py", "old_string": "a = 1", "new_string": "a = 1\na2 = 10"}},
            {"id": "e2", "name": "edit", "args": {"file_path": "/./app.py", "old_string": "c = 3", "new_string": "c = 30"}},
            {"id": "e3", "name": "edit", "args": {"file_path": "/app.py", "old_string": "d = 4", "new_string": "d = 40"}},
        ]),
        AIMessage(content="done"),
    ])
    runner = AgentRunner(
        prepared=create_agent(model=model, backend=backend, skills=[]),
        thread_id="batch-disk-ok",
    )
    events = []
    try:
        waiting = runner.invoke("update app.py", on_event=events.append)
        assert waiting.status == "waiting_confirmation"
        # Approval controller merges all 3 same-file edits into ONE action.
        ctrl = InteractionController.approval(waiting.pending_tool_calls)
        assert ctrl.title == "Approval required"
        assert "3 merged edits" in ctrl.question
        assert ctrl.tool_call_ids == ["e1", "e2", "e3"]

        resumed = runner.decide_tools(
            [{"tool_call_id": cid, "decision": "approve"} for cid in ("e1", "e2", "e3")],
            on_event=events.append,
        )
        assert resumed.status == "completed"
        assert target.read_text(encoding="utf-8") == "a = 1\na2 = 10\nb = 2\nc = 30\nd = 40\n"

        # Exactly ONE read open and ONE atomic replace commit for all 3 edits!
        read_opens = [m for m in open_modes if (m & os.O_ACCMODE) == os.O_RDONLY]
        write_commits = len(replaces) + len([m for m in open_modes if (m & os.O_ACCMODE) in (os.O_WRONLY, os.O_RDWR)])
        assert len(read_opens) == 1
        assert write_commits == 1

        messages = runner.prepared.graph.get_state(runner._thread_config()).values["messages"]
        results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
        assert all(results[cid].status == "success" for cid in ("e1", "e2", "e3"))
        assert results["e1"].artifact["edit_start_lines"] == [1]
        assert results["e2"].artifact["edit_start_lines"] == [4]
        assert results["e3"].artifact["edit_start_lines"] == [5]
        assert results["e1"].artifact["edit_merged_batch_size"] == 3

        # TUI folds all 3 into ONE Edited card with real line numbers.
        state = CliState()
        for ev in events:
            state.apply(ev)
        rendered = _plain(render_transcript(state, 100))
        assert rendered.count("Edited /app.py") == 1
        assert "Edited /app.py (+3 -2)" in rendered
        assert "2+ a2 = 10" in rendered
        assert "4+ c = 30" in rendered
    finally:
        runner.close()


def test_same_file_edit_batch_aborts_atomically_on_any_failure_zero_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "app.py"
    original = "a = 1\nb = 2\nc = 3\n"
    target.write_text(original, encoding="utf-8")
    backend = _disk_backend(tmp_path)

    write_opens = 0
    real_open = os.open

    def tracking_open(path, flags, *args, **kwargs):
        nonlocal write_opens
        if Path(path).resolve() == target.resolve() and (flags & os.O_ACCMODE) in (os.O_WRONLY, os.O_RDWR):
            write_opens += 1
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", tracking_open)

    model = scripted_model([
        AIMessage(content="", tool_calls=[
            {"id": "e1", "name": "edit", "args": {"file_path": "/app.py", "old_string": "a = 1", "new_string": "a = 99"}},
            {"id": "e2", "name": "edit", "args": {"file_path": "/app.py", "old_string": "DOES_NOT_EXIST", "new_string": "x"}},
            {"id": "e3", "name": "edit", "args": {"file_path": "/app.py", "old_string": "c = 3", "new_string": "c = 99"}},
        ]),
        AIMessage(content="will retry"),
    ])
    runner = AgentRunner(
        prepared=create_agent(model=model, backend=backend, skills=[]),
        thread_id="batch-disk-rollback",
    )
    try:
        waiting = runner.invoke("broken batch")
        assert waiting.status == "waiting_confirmation"
        resumed = runner.decide_tools([
            {"tool_call_id": "e1", "decision": "approve"},
            {"tool_call_id": "e2", "decision": "approve"},
            {"tool_call_id": "e3", "decision": "approve"},
        ])
        assert resumed.status == "completed"
        # File is completely untouched and zero write opens occurred!
        assert target.read_text(encoding="utf-8") == original
        assert write_opens == 0

        messages = runner.prepared.graph.get_state(runner._thread_config()).values["messages"]
        results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
        assert all(results[cid].status == "error" for cid in ("e1", "e2", "e3"))
        assert "String not found" in results["e2"].content
        assert "file unchanged" in results["e1"].content
        assert "edit #2" in results["e1"].content
        assert "file unchanged" in results["e3"].content
        assert all(results[cid].artifact is None for cid in ("e1", "e2", "e3"))
    finally:
        runner.close()


def test_same_file_edit_batch_dependent_order_sync_async_and_max_concurrency_one(tmp_path: Path) -> None:
    """Dependent edits (e2 matches output of e1) succeed in sync, async, and max_concurrency=1."""
    for mode in ("sync_default", "sync_serial", "async"):
        root = tmp_path / mode
        root.mkdir()
        target = root / "doc.txt"
        target.write_text("header\nbody\n", encoding="utf-8")
        prepared = _sandbox_agent(
            scripted_model([
                AIMessage(content="", tool_calls=[
                    {"id": f"{mode}-1", "name": "edit", "args": {"file_path": "/doc.txt", "old_string": "header", "new_string": "HEADER_V1"}},
                    {"id": f"{mode}-2", "name": "edit", "args": {"file_path": "/doc.txt", "old_string": "HEADER_V1\nbody", "new_string": "HEADER_V2\nBODY_V2"}},
                ]),
                AIMessage(content="ok"),
            ]),
            _disk_backend(root),
            thread_id=f"t-{mode}",
        )
        cfg = {"configurable": {"thread_id": f"t-{mode}"}}
        if mode == "sync_serial":
            cfg["max_concurrency"] = 1
        if mode == "async":
            asyncio.run(prepared.graph.ainvoke({"messages": [{"role": "user", "content": "edit"}]}, cfg))
        else:
            prepared.graph.invoke({"messages": [{"role": "user", "content": "edit"}]}, cfg)
        assert target.read_text(encoding="utf-8") == "HEADER_V2\nBODY_V2\n"


@pytest.mark.parametrize("use_async", [False, True])
def test_state_backend_same_file_edit_batch_preserves_all_edits_and_rolls_back_on_error(use_async: bool) -> None:
    # 1) All edits succeed -> all changes preserved in final StateBackend file!
    sb = StateBackend()
    prepared = _sandbox_agent(
        scripted_model([
            AIMessage(content="", tool_calls=[
                {"id": "w0", "name": "write", "args": {"file_path": "/s.py", "content": "x = 1\ny = 2\nz = 3\n"}},
            ]),
            AIMessage(content="", tool_calls=[
                {"id": "s1", "name": "edit", "args": {"file_path": "/s.py", "old_string": "x = 1", "new_string": "x = 10"}},
                {"id": "s2", "name": "edit", "args": {"file_path": "/s.py", "old_string": "y = 2", "new_string": "y = 20"}},
                {"id": "s3", "name": "edit", "args": {"file_path": "/s.py", "old_string": "z = 3", "new_string": "z = 30"}},
            ]),
            AIMessage(content="done"),
        ]),
        sb,
        thread_id=f"state-ok-{use_async}",
    )
    cfg = {"configurable": {"thread_id": f"state-ok-{use_async}"}}
    if use_async:
        out = asyncio.run(prepared.graph.ainvoke({"messages": [{"role": "user", "content": "go"}]}, cfg))
    else:
        out = prepared.graph.invoke({"messages": [{"role": "user", "content": "go"}]}, cfg)
    assert out["files"]["/s.py"]["content"] == "x = 10\ny = 20\nz = 30\n"
    msgs = {m.tool_call_id: m for m in out["messages"] if isinstance(m, ToolMessage)}
    assert msgs["s1"].artifact["edit_start_lines"] == [1]
    assert msgs["s2"].artifact["edit_start_lines"] == [2]
    assert msgs["s3"].artifact["edit_start_lines"] == [3]

    # 2) One edit fails -> atomic rollback leaves StateBackend file untouched!
    sb2 = StateBackend()
    prepared2 = _sandbox_agent(
        scripted_model([
            AIMessage(content="", tool_calls=[
                {"id": "w0", "name": "write", "args": {"file_path": "/s.py", "content": "x = 1\ny = 2\n"}},
            ]),
            AIMessage(content="", tool_calls=[
                {"id": "f1", "name": "edit", "args": {"file_path": "/s.py", "old_string": "x = 1", "new_string": "x = 99"}},
                {"id": "f2", "name": "edit", "args": {"file_path": "/s.py", "old_string": "NOPE", "new_string": "y = 99"}},
            ]),
            AIMessage(content="done"),
        ]),
        sb2,
        thread_id=f"state-fail-{use_async}",
    )
    cfg2 = {"configurable": {"thread_id": f"state-fail-{use_async}"}}
    if use_async:
        out2 = asyncio.run(prepared2.graph.ainvoke({"messages": [{"role": "user", "content": "go"}]}, cfg2))
    else:
        out2 = prepared2.graph.invoke({"messages": [{"role": "user", "content": "go"}]}, cfg2)
    assert out2["files"]["/s.py"]["content"] == "x = 1\ny = 2\n"


@pytest.mark.parametrize("pair", [
    ("write", "write"),
    ("write", "edit"),
    ("edit", "write"),
    ("edit", "delete"),
    ("delete", "edit"),
])
def test_mixed_same_path_mutations_remain_rejected(tmp_path: Path, pair: tuple[str, str]) -> None:
    target = tmp_path / "f.txt"
    target.write_text("alpha\nbeta\n", encoding="utf-8")

    def call_args(kind: str, idx: int) -> dict:
        if kind == "write":
            return {"file_path": "/f.txt", "content": f"v{idx}\n"}
        if kind == "edit":
            return {"file_path": "/f.txt", "old_string": "alpha", "new_string": f"A{idx}"}
        return {"file_path": "/f.txt"}

    first_kind, second_kind = pair
    prepared = _sandbox_agent(
        scripted_model([
            AIMessage(content="", tool_calls=[
                {"id": "m1", "name": first_kind, "args": call_args(first_kind, 1)},
                {"id": "m2", "name": second_kind, "args": call_args(second_kind, 2)},
            ]),
            AIMessage(content="done"),
        ]),
        _disk_backend(tmp_path),
        thread_id=f"mix-{pair}",
    )
    out = prepared.graph.invoke({"messages": [{"role": "user", "content": "go"}]}, {"configurable": {"thread_id": f"mix-{pair}"}})
    msgs = {m.tool_call_id: m for m in out["messages"] if isinstance(m, ToolMessage)}
    assert msgs["m1"].status == "success"
    assert msgs["m2"].status == "error"
    assert "parallel file mutations to the same path" in msgs["m2"].content


def test_hitl_partial_reject_only_applies_approved_edit(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("a = 1\nb = 2\n", encoding="utf-8")
    runner = AgentRunner(
        prepared=create_agent(
            model=scripted_model([
                AIMessage(content="", tool_calls=[
                    {"id": "e1", "name": "edit", "args": {"file_path": "/app.py", "old_string": "a = 1", "new_string": "a = 10"}},
                    {"id": "e2", "name": "edit", "args": {"file_path": "/app.py", "old_string": "b = 2", "new_string": "b = 20"}},
                ]),
                AIMessage(content="done"),
            ]),
            backend=_disk_backend(tmp_path),
            skills=[],
        ),
        thread_id="hitl-partial",
    )
    try:
        waiting = runner.invoke("partial")
        assert waiting.status == "waiting_confirmation"
        resumed = runner.decide_tools([
            {"tool_call_id": "e1", "decision": "reject"},
            {"tool_call_id": "e2", "decision": "approve"},
        ])
        assert resumed.status == "completed"
        assert target.read_text(encoding="utf-8") == "a = 1\nb = 20\n"
    finally:
        runner.close()


def test_auto_mode_denied_edit_is_excluded_from_merged_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In auto mode, if Flash denies one edit on an outside-workspace path, only allowed edits execute."""
    from tests.host_command import HostCommandBackend

    workspace = tmp_path / "ws"
    extra = tmp_path / "extra"
    workspace.mkdir()
    extra.mkdir()
    target = extra / "cfg.txt"
    target.write_text("k1 = 1\nk2 = 2\nk3 = 3\n", encoding="utf-8")

    executor = HostCommandBackend(workspace)
    composite = WorkspaceCompositeBackend(executor, skills_dir=None)
    composite.routes["/extra/"] = LineNumberedFilesystemBackend(root_dir=extra, virtual_mode=True, max_file_size_mb=10)
    composite.sorted_routes = sorted(composite.routes.items(), key=lambda item: len(item[0]), reverse=True)

    async def fake_classify(api_key, trust_env, evidence, cancelled):
        del api_key, trust_env, cancelled
        args = json.loads(evidence)["action"]["args"]
        if args.get("new_string") == "k2 = 99":
            return Decision("deny", "禁止修改 k2。")
        return Decision("allow", "允许修改。")

    monkeypatch.setattr("agent.runtime.auto_approval.classify", fake_classify)
    model = scripted_model([
        AIMessage(content="", tool_calls=[
            {"id": "a1", "name": "edit", "args": {"file_path": "/extra/cfg.txt", "old_string": "k1 = 1", "new_string": "k1 = 10"}},
            {"id": "a2", "name": "edit", "args": {"file_path": "/extra/cfg.txt", "old_string": "k2 = 2", "new_string": "k2 = 99"}},
            {"id": "a3", "name": "edit", "args": {"file_path": "/extra/cfg.txt", "old_string": "k3 = 3", "new_string": "k3 = 30"}},
        ]),
        AIMessage(content="done"),
    ])
    with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(composite, ExecutionMode.SANDBOXED)):
        runner = AgentRunner(
            model=model,
            settings=Settings(resolved_deepseek_api_key="test", sandbox=SandboxConfig(workspace=workspace)),
            thread_id="auto-deny-one",
        )
        try:
            runner.request_permission_change("auto")
            result = runner.invoke("update cfg")
            assert result.status == "completed"
            messages = runner.prepared.graph.get_state(runner._thread_config()).values["messages"]
            msgs = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
            assert msgs["a1"].status == "success"
            assert msgs["a3"].status == "success"
            assert msgs["a2"].status == "error"
            assert "禁止修改 k2" in msgs["a2"].content
            assert target.read_text(encoding="utf-8") == "k1 = 10\nk2 = 2\nk3 = 30\n"
        finally:
            runner.close()


def test_different_files_edit_in_parallel_without_blocking(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("b = 1\n", encoding="utf-8")
    barrier = threading.Barrier(2, timeout=3.0)

    class BarrierBackend(LineNumberedFilesystemBackend):
        def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False):
            barrier.wait()
            return super().edit(file_path, old_string, new_string, replace_all=replace_all)

    prepared = _sandbox_agent(
        scripted_model([
            AIMessage(content="", tool_calls=[
                {"id": "pa", "name": "edit", "args": {"file_path": "/a.txt", "old_string": "a = 1", "new_string": "a = 2"}},
                {"id": "pb", "name": "edit", "args": {"file_path": "/b.txt", "old_string": "b = 1", "new_string": "b = 2"}},
            ]),
            AIMessage(content="done"),
        ]),
        BarrierBackend(root_dir=tmp_path, virtual_mode=True, max_file_size_mb=10),
        thread_id="par-files",
    )
    prepared.graph.invoke({"messages": [{"role": "user", "content": "edit both"}]}, {"configurable": {"thread_id": "par-files"}})
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "a = 2\n"
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "b = 2\n"


def test_auto_mode_merged_edit_passes_journal_claim_and_blocks_stale_peer_before_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Merged edits must pass through AutoApprovalMiddleware (journal claim/finish + stale gate)."""
    from tests.host_command import HostCommandBackend

    workspace = tmp_path / "ws"
    workspace.mkdir()
    target = workspace / "app.py"
    target.write_text("a = 1\nb = 2\n", encoding="utf-8")
    executor = HostCommandBackend(workspace)
    composite = WorkspaceCompositeBackend(executor, skills_dir=None)

    model = scripted_model([
        AIMessage(content="", tool_calls=[
            {"id": "j1", "name": "edit", "args": {"file_path": f"{composite.workspace_root}/app.py", "old_string": "a = 1", "new_string": "a = 10"}},
            {"id": "j2", "name": "edit", "args": {"file_path": f"{composite.workspace_root}/app.py", "old_string": "b = 2", "new_string": "b = 20"}},
        ]),
        AIMessage(content="done"),
    ])
    with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(composite, ExecutionMode.SANDBOXED)):
        runner = AgentRunner(
            model=model,
            settings=Settings(resolved_deepseek_api_key="test", sandbox=SandboxConfig(workspace=workspace)),
            thread_id="auto-journal-finish",
        )
        try:
            runner.request_permission_change("auto")
            result = runner.invoke("update app.py")
            assert result.status == "completed"
            assert target.read_text(encoding="utf-8") == "a = 10\nb = 20\n"
            journal = runner.prepared.graph.checkpointer._auto_approval_journal
            rows = journal.conn.execute("SELECT execution FROM auto_approval").fetchall()
            assert len(rows) == 2
            assert all(row[0] == "finished" for row in rows)
        finally:
            runner.close()

    # Now mutate one peer's journal fingerprint right after planning so claim_batch rejects atomically
    # BEFORE any byte is written for that stale peer.
    target.write_text("a = 1\nb = 2\n", encoding="utf-8")
    model2 = scripted_model([
        AIMessage(content="", tool_calls=[
            {"id": "s1", "name": "edit", "args": {"file_path": f"{composite.workspace_root}/app.py", "old_string": "a = 1", "new_string": "a = 10"}},
            {"id": "s2", "name": "edit", "args": {"file_path": f"{composite.workspace_root}/app.py", "old_string": "b = 2", "new_string": "b = 20"}},
        ]),
        AIMessage(content="done"),
    ])
    with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(composite, ExecutionMode.SANDBOXED)):
        runner2 = AgentRunner(
            model=model2,
            settings=Settings(resolved_deepseek_api_key="test", sandbox=SandboxConfig(workspace=workspace)),
            thread_id="auto-stale-peer",
        )
        try:
            runner2.request_permission_change("auto")
            assert runner2.apply_pending_config_if_idle() is True
            journal2 = runner2.prepared.graph.checkpointer._auto_approval_journal
            real_claim_batch = journal2.claim_batch

            def corrupt_second_and_claim(items, fingerprint):
                # Corrupt second peer's policy_fingerprint in SQLite right before atomic batch claim.
                if len(items) == 2:
                    with journal2.lock, journal2.conn:
                        journal2.conn.execute(
                            "UPDATE auto_approval SET policy_fingerprint='stale-fp' WHERE call_key=?",
                            (items[1][0],),
                        )
                return real_claim_batch(items, fingerprint)

            monkeypatch.setattr(journal2, "claim_batch", corrupt_second_and_claim)
            res2 = runner2.invoke("update with stale peer")
            assert res2.status == "completed"
            messages = runner2.prepared.graph.get_state(runner2._thread_config()).values["messages"]
            msgs = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
            # Stale peer s2 was blocked and NEVER written to disk!
            assert msgs["s2"].status == "error"
            assert "审批环境已变化" in msgs["s2"].content
            assert "b = 2\n" in target.read_text(encoding="utf-8")
        finally:
            runner2.close()


def test_auto_mode_merged_edit_cancel_after_commit_still_delivers_peer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If Esc/cancel arrives after edit #1 commits the merged batch, edit #2 still receives its committed result."""
    from tests.host_command import HostCommandBackend

    workspace = tmp_path / "ws"
    workspace.mkdir()
    target = workspace / "app.py"
    target.write_text("a = 1\nb = 2\n", encoding="utf-8")
    executor = HostCommandBackend(workspace)
    composite = WorkspaceCompositeBackend(executor, skills_dir=None)

    model = scripted_model([
        AIMessage(content="", tool_calls=[
            {"id": "c1", "name": "edit", "args": {"file_path": f"{composite.workspace_root}/app.py", "old_string": "a = 1", "new_string": "a = 10"}},
            {"id": "c2", "name": "edit", "args": {"file_path": f"{composite.workspace_root}/app.py", "old_string": "b = 2", "new_string": "b = 20"}},
        ]),
        AIMessage(content="done"),
    ])
    with patch("agent.bootstrap.factory.select_backend", return_value=BackendSelection(composite, ExecutionMode.SANDBOXED)):
        runner = AgentRunner(
            model=model,
            settings=Settings(resolved_deepseek_api_key="test", sandbox=SandboxConfig(workspace=workspace)),
            thread_id="auto-cancel-after-commit",
        )
        try:
            runner.request_permission_change("auto")
            assert runner.apply_pending_config_if_idle() is True
            real_edit_batch = composite.edit_batch

            def commit_then_cancel(file_path, ops):
                res = real_edit_batch(file_path, ops)
                # User presses Esc right after disk write commits, before c2 enters AutoApproval._before_tool.
                runner.request_cancel()
                return res

            monkeypatch.setattr(composite, "edit_batch", commit_then_cancel)
            # Run serially (max_concurrency=1) so c2 deterministically arrives AFTER commit_then_cancel.
            cfg = {**runner._thread_config(), "max_concurrency": 1}
            runner.prepared.run_controller.begin_run()
            runner.prepared.graph.invoke({"messages": [{"role": "user", "content": "edit"}]}, cfg)
            messages = runner.prepared.graph.get_state(runner._thread_config()).values["messages"]
            msgs = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
            assert target.read_text(encoding="utf-8") == "a = 10\nb = 20\n"
            assert msgs["c1"].status == "success"
            assert msgs["c2"].status == "success"
            assert "Cancelled by user" not in msgs["c2"].content
            journal = runner.prepared.graph.checkpointer._auto_approval_journal
            rows = journal.conn.execute("SELECT execution FROM auto_approval").fetchall()
            assert len(rows) == 2 and all(row[0] == "finished" for row in rows)
        finally:
            runner.close()


def test_invalid_edit_args_prevents_merging_in_approval_and_coordinator() -> None:
    """Same-file edits with any schema-invalid call stay unmerged in both approval UI and EditBatchCoordinator."""
    from agent.middleware.workspace_filesystem import EditBatchCoordinator

    approval_calls = [
        {"toolCallId": "ok1", "name": "edit", "args": {"file_path": "/app.py", "old_string": "a", "new_string": "b"}},
        {"toolCallId": "bad2", "name": "edit", "args": {"file_path": "/app.py", "old_string": "c"}},  # missing new_string
        {"toolCallId": "ok3", "name": "edit", "args": {"file_path": "/app.py", "old_string": "d", "new_string": "e"}},
    ]
    ctrl = InteractionController.approval(approval_calls)
    assert "merged edits" not in ctrl.question
    assert ctrl.title == "Approval required (3 actions)"

    ai_calls = [
        {"id": "ok1", "name": "edit", "args": {"file_path": "/app.py", "old_string": "a", "new_string": "b"}},
        {"id": "bad2", "name": "edit", "args": {"file_path": "/app.py", "old_string": "c"}},
        {"id": "ok3", "name": "edit", "args": {"file_path": "/app.py", "old_string": "d", "new_string": "e"}},
    ]
    coordinator = EditBatchCoordinator()
    coordinator.register_from_messages([AIMessage(content="", tool_calls=ai_calls)])
    assert coordinator.plan_for("ok1") is None
    assert coordinator.plan_for("bad2") is None
    assert coordinator.plan_for("ok3") is None
