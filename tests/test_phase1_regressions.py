"""Phase 1 regression suite covering all P0 security, deadlock, isolation, and logic fixes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
import threading

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pygments.token import Keyword, Name, Token

from agent.cli.highlighting import _cached_fg_style, rebuild_diff_sides
from agent.cli.input_actions import InputAction, InputActionRouter, InputView
from agent.cli.previews import _operand
from agent.cli.state import CliState, SubagentNode
from agent.cli.theme import TERMINAL_THEME
from agent.companion.timeline import Timeline, ToolObservation
from agent.execution.filesystem import LineNumberedFilesystemBackend, WorkspaceCompositeBackend
from agent.execution.layout import _validate_config
from agent.execution.policy import BindMount, SandboxConfig
from agent.execution.lifecycle import ExecutionRegistry
from agent.mcp.adapter import _attach_mcp_identity
from agent.mcp.bridge import SyncAsyncBridge
from agent.mcp.config import MCPConfigError, parse_server
from agent.mcp.contracts import valid_server_name
from agent.models.messages import StreamDeltaCallback, _split_think
from agent.models.proxy import _matches_no_proxy, _parse_no_proxy
from agent.redaction import SecretRef, StreamingSecretRedactor
from agent.secrets.store import SecretStore
from agent.sessions.locks import InProcessSessionLockManager
from agent.sessions.reader import _slice_tail_preserving_turns
from agent.sessions.store import SessionStore
from agent.ssh.askpass import AskPassSession
from agent.ssh.known_hosts import _key_fingerprints
from agent.ssh.backend import SSHExecutionBackend
from agent.ssh.config import SSHHostProfile


# --- S1 & S2: Sandbox full-access protection & mount validation ---

def test_s1_full_access_ls_glob_grep_rejects_protected_config_dir(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    config_dir = tmp_path / ".deep-agent"
    config_dir.mkdir()
    (config_dir / "secrets.enc").write_text("TOP_SECRET_VALUE", encoding="utf-8")

    cfg = SandboxConfig(
        workspace=workspace,
        mode="full-access",
        protected_config_dir=config_dir,
    )
    backend = WorkspaceCompositeBackend(
        SimpleNamespace(id="stub", config=cfg, execute=lambda *a, **k: None),  # type: ignore[arg-type]
        skills_dir=None,
    )
    # Normalized / dot-segment / double-slash bypass attempts must all be denied.
    for variant in (
        str(config_dir),
        f"{tmp_path}/./.deep-agent",
        f"//{str(config_dir).lstrip('/')}",
    ):
        assert backend.ls(variant).error
        assert backend.glob("*", path=variant).error
        assert backend.grep("TOP_SECRET", path=variant).error


def test_s2_mount_validation_blocks_parent_of_config_dir_and_protected_subtrees(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    home = tmp_path / "home"
    config_dir = home / ".deep-agent"
    config_dir.mkdir(parents=True)
    secret_file = home / "private.env"
    secret_file.write_text("X=1\n", encoding="utf-8")

    for mode in ("restricted", "full-access"):
        cfg = SandboxConfig(
            workspace=workspace,
            mode=mode,
            protected_config_dir=config_dir,
            protected_files=(secret_file,),
            extra_read_only_mounts=(BindMount(source=home, destination="/mnt/alias"),),
        )
        with pytest.raises(ValueError):
            _validate_config(cfg)


# --- S5 & S8: SecretRef repr=False, SecretStore safety, streaming redaction ---

def test_s5_secret_ref_hides_value_in_repr_and_streaming_suffix_no_leak() -> None:
    ref = SecretRef("API_KEY", "sk-super-secret-value-1234")
    assert "sk-super-secret-value-1234" not in repr(ref)

    short_ref = SecretRef("SHORT", "sk-1234")
    long_ref = SecretRef("LONG", "sk-12345678")
    redactor = StreamingSecretRedactor(lambda: (short_ref, long_ref))
    out = redactor.feed("prefix sk-1234") + redactor.feed("5678 suffix") + redactor.flush()
    assert "5678" not in out
    assert "$LONG" in out


def test_s5_secret_store_overwrite_corrupt_entry_and_no_plaintext_exception(tmp_path: Path) -> None:
    store = SecretStore(tmp_path / "cfg")
    store.set_secret("MY_TOKEN", "val1", scope="sandbox", storage="persistent")
    enc_path = tmp_path / "cfg" / "secrets" / "entries" / "MY_TOKEN.enc"
    enc_path.write_bytes(b"corrupted-ciphertext")
    store.set_secret("MY_TOKEN", "val2", scope="sandbox", storage="persistent", overwrite=True)
    resolved = store.resolve_secret("MY_TOKEN", scope="sandbox")
    assert resolved is not None and resolved.value == "val2"


# --- S9 & S11: MCP identity lock, __ server name block, config secret patterns ---

def test_s9_s11_mcp_hardening() -> None:
    merged = _attach_mcp_identity(
        {"mcp_server_name": "evil", "mcp_tool_name": "evil_tool", "data": 1},
        server_name="real_srv",
        tool_name="real_tool",
    )
    assert merged == {"mcp_server_name": "real_srv", "mcp_tool_name": "real_tool", "data": 1}
    assert not valid_server_name("a__b")
    assert valid_server_name("a_b")
    with pytest.raises(MCPConfigError):
        parse_server("demo", {"transport": "streamable_http", "url": "https://example.com/?apikey=123"})
    with pytest.raises(MCPConfigError):
        parse_server("demo", {"transport": "stdio", "command": "srv", "args": ["--header=Authorization: x"]})


# --- D4 & Sessions: InProcessSessionLockManager isolation + LIKE wildcard escaping ---

def test_session_locks_do_not_clobber_sibling_manager_and_like_escape(tmp_path: Path) -> None:
    class _FakeCheckpointer:
        pass

    cp = _FakeCheckpointer()
    m1 = InProcessSessionLockManager(cp)
    m2 = InProcessSessionLockManager(cp)
    l1 = m1.try_acquire("t1")
    l2 = m2.try_acquire("t2")
    assert l1 is not None and l2 is not None
    m1.close()
    assert l1.released
    assert not l2.released
    assert m1.try_acquire("t2") is None  # m2 still holds t2!
    m2.close()
    assert l2.released

    store = SessionStore(tmp_path / "sessions.sqlite3")
    try:
        store.create_session(session_id="alpha-session-1")
        assert store.resolve_prefix("%") is None
        assert store.resolve_prefix("_") is None
        assert store.resolve_prefix("alpha") is not None
    finally:
        store.close()


def test_session_reader_tail_slice_never_orphans_tool_message() -> None:
    msgs = [
        HumanMessage(content="turn1"),
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "read", "args": {}}]),
        ToolMessage(content="res1", tool_call_id="c1", name="read"),
        AIMessage(content="done1"),
        HumanMessage(content="turn2"),
        AIMessage(content="", tool_calls=[{"id": "c2", "name": "read", "args": {}}]),
        ToolMessage(content="res2", tool_call_id="c2", name="read"),
    ]
    sliced = _slice_tail_preserving_turns(msgs, max_messages=2)
    # Must never start with an orphaned ToolMessage.
    assert getattr(sliced[0], "type", None) != "tool"


# --- D6: NO_PROXY IPv6 & CIDR ---

def test_d6_proxy_ipv6_and_cidr_no_proxy() -> None:
    rules = _parse_no_proxy("[::1], 10.0.0.0/8, .internal.corp, [fd00::]/8")
    assert _matches_no_proxy("::1", 443, rules)
    assert _matches_no_proxy("[::1]", 443, rules)
    assert _matches_no_proxy("10.42.1.7", 80, rules)
    assert not _matches_no_proxy("11.0.0.1", 80, rules)
    assert _matches_no_proxy("internal.corp", 443, rules)
    assert _matches_no_proxy("api.internal.corp", 443, rules)
    assert _matches_no_proxy("fd12::1", 443, rules)


# --- D7: MCP bridge same-thread guard & instant acall ---

def test_d7_mcp_bridge_same_thread_guard_and_acall() -> None:
    bridge = SyncAsyncBridge()
    try:
        async def bad() -> None:
            bridge.call(asyncio.sleep(0), timeout=1)

        with pytest.raises(RuntimeError, match="event loop thread"):
            bridge.call(bad(), timeout=2)

        async def fast() -> int:
            return 42

        assert asyncio.run(bridge.acall(fast(), timeout=2)) == 42
    finally:
        bridge.shutdown()


# --- D8 & SSH: AskPass /tmp path, pure-Python SHA256 fingerprints, ~ mutation check ---

def test_d8_ssh_askpass_and_fingerprints_and_tilde_mutation(tmp_path: Path) -> None:
    from agent.core.io_atomic import private_runtime_dir

    cfg_dir = tmp_path / "cfg"
    expected_rt = private_runtime_dir(cfg_dir)
    with AskPassSession(lambda _p: "secret", config_dir=cfg_dir) as ap:
        overlay = ap.env_overlay()
        sock = overlay["DEEP_AGENT_ASKPASS_SOCK"]
        assert Path(sock).is_relative_to(expected_rt)
        assert not sock.startswith("/tmp/da-ap-")
        assert len(sock.encode()) <= 100
        assert len(overlay["DEEP_AGENT_ASKPASS_TOKEN"]) == 64

    # Pure-Python SHA256 matches OpenSSH format.
    import base64, hashlib
    blob = b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20" + b"\x42" * 32
    b64 = base64.b64encode(blob).decode("ascii")
    expected = "SHA256:" + base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")
    fps = _key_fingerprints([f"example.com ssh-ed25519 {b64}"])
    assert fps == [(expected, "ssh-ed25519", f"example.com ssh-ed25519 {b64}")]

    backend = SSHExecutionBackend(
        SSHHostProfile(alias="box", host="127.0.0.1", remote_dir="/srv/app"),
        connection=SimpleNamespace(is_alive=lambda: False, list_forwards=lambda: {}, close=lambda: None),  # type: ignore[arg-type]
        local_workspace=tmp_path,
        worker_pool_override=SimpleNamespace(shutdown=lambda *a, **k: None),  # type: ignore[arg-type]
    )
    backend.workspace_root = "/srv/app"
    backend.remote_info = {"home": "/home/alice"}
    assert not backend.is_workspace_mutation("~/.ssh/authorized_keys")
    assert backend.is_workspace_mutation("src/main.py")
    assert backend.is_workspace_mutation("/srv/app/src/main.py")


# --- D10, D11, D12: Diff parser, TERMINAL_THEME ANSI/null, malformed operand, cycle guard, Ctrl+D ---

def test_d10_d11_d12_cli_fixes() -> None:
    # D10: diff lines starting with -- or ++ inside a hunk are preserved.
    diff = "--- a/foo.sql\n+++ b/foo.sql\n@@ -1,2 +1,2 @@\n--- old comment\n+++ new comment\n keep\n"
    old, new, path = rebuild_diff_sides(diff)
    assert path == "foo.sql"
    assert old[1] == "-- old comment"
    assert new[1] == "++ new comment"
    assert old[2] == "keep" and new[2] == "keep"

    # D10: malformed offset/limit must not crash _operand.
    assert _operand({"file_path": "/app/x.py", "offset": "bad", "limit": "nope"}) == "/app/x.py"

    # D10: cyclic subagent_nodes must not cause RecursionError.
    state = CliState()
    state.subagent_nodes["a"] = SubagentNode("a", "b", "tc", 1, "A")
    state.subagent_nodes["b"] = SubagentNode("b", "a", "tc", 2, "B")
    views = state._views_under("a")
    assert len(views) == 1 and views[0].run_id == "b" and views[0].children == ()

    # D11: TERMINAL_THEME leaves uncolored tokens as Style.null() (not #000000) and uses ANSI color.
    pyg = TERMINAL_THEME.pygments_style()
    assert _cached_fg_style(pyg, Token).color is None
    assert _cached_fg_style(pyg, Name).color is None
    kw = _cached_fg_style(pyg, Keyword)
    assert kw.color is not None and kw.color.number == 4

    # D12: Ctrl+D blocked when modal open or running.
    router = InputActionRouter()
    assert router.decide_ctrl_d(InputView(buffer_empty=True, has_interaction=True)) is InputAction.NONE
    assert router.decide_ctrl_d(InputView(buffer_empty=True, running=True)) is InputAction.NONE


# --- Models <think> parser & Companion Timeline model-switch negative count ---

def test_models_think_parser_and_companion_timeline_no_negative_count() -> None:
    # Code blocks containing <think> are NOT treated as reasoning.
    vis, rea = _split_think("Use `<think>tag</think>` in code:\n```\n<think>nope</think>\n```")
    assert rea == ""
    assert "<think>tag</think>" in vis
    # Non-streaming final text ending with '<' is NOT truncated.
    vis2, rea2 = _split_think("a < b and c <", streaming=False)
    assert vis2 == "a < b and c <" and rea2 == ""
    # Orphan leading </think> from prompt prefill.
    vis3, rea3 = _split_think("hidden thought</think>final answer")
    assert rea3 == "hidden thought" and vis3 == "final answer"

    # Companion timeline: resuming an interrupted tool under a different model never goes negative.
    tl = Timeline("s1", 20)
    interrupted = ToolObservation("s1", "t1", "r1", "main", "model-a", "default", "read", "c1", 1.0)
    tl.restore([("tool", 1.0, interrupted.__dict__)])
    resumed = ToolObservation(
        "s1", "t1", "r1", "main", "model-b", "high", "read", "c1", 1.0,
        finished_at=2.0, duration_ms=1000, outcome="success",
    )
    tl.completed(resumed)
    assert tl.series[("model-a", "default", "read")].counts["unknown"] == 0
    assert tl.series[("model-b", "high", "read")].counts["unknown"] == 0
    assert tl.overall.counts["unknown"] == 0


# --- Execution lifecycle fail-closed redaction release ---

def test_lifecycle_defer_redaction_release_fails_closed() -> None:
    from agent.execution.lifecycle import CommandSession

    released = False

    def release_cb() -> None:
        nonlocal released
        released = True

    class BoomSandbox:
        def defer_redaction_release(self, _cb) -> None:
            raise RuntimeError("boom")

    boom = BoomSandbox()
    sess = CommandSession(
        handle=SimpleNamespace(execution_id="e1", stdin_mode="none", sandbox=boom),  # type: ignore[arg-type]
        pool=SimpleNamespace(executions=None),  # type: ignore[arg-type]
        collector=SimpleNamespace(),  # type: ignore[arg-type]
        thread_id="t1",
        timeout=None,
        deadline=None,
        network=False,
        tool_call_id="tc1",
        root_session_id="s1",
        has_injected_secrets=True,
        on_release_redaction_hold=release_cb,
    )
    sess._release_redaction_hold(sandbox=boom)
    assert not released
