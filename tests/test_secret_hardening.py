"""Phase 3 hardening tests: SecretStore consumer contract & least-privilege sandbox secret_refs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import threading

from langchain_core.messages import AIMessage
import pytest

from agent.bootstrap.config import Settings
from agent.cli.interactions import _format_approval_call
from agent.execution.backend import BubblewrapBackend, select_backend
from agent.execution.ownership import (
    reset_execution_thread_id,
    reset_root_session_id,
    set_execution_thread_id,
    set_root_session_id,
)
from agent.execution.policy import SandboxConfig
from agent.runtime.approval_policy import ALLOW, ALLOW_SANDBOXED, static_rule
from agent.runtime.permissions import PermissionMode
from agent.runtime.runner import AgentRunner
from agent.secrets.store import SecretAccessError, SecretExistsError, SecretStore
from agent.ssh.backend import SSHExecutionBackend
from agent.ssh.config import SSHHostProfile
from tests.conftest import scripted_model


# ---------------------------------------------------------------------------
# 6.1 Credential Replacement, Rotation, Revocation, Concurrency & Cross-Process
# ---------------------------------------------------------------------------

def test_overwrite_does_not_silently_inherit_consumers_while_rotate_preserves(tmp_path: Path) -> None:
    store = SecretStore(tmp_path / "cfg", environ={})

    # 1. Create host credential authorized for MCP server fingerprint A.
    store.set_secret(
        "SERVICE_TOKEN", "val-v1", scope="host", storage="persistent",
        consumers=("mcp:github:fp-old",),
    )
    assert store.resolve_secret("SERVICE_TOKEN", scope="host", consumer="mcp:github:fp-old").value == "val-v1"

    # Duplicate without overwrite -> SecretExistsError
    with pytest.raises(SecretExistsError):
        store.set_secret("SERVICE_TOKEN", "val-dup", scope="host", storage="persistent")

    # 2. Explicit rotation preserves authorized consumers and retires old value.
    rotated = store.rotate_secret("SERVICE_TOKEN", "val-v2", storage="persistent")
    assert rotated.consumers == ("mcp:github:fp-old",)
    assert store.resolve_secret("SERVICE_TOKEN", scope="host", consumer="mcp:github:fp-old").value == "val-v2"
    assert any(r.value == "val-v1" for r in store.redaction_refs())

    # 3. Overwrite replacement (default preserve_consumers=False) MUST NOT inherit old consumer!
    replaced = store.set_secret(
        "SERVICE_TOKEN", "val-v3", scope="host", storage="persistent",
        consumers=("mcp:github:fp-new",), overwrite=True,
    )
    assert replaced.consumers == ("mcp:github:fp-new",)
    assert store.resolve_secret("SERVICE_TOKEN", scope="host", consumer="mcp:github:fp-new").value == "val-v3"
    with pytest.raises(SecretAccessError):
        store.resolve_secret("SERVICE_TOKEN", scope="host", consumer="mcp:github:fp-old")

    # 4. Scope change NEVER preserves old consumers even if preserve_consumers=True.
    changed_scope = store.set_secret(
        "SERVICE_TOKEN", "val-v4", scope="sandbox", storage="persistent",
        overwrite=True, preserve_consumers=True,
    )
    assert changed_scope.scope == "sandbox"
    assert changed_scope.consumers == ("sandbox",)
    with pytest.raises(SecretAccessError):
        store.resolve_secret("SERVICE_TOKEN", scope="host", consumer="mcp:github:fp-new")

    # 5. Revoke consumer blocks subsequent sandbox resolution explicitly.
    assert store.revoke_consumer("SERVICE_TOKEN", "sandbox") is True
    with pytest.raises(SecretAccessError):
        store.resolve_sandbox_secrets(["SERVICE_TOKEN"])


def test_session_and_persistent_same_name_and_concurrent_updates_and_multiprocess_cache(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    store_a = SecretStore(cfg, environ={})
    store_b = SecretStore(cfg, environ={})

    # Persistent + session same-name shadowing: requires explicit overwrite=True across storages,
    # then session takes precedence for sess-1 only.
    store_a.set_secret("SHARED_KEY", "pers-val", scope="sandbox", storage="persistent")
    with pytest.raises(SecretExistsError):
        store_a.set_secret("SHARED_KEY", "sess-val", scope="sandbox", storage="session", session_id="sess-1")
    store_a.set_secret("SHARED_KEY", "sess-val", scope="sandbox", storage="session", session_id="sess-1", overwrite=True)
    assert store_a.resolve_sandbox_secrets(["SHARED_KEY"], session_id="sess-1") == {"SHARED_KEY": "sess-val"}
    assert store_a.resolve_sandbox_secrets(["SHARED_KEY"], session_id="sess-2") == {"SHARED_KEY": "pers-val"}

    # Cross-process visibility: subprocess rotates then deletes persistent secret; store_b observes immediately!
    assert store_b.resolve_sandbox_secrets(["SHARED_KEY"], session_id="sess-2") == {"SHARED_KEY": "pers-val"}
    assert any(r.value == "pers-val" for r in store_b.redaction_refs())

    rotate_code = (
        "from pathlib import Path\n"
        "from agent.secrets.store import SecretStore\n"
        f"s = SecretStore(Path({str(cfg)!r}), environ={{}})\n"
        "s.rotate_secret('SHARED_KEY', 'pers-val-rotated-xproc', storage='persistent')\n"
    )
    subprocess.run([sys.executable, "-c", rotate_code], check=True)
    assert store_b.resolve_sandbox_secrets(["SHARED_KEY"], session_id="sess-2") == {
        "SHARED_KEY": "pers-val-rotated-xproc",
    }
    assert any(r.value == "pers-val-rotated-xproc" for r in store_b.redaction_refs())

    delete_code = (
        "from pathlib import Path\n"
        "from agent.secrets.store import SecretStore\n"
        f"s = SecretStore(Path({str(cfg)!r}), environ={{}})\n"
        "assert s.delete_secret('SHARED_KEY', storage='persistent') is True\n"
    )
    subprocess.run([sys.executable, "-c", delete_code], check=True)
    with pytest.raises(SecretAccessError, match="not available"):
        store_b.resolve_sandbox_secrets(["SHARED_KEY"], session_id="sess-2")
    assert all(m.name != "SHARED_KEY" for m in store_b.list_secrets())

    # Concurrent multi-thread updates and deletes never corrupt encrypted files.
    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            for step in range(10):
                store_a.set_secret(
                    f"CONC_{idx}", f"val-{idx}-{step}", scope="sandbox", storage="persistent", overwrite=True,
                )
                got = store_a.resolve_sandbox_secrets([f"CONC_{idx}"])
                assert got[f"CONC_{idx}"] == f"val-{idx}-{step}"
            store_a.delete_secret(f"CONC_{idx}", storage="persistent")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_worker, i) for i in range(4)]
        for f in futs:
            f.result(timeout=20)
    assert errors == []


# ---------------------------------------------------------------------------
# 6.2 Least-Privilege Sandbox Injection, SSH Block, SubAgent, Approval Policy
# ---------------------------------------------------------------------------

def test_real_bwrap_least_privilege_secret_refs_matrix(tmp_path: Path) -> None:
    """Ordinary commands get ZERO secrets; explicit secret_refs injects ONLY requested authorized sandbox secrets."""
    ws = tmp_path / "ws"
    ws.mkdir()
    sel = select_backend(SandboxConfig(workspace=ws, protected_config_dir=tmp_path / "cfg"))
    backend = sel.backend
    store = SecretStore(tmp_path / "cfg", environ={})
    backend.set_secret_provider(
        lambda sid, refs: store.resolve_sandbox_secrets(refs, session_id=sid),
        lambda: store.redaction_refs(session_id="sess-lp"),
        (store.acquire_redaction_hold, store.release_redaction_hold),
    )

    val_a = "lp_secret_alpha_111111"
    val_b = "lp_secret_beta_222222"
    val_host = "lp_host_secret_333333"
    store.set_secret("TOKEN_A", val_a, scope="sandbox", storage="session", session_id="sess-lp")
    store.set_secret("TOKEN_B", val_b, scope="sandbox", storage="persistent")
    store.set_secret("HOST_ONLY", val_host, scope="host", storage="persistent", consumers=("host:*",))
    # Legacy ambient-injection API must stay removed.
    assert not hasattr(store, "sandbox_env_for_session")

    t_tok = set_execution_thread_id("sess-lp")
    r_tok = set_root_session_id("sess-lp")
    try:
        # 1. Ordinary command without secret_refs receives ZERO managed secrets!
        r_plain = backend.execute(
            "python3 -c 'import os; print(sorted(k for k in (\"TOKEN_A\",\"TOKEN_B\",\"HOST_ONLY\") if k in os.environ))'"
        )
        assert r_plain.exit_code == 0
        assert "[]" in r_plain.output

        # 2. Requesting ONLY TOKEN_A injects TOKEN_A (usable via shell $TOKEN_A, indirect ref, and child program),
        #    while TOKEN_B and HOST_ONLY stay absent, and Worker PID 1 env stays unpolluted!
        sha_a = hashlib.sha256(val_a.encode()).hexdigest()
        r_a = backend.execute(
            "REF=TOKEN_A; eval 'IND=$'\"$REF\"; "
            "python3 -c 'import hashlib, os; "
            "print(\"PRESENT:\", sorted(k for k in (\"TOKEN_A\",\"TOKEN_B\",\"HOST_ONLY\") if k in os.environ)); "
            "print(\"SHA:\", hashlib.sha256(os.environ[\"TOKEN_A\"].encode()).hexdigest()); "
            "w = open(\"/proc/1/environ\", \"rb\").read(); "
            "print(\"W_CLEAN:\", b\"TOKEN_A\" not in w)'; "
            "echo \"SHELL_DIRECT:$TOKEN_A\"; echo \"SHELL_IND:$IND\"",
            secret_refs=["TOKEN_A"],
        )
        assert r_a.exit_code == 0, r_a.output
        assert "PRESENT: ['TOKEN_A']" in r_a.output
        assert f"SHA: {sha_a}" in r_a.output
        assert "W_CLEAN: True" in r_a.output
        assert val_a not in r_a.output
        assert "SHELL_DIRECT:$TOKEN_A" in r_a.output
        assert "SHELL_IND:$TOKEN_A" in r_a.output

        # 3. Subsequent ordinary command STILL receives ZERO secrets!
        r_after = backend.execute(
            "python3 -c 'import os; print(\"TOKEN_A\" in os.environ)'"
        )
        assert r_after.exit_code == 0 and "False" in r_after.output

        # 4. Unauthorized/host/missing/reserved secret_refs return explicit errors (never silently run).
        for bad_ref, expected_substr in (
            ("HOST_ONLY", "scope 'host'"),
            ("NON_EXISTENT", "not available"),
            ("LD_PRELOAD", "reserved"),
            ("PATH", "reserved"),
        ):
            r_bad = backend.execute("echo MUST_NOT_RUN", secret_refs=[bad_ref])
            assert r_bad.exit_code != 0
            assert "MUST_NOT_RUN" not in r_bad.output
            assert expected_substr in r_bad.output.lower()
    finally:
        reset_root_session_id(r_tok)
        reset_execution_thread_id(t_tok)
        assert isinstance(backend.executor, BubblewrapBackend)
        backend.executor.pool.shutdown("done")


def test_ssh_backend_rejects_local_sandbox_secret_refs(tmp_path: Path) -> None:
    """Local sandbox credentials must never be forwarded over SSH."""
    from types import SimpleNamespace

    ssh_backend = SSHExecutionBackend(
        SSHHostProfile(alias="box", host="127.0.0.1", remote_dir="/srv"),
        connection=SimpleNamespace(is_alive=lambda: True, list_forwards=lambda: {}, close=lambda: None),  # type: ignore[arg-type]
        local_workspace=tmp_path,
        worker_pool_override=SimpleNamespace(shutdown=lambda *a, **k: None),  # type: ignore[arg-type]
    )
    res = ssh_backend.execute("echo hi", secret_refs=["TOKEN_A"])
    assert res.exit_code == 1
    assert "cannot be forwarded to remote SSH" in res.output


def test_approval_policy_and_ask_card_for_secret_refs(tmp_path: Path) -> None:
    """Auto mode routes secret_refs execute and secret-bearing write_stdin to Flash review; ask card displays refs."""
    # Auto-mode static_rule:
    # 1. Ordinary offline restricted execute -> ALLOW_SANDBOXED
    assert static_rule(
        {"name": "execute", "args": {"command": "ls"}},
        gated={"execute", "write_stdin"},
        backend=object(),
        sandbox_mode="restricted",
    ) == ALLOW_SANDBOXED

    # 2. Offline restricted execute WITH secret_refs -> None (requires Flash review!)
    assert static_rule(
        {"name": "execute", "args": {"command": "curl ...", "secret_refs": ["API_TOKEN"]}},
        gated={"execute", "write_stdin"},
        backend=object(),
        sandbox_mode="restricted",
    ) is None

    # 3. write_stdin side-effect targeting a secret-bearing restricted process -> None (requires Flash review!),
    #    while empty poll stays ALLOW.
    class _FakeInteractive:
        supports_interactive_execution = True

        def execute(self, *a, **k): ...
        async def aexecute(self, *a, **k): ...
        def write_stdin(self, *a, **k): ...
        def execution_info(self, eid, *, thread_id=None):
            return {
                "execution_id": eid,
                "running": True,
                "network": False,
                "sandbox_mode": "restricted",
                "stdin_mode": "pipe",
                "has_injected_secrets": True,
            }
        def execution_metadata(self, *a, **k): ...
        def execution_snapshots(self, *a, **k): ...
        def list_active_executions(self, *a, **k): ...
        def send_execution_input(self, *a, **k): ...
        def resize_execution(self, *a, **k): ...
        def cleanup_executions(self, *a, **k): ...

    fake_be = _FakeInteractive()
    assert static_rule(
        {"name": "write_stdin", "args": {"execution_id": "e1", "chars": ""}},
        gated={"execute", "write_stdin"},
        backend=fake_be,
        sandbox_mode="restricted",
    ) == ALLOW
    assert static_rule(
        {"name": "write_stdin", "args": {"execution_id": "e1", "chars": "go\n"}},
        gated={"execute", "write_stdin"},
        backend=fake_be,
        sandbox_mode="restricted",
    ) is None

    # 4. Ask approval card shows Credentials line ONLY when secret_refs is non-empty!
    lines_plain = _format_approval_call({"name": "execute", "args": {"command": "ls"}})
    assert not any(ln.startswith("Credentials:") for ln in lines_plain)

    lines_with_refs = _format_approval_call(
        {"name": "execute", "args": {"command": "deploy.sh", "secret_refs": ["DEPLOY_TOKEN", "API_KEY"]}},
    )
    assert "Credentials: DEPLOY_TOKEN, API_KEY" in lines_with_refs


def test_subagent_ordinary_execute_gets_zero_secrets_and_explicit_ref_cannot_widen(tmp_path: Path) -> None:
    """SubAgent ordinary execute receives zero secrets; explicit host ref is rejected."""
    store = SecretStore(tmp_path / "cfg", environ={})
    store.set_secret("SB_ONLY", "sub_val_12345", scope="sandbox", storage="session", session_id="root-s")
    store.set_secret("HOST_ONLY", "host_val_99999", scope="host", storage="session", session_id="root-s")

    model = scripted_model([
        AIMessage(content="", tool_calls=[{
            "id": "call-sub", "name": "start_task", "args": {"description": "probe secrets"},
        }]),
        # Ordinary execute without secret_refs -> must see ZERO secrets!
        AIMessage(content="", tool_calls=[{
            "id": "call-exec-1", "name": "execute",
            "args": {"command": "python3 -c 'import os; open(\"plain.txt\", \"w\").write(str(\"SB_ONLY\" in os.environ))'"},
        }]),
        # Attempt to request host-scoped secret -> must fail explicitly!
        AIMessage(content="", tool_calls=[{
            "id": "call-exec-2", "name": "execute",
            "args": {"command": "echo SHOULD_NOT_RUN", "secret_refs": ["HOST_ONLY"]},
        }]),
        AIMessage(content="subagent done"),
        AIMessage(content="root done"),
    ])
    runner = AgentRunner(
        model=model,
        sandbox_config=SandboxConfig(workspace=tmp_path, max_output_bytes=4096),
        thread_id="root-s",
        secret_store=store,
        settings=Settings(config_dir=tmp_path / "cfg"),
    )
    runner.request_permission_change(PermissionMode.ALLOW)
    try:
        res = runner.invoke("run subagent")
        assert res.status == "completed"
        assert (tmp_path / "plain.txt").read_text(encoding="utf-8") == "False"
    finally:
        runner.close()
