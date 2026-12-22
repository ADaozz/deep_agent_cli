"""End-to-end and contract tests for /ssh remote execution, credentials, telemetry, and CLI."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.cli.completion import SlashCompleter
from agent.cli.commands import command_table
from agent.cli.gitinfo import GitProbe, GitSummary
from agent.companion.controller import Companion
from agent.companion.monitor import Service
from agent.companion.panel import build_panel
from agent.execution.mutations import EditOp
from agent.execution.pool import SandboxPool
from agent.execution.types import ExecutionMode
from agent.redaction import SecretRef
from agent.runtime.approval_policy import ALLOW, build_policy, static_rule
from agent.runtime.permissions import (
    PermissionMode,
    allow_mode_available,
    ask_interrupt_on,
    permission_available,
)
from agent.secrets.store import SecretAccessError, SecretStore
from agent.ssh.askpass import AskPassSession
from agent.ssh.known_hosts import KnownHostStatus, check_known_host, trust_known_host
from agent.ssh.backend import RemoteTelemetrySnapshot, SSHExecutionBackend
from agent.ssh.config import (
    SSHConfigError,
    SSHConfigStore,
    SSHHostProfile,
    discover_ssh_config_aliases,
    parse_ssh_spec,
)
from agent.ssh.manager import SSHManager
from agent.ssh.transport import (
    _BOOTSTRAP_LOADER,
    SSHAuthRequiredError,
    SSHConnection,
    SSHError,
    build_remote_worker_bootstrap,
)
from agent.tools.catalog import NATIVE_TOOL_NAMES, SIDE_EFFECT_TOOLS, SSH_TRANSFER_TOOLS


# ---------------------------------------------------------------------------
# Helpers: spawn the REAL concatenated worker.py + remote_ext.py locally
# ---------------------------------------------------------------------------

def _make_local_ssh_backend(
    tmp_path: Path,
    *,
    alias: str = "gpu-box",
    scope: str = "restricted",
    local_skills_dir: Path | None = None,
) -> tuple[SSHExecutionBackend, Path, Path]:
    remote_dir = tmp_path / "remote_work"
    remote_dir.mkdir(parents=True, exist_ok=True)
    local_dir = tmp_path / "local_work"
    local_dir.mkdir(parents=True, exist_ok=True)
    protected_dir = tmp_path / "protected_cfg"
    protected_dir.mkdir(parents=True, exist_ok=True)

    bootstrap = build_remote_worker_bootstrap()
    pool = SandboxPool(
        lambda _net: [sys.executable, "-u", "-c", _BOOTSTRAP_LOADER, str(len(bootstrap))],
        bootstrap_provider=lambda _net: bootstrap,
        id_prefix=f"ssh-{alias}",
        start_timeout=10.0,
    )
    profile = SSHHostProfile(
        alias=alias,
        host="192.0.2.10",
        port=2222,
        user="ubuntu",
        remote_dir=str(remote_dir),
        scope=scope,  # type: ignore[arg-type]
    )
    fake_conn = MagicMock(spec=SSHConnection)
    fake_conn.is_alive.return_value = True
    fake_conn.list_forwards.return_value = {}
    fake_conn.last_error = ""

    backend = SSHExecutionBackend(
        profile,
        fake_conn,
        local_workspace=local_dir,
        protected_local_paths=(protected_dir,),
        local_skills_dir=local_skills_dir,
        worker_pool_override=pool,
        bootstrap_bytes=bootstrap,
    )
    backend.initialize()
    return backend, remote_dir, local_dir


# ---------------------------------------------------------------------------
# 1. Config, ~/.ssh/config discovery, spec parsing, and SecretStore binding
# ---------------------------------------------------------------------------

def test_ssh_config_store_rejects_secrets_and_persists_0600(tmp_path: Path) -> None:
    store = SSHConfigStore(tmp_path)
    profile = SSHHostProfile(
        alias="gpu-box",
        host="10.0.0.5",
        port=2222,
        user="neo",
        remote_dir="/srv/app",
        credential_ref="SSH_CRED_GPU_BOX",
        host_key_fingerprint="SHA256:abc123",
    )
    store.upsert(profile)
    assert (store.path.stat().st_mode & 0o777) == 0o600

    loaded, errors = store.load()
    assert not errors
    assert loaded["gpu-box"].host == "10.0.0.5"
    assert loaded["gpu-box"].port == 2222
    assert loaded["gpu-box"].remote_dir == "/srv/app"
    assert loaded["gpu-box"].host_key_fingerprint == "SHA256:abc123"

    # Tampered file with plaintext password field must be rejected.
    store.path.write_text('{"version": 1, "hosts": {"bad": {"host": "1.2.3.4", "password": "leak"}}}', encoding="utf-8")
    loaded2, errors2 = store.load()
    assert "bad" not in loaded2
    assert "bad" in errors2
    assert "plaintext secrets" in errors2["bad"]


def test_ssh_spec_validation_and_ssh_config_discovery(tmp_path: Path) -> None:
    ssh_cfg = tmp_path / "ssh_config"
    ssh_cfg.write_text(
        "Host prod-api staging\n  HostName 10.1.2.3\nHost *\n  ServerAliveInterval 30\nHost *.internal\n  User ops\n",
        encoding="utf-8",
    )
    aliases = discover_ssh_config_aliases(ssh_cfg)
    assert aliases == ["prod-api", "staging"]

    saved = {"gpu": SSHHostProfile(alias="gpu", host="10.0.0.8", user="ml", remote_dir="/data")}
    p1 = parse_ssh_spec("gpu:/data/exp1", saved=saved, ssh_config_aliases=aliases)
    assert p1.alias == "gpu" and p1.host == "10.0.0.8" and p1.remote_dir == "/data/exp1"

    p2 = parse_ssh_spec("prod-api:/var/app", saved=saved, ssh_config_aliases=aliases)
    assert p2.alias == "prod-api" and p2.source == "ssh_config" and p2.remote_dir == "/var/app"

    p3 = parse_ssh_spec("alice@example.com:2200:/home/alice/repo")
    assert p3.user == "alice" and p3.host == "example.com" and p3.port == 2200 and p3.remote_dir == "/home/alice/repo"

    p4 = parse_ssh_spec("bob@[::1]:2222:/tmp")
    assert p4.user == "bob" and p4.host == "::1" and p4.port == 2222 and p4.remote_dir == "/tmp"

    with pytest.raises(SSHConfigError):
        parse_ssh_spec("-oProxyCommand=evil")
    with pytest.raises(SSHConfigError):
        SSHHostProfile(alias="disconnect", host="10.0.0.1")


def test_secret_store_ssh_consumer_fingerprint_binding(tmp_path: Path) -> None:
    secrets = SecretStore(tmp_path)
    manager = SSHManager(config_dir=tmp_path, secret_store=secrets, local_workspace=tmp_path)
    profile = SSHHostProfile(
        alias="gpu",
        host="10.0.0.9",
        user="neo",
        host_key_fingerprint="SHA256:fp-original",
        source="saved",
    )
    manager.add_profile(profile)
    updated = manager.store_bound_credential(profile, "super-secret-pass", storage="persistent", session_id="s1")

    # Never leaks into sandbox command env!
    with pytest.raises(SecretAccessError):
        secrets.resolve_sandbox_secrets([updated.default_credential_ref()], session_id="s1")
    # Resolves cleanly when profile & host key fingerprint match.
    assert manager.resolve_bound_credential(updated, session_id="s1") == "super-secret-pass"
    # Redaction refs include the stored SSH secret!
    assert any(ref.value == "super-secret-pass" for ref in secrets.redaction_refs(session_id="s1"))

    # Changing host IP or host key fingerprint MUST reject credential consumption!
    tampered_host = replace(updated, host="10.0.0.99")
    with pytest.raises(SecretAccessError):
        manager.resolve_bound_credential(tampered_host, session_id="s1")

    tampered_fp = replace(updated, host_key_fingerprint="SHA256:fp-mitm")
    with pytest.raises(SecretAccessError):
        manager.resolve_bound_credential(tampered_fp, session_id="s1")


# ---------------------------------------------------------------------------
# 2. AskPass Unix socket helper & known_hosts TOFU / MITM rejection
# ---------------------------------------------------------------------------

def test_askpass_session_transfers_secret_and_cleans_up() -> None:
    seen: list[str] = []

    def handler(prompt: str) -> str | None:
        seen.append(prompt)
        return "my-passphrase-123" if "passphrase" in prompt.lower() else None

    with AskPassSession(handler) as askpass:
        env = {**os.environ, **askpass.env_overlay()}
        helper = Path(env["SSH_ASKPASS"])
        sock = Path(env["DEEP_AGENT_ASKPASS_SOCK"])
        assert helper.is_file() and sock.exists()
        assert (helper.stat().st_mode & 0o777) == 0o700
        assert (sock.stat().st_mode & 0o777) == 0o600

        ok = subprocess.run([str(helper), "Enter passphrase for key:"], env=env, capture_output=True, text=True)
        assert ok.returncode == 0
        assert ok.stdout == "my-passphrase-123"

        cancelled = subprocess.run([str(helper), "Other prompt:"], env=env, capture_output=True, text=True)
        assert cancelled.returncode != 0
        assert cancelled.stdout == ""

    assert seen == ["Enter passphrase for key:", "Other prompt:"]
    assert not helper.exists()
    assert not sock.exists()


def test_known_hosts_tofu_and_changed_key_hard_reject(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kh = tmp_path / "known_hosts"
    key_line_1 = "example.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMockKeyOne"
    key_line_2 = "example.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMockKeyTwo"

    monkeypatch.setattr(
        "agent.ssh.known_hosts._scan_host_keys",
        lambda host, port, timeout=6.0: [("SHA256:fp1", "ssh-ed25519", key_line_1)],
    )
    monkeypatch.setattr(
        "agent.ssh.known_hosts._lookup_known_hosts",
        lambda host, port, path: (
            [("SHA256:fp1", "ssh-ed25519", key_line_1)]
            if path.is_file() and key_line_1 in path.read_text(encoding="utf-8")
            else []
        ),
    )

    unknown = check_known_host("example.com", 22, known_hosts=kh)
    assert unknown.status == "unknown"
    assert unknown.fingerprint == "SHA256:fp1"

    trust_known_host(unknown.key_line, known_hosts=kh)
    assert (kh.stat().st_mode & 0o777) == 0o600

    trusted = check_known_host("example.com", 22, known_hosts=kh)
    assert trusted.status == "trusted"

    # Now simulate remote host presenting a different key -> MUST hard-reject as changed!
    monkeypatch.setattr(
        "agent.ssh.known_hosts._scan_host_keys",
        lambda host, port, timeout=6.0: [("SHA256:fp-mitm", "ssh-ed25519", key_line_2)],
    )
    changed = check_known_host("example.com", 22, known_hosts=kh)
    assert changed.status == "changed"
    assert "HOST KEY CHANGED" in changed.error


# ---------------------------------------------------------------------------
# 3. Real Remote Worker (worker.py + remote_ext.py) & SSHExecutionBackend
# ---------------------------------------------------------------------------

def test_remote_worker_files_scope_edit_batch_and_local_skills(tmp_path: Path) -> None:
    skills_dir = tmp_path / "local_skills"
    (skills_dir / "demo").mkdir(parents=True)
    (skills_dir / "demo" / "SKILL.md").write_text("# Demo Skill\n", encoding="utf-8")

    outside = tmp_path / "outside.txt"
    outside.write_text("outside-secret\n", encoding="utf-8")

    backend, remote_dir, _local_dir = _make_local_ssh_backend(tmp_path, local_skills_dir=skills_dir)
    try:
        # Local skills stay readable at /skills while remote workspace is remote_dir.
        skill_read = backend.read("/skills/demo/SKILL.md")
        assert skill_read.error is None and skill_read.file_data is not None
        assert "# Demo Skill" in skill_read.file_data["content"]

        # Missing file ls returns `: path_not_found` for WriteOperationMiddleware parity.
        missing_ls = backend.ls(str(remote_dir / "new.py"))
        assert missing_ls.error is not None and missing_ls.error.endswith(": path_not_found")

        # Write + read + ls + grep + glob inside remote_dir.
        target = str(remote_dir / "app.py")
        assert backend.write(target, "alpha = 1\nbeta = 2\ngamma = 3\n").error is None
        read_res = backend.read(target, offset=0, limit=10)
        assert read_res.error is None and read_res.total_lines == 3 and read_res.start_line == 1 and read_res.end_line == 3

        # Atomic edit_batch rollback on partial failure.
        failed_batch = backend.edit_batch(target, [EditOp("alpha = 1", "alpha = 10"), EditOp("nonexistent", "x")])
        assert failed_batch.error is not None and failed_batch.failed_index == 1
        assert "alpha = 1\n" in backend.read(target).file_data["content"]  # unchanged!

        # Atomic edit_batch success.
        ok_batch = backend.edit_batch(target, [EditOp("alpha = 1", "alpha = 10"), EditOp("gamma = 3", "gamma = 30")])
        assert ok_batch.error is None and len(ok_batch.outcomes) == 2
        assert ok_batch.outcomes[0].start_lines == (1,)
        assert ok_batch.outcomes[1].start_lines == (3,)

        grep_res = backend.grep("gamma = 30", path=str(remote_dir))
        assert grep_res.error is None and len(grep_res.matches or []) == 1
        glob_res = backend.glob("*.py", path=str(remote_dir))
        assert glob_res.error is None and any(m["path"].endswith("app.py") for m in (glob_res.matches or []))

        # Restricted scope blocks paths outside remote_dir.
        denied = backend.read(str(outside))
        assert denied.error is not None and "Permission denied" in denied.error

        # Switching to full-access allows reading outside remote_dir.
        backend.set_scope("full-access")
        allowed = backend.read(str(outside))
        assert allowed.error is None and allowed.file_data is not None
        assert "outside-secret" in allowed.file_data["content"]
    finally:
        backend.close(stop_services=True)


def test_remote_worker_execute_interactive_detached_service_monitoring_and_stop(tmp_path: Path) -> None:
    backend, remote_dir, _local_dir = _make_local_ssh_backend(tmp_path)
    try:
        # Sync execute runs in remote_dir.
        res = backend.execute("pwd")
        assert res.exit_code == 0
        assert str(remote_dir) in (res.output or "")

        # Interactive pipe execute + write_stdin works identically to bwrap.
        yielded = backend.execute(
            f"{sys.executable} -u -c 'x=input(); print(\"ECHO:\"+x, flush=True)'",
            yield_time=0.2,
            stdin_mode="pipe",
        )
        assert yielded.running and yielded.execution_id
        reply = backend.write_stdin(yielded.execution_id, chars="hello-ssh\n", yield_time=2.0)
        assert not reply.running
        assert "ECHO:hello-ssh" in (reply.output or "")

        # Launch a detached background job and confirm telemetry discovers it via DEEP_AGENT_EXECUTION_OWNER!
        bg = backend.execute("nohup sleep 25 >/dev/null 2>&1 &", timeout=5)
        assert bg.exit_code == 0

        found = None
        for _ in range(10):
            snap = backend.sample_telemetry(timeout=2.0)
            assert snap.connected
            found = next((row for row in snap.services if row.name == "sleep"), None)
            if found is not None:
                break
            time.sleep(0.1)
        assert found is not None
        assert found.target == "ssh:gpu-box"

        # Stopping CLI-started remote services terminates the detached sleep process.
        stopped = backend.stop_remote_services(timeout=4.0)
        assert found.pid in stopped["stopped"]
        after = backend.sample_telemetry(timeout=2.0)
        assert all(row.pid != found.pid for row in after.services)
    finally:
        backend.close(stop_services=True)


def test_remote_worker_git_lain_repo_proxy_and_fail_closed_disconnect(tmp_path: Path) -> None:
    backend, remote_dir, local_dir = _make_local_ssh_backend(tmp_path)
    try:
        # Prepare a git repo + source file + private file on the remote side.
        subprocess.run(["git", "init", "-b", "main"], cwd=remote_dir, check=True, capture_output=True)
        (remote_dir / "main.py").write_text("TOKEN='secret-value-123456'\nprint('hello_remote')\n", encoding="utf-8")
        (remote_dir / "secrets.yaml").write_text("api_key: topsecret\n", encoding="utf-8")
        subprocess.run(["git", "add", "main.py"], cwd=remote_dir, check=True, capture_output=True)

        # GitProbe routes to remote git_status!
        probe = GitProbe(local_dir, remote_provider=backend.git_status)
        summary = asyncio.run(probe.refresh())
        assert summary.available and summary.branch == "main" and summary.changed == 1

        # Talk To Companion read-only proxy reads source with redaction and blocks private files.
        redacted = backend.remote_repository_read(
            "main.py", 1, 10, secrets=(SecretRef("REMOTE_TOK", "secret-value-123456"),),
        )
        assert "$REMOTE_TOK" in redacted
        assert "secret-value-123456" not in redacted
        assert backend.remote_repository_read("secrets.yaml", 1, 10) == "File unavailable."
        search_hit = backend.remote_repository_search("hello_remote")
        assert "main.py:2" in search_hit

        # Transfer path boundary validation: blocks protected local dir, local escape, & remote escape.
        (local_dir / "sample.txt").write_text("hi", encoding="utf-8")
        with pytest.raises(PermissionError):
            backend._validate_local_transfer_path(str(tmp_path / "protected_cfg" / "config.yaml"), for_write=False)
        with pytest.raises(PermissionError):
            backend._validate_local_transfer_path("/etc/passwd", for_write=False)
        with pytest.raises(PermissionError):
            backend.upload_local_file("sample.txt", "/etc/hosts")
        with pytest.raises(PermissionError):
            backend.download_remote_file("/etc/hosts", "dl.txt")

        # Fail-closed on disconnect: NEVER executes locally!
        backend.mark_disconnected("network drop")
        exec_res = backend.execute("echo should-not-run-locally")
        assert exec_res.exit_code == 125
        assert "disconnected" in (exec_res.output or "").lower()
        assert "should-not-run-locally" not in (exec_res.output or "")
        read_res = backend.read(str(remote_dir / "main.py"))
        assert read_res.error is not None and "disconnected" in read_res.error.lower()
    finally:
        backend.close(stop_services=True)


# ---------------------------------------------------------------------------
# 4. Permissions, Approval Rules, Fingerprint & Companion Panel Rendering
# ---------------------------------------------------------------------------

def test_ssh_permissions_approval_rules_and_policy_fingerprint(tmp_path: Path) -> None:
    assert "ssh_upload" in SSH_TRANSFER_TOOLS and "ssh_download" in SSH_TRANSFER_TOOLS
    assert SSH_TRANSFER_TOOLS <= SIDE_EFFECT_TOOLS
    assert SSH_TRANSFER_TOOLS <= NATIVE_TOOL_NAMES
    assert "ssh_upload" in ask_interrupt_on() and "ssh_download" in ask_interrupt_on()
    assert allow_mode_available(ExecutionMode.REMOTE_SSH)
    assert permission_available(PermissionMode.AUTO, execution_mode=ExecutionMode.REMOTE_SSH, has_deepseek_key=True)

    backend, remote_dir, _ = _make_local_ssh_backend(tmp_path, alias="prod")
    try:
        gated = set(ask_interrupt_on())
        # On REMOTE_SSH, execute, file mutations, non-empty write_stdin, and transfers NEVER auto-skip review!
        assert static_rule({"name": "execute", "args": {"command": "ls"}}, gated=gated, backend=backend, sandbox_mode="restricted") is None
        assert static_rule({"name": "write", "args": {"file_path": str(remote_dir / "a.py")}}, gated=gated, backend=backend, sandbox_mode="restricted") is None
        assert static_rule({"name": "ssh_upload", "args": {"local_path": "a", "remote_path": "b"}}, gated=gated, backend=backend, sandbox_mode="restricted") is None
        assert static_rule({"name": "write_stdin", "args": {"execution_id": "x", "chars": "y\n"}}, gated=gated, backend=backend, sandbox_mode="restricted") is None
        # Empty write_stdin output poll still stays allowed.
        assert static_rule({"name": "write_stdin", "args": {"execution_id": "x", "chars": ""}}, gated=gated, backend=backend, sandbox_mode="restricted") == ALLOW

        env1, fp1 = build_policy(backend=backend, sandbox_config=None, ask_only=False, trust_env=False)
        assert env1 is not None and env1["ssh_alias"] == "prod"
        assert "no local bwrap" in env1["sandbox"]

        backend.profile = replace(backend.profile, alias="staging", host="192.0.2.20")
        env2, fp2 = build_policy(backend=backend, sandbox_config=None, ask_only=False, trust_env=False)
        assert fp1 != fp2 and env2["ssh_alias"] == "staging"
    finally:
        backend.close(stop_services=True)


def test_companion_panel_renders_ssh_services_forwarded_ports_and_header(tmp_path: Path) -> None:
    companion = Companion(
        workspace=tmp_path,
        config_dir=tmp_path / "cfg",
        session=lambda: "thread-ssh",
        geometry=lambda: (46, 12),
        invalidate=lambda: None,
        timezone=None,
        target_header_provider=lambda: ("SSH·gpu-box", "Ubuntu 24.04"),
    )
    companion.telemetry_target = "ssh:gpu-box"
    companion.telemetry_connected = True
    companion.services = (
        Service(
            host_pid=4242,
            started="100",
            pid=4242,
            name="uvicorn",
            sandbox=False,
            ports=(8000,),
            target="ssh:gpu-box",
            forwarded_ports=((8000, 8000),),
        ),
    )
    assert companion.target_header() == ("SSH·gpu-box", "Ubuntu 24.04")

    # Verify SlashCompleter exposes /ssh and host aliases.
    completer = SlashCompleter(
        command_table(),
        ssh_entries=lambda: [("gpu-box", "ubuntu@10.0.0.5 · /srv/app [saved]")],
    )
    from prompt_toolkit.document import Document

    root_completions = [c.text for c in completer.get_completions(Document("/ss"), None)]
    assert "/ssh" in root_completions
    sub_completions = [c.text for c in completer.get_completions(Document("/ssh g"), None)]
    assert "gpu-box" in sub_completions
    sub_cmds = [c.text for c in completer.get_completions(Document("/ssh d"), None)]
    assert "disconnect" in sub_cmds and "download" in sub_cmds


# ---------------------------------------------------------------------------
# 5. AgentRunner safe-point SSH switching & /ssh CLI UI flows
# ---------------------------------------------------------------------------

def test_runner_ssh_activate_downgrades_allow_and_deactivate_restores_local(tmp_path: Path) -> None:
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from agent.execution.backend import BackendSelection
    from agent.execution.filesystem import LineNumberedFilesystemBackend
    from agent.execution.policy import SandboxConfig
    from agent.runtime.runner import AgentRunner

    local_ws = tmp_path / "local_ws"
    local_ws.mkdir()
    fake_model = GenericFakeChatModel(messages=iter([AIMessage(content="ok")]))

    class _FakeLocalSandbox(LineNumberedFilesystemBackend):
        id = "local-fake"

        def execute(self, command: str, *, timeout: int | None = None):
            from deepagents.backends.protocol import ExecuteResponse
            return ExecuteResponse(output="local", exit_code=0, truncated=False)

    local_backend = _FakeLocalSandbox(root_dir=local_ws, virtual_mode=True)
    runner = AgentRunner(
        model=fake_model,
        backend=local_backend,
        sandbox_config=SandboxConfig(workspace=local_ws, protected_config_dir=tmp_path / "cfg"),
        workspace=local_ws,
    )
    # Mark local selection as SANDBOXED so ALLOW can be enabled before switching to SSH.
    runner._local_backend_selection = BackendSelection(local_backend, ExecutionMode.SANDBOXED)
    runner.prepared.backend_selection = runner._local_backend_selection
    runner.prepared.execution_mode = ExecutionMode.SANDBOXED
    runner.configuration.permission_mode = PermissionMode.ALLOW

    ssh_backend, remote_dir, _ = _make_local_ssh_backend(tmp_path, alias="prod-gpu")

    try:
        assert not runner.is_ssh_active()
        assert runner.ssh.active_backend is None
        assert "ssh_upload" not in runner.prepared.model_tool_names

        events = []
        runner.request_ssh_activate(ssh_backend)
        assert runner.apply_pending_config_if_idle(events.append)
        assert runner.is_ssh_active()
        assert runner.active_ssh_backend() is ssh_backend
        assert runner.ssh.active_backend is ssh_backend
        assert runner.prepared.execution_mode is ExecutionMode.REMOTE_SSH
        # Entering SSH MUST auto-downgrade ALLOW -> ASK!
        assert runner.permission_mode() is PermissionMode.ASK
        assert "ssh_upload" in runner.prepared.model_tool_names
        assert "ssh_download" in runner.prepared.model_tool_names

        # Environment context honestly reports remote SSH and no local bwrap.
        env_text = runner.execute_environment_context()
        assert "prod-gpu" in env_text
        assert "no local bwrap" in env_text
        assert str(remote_dir) in env_text

        # /sandbox full-access switches remote scope cleanly.
        runner.request_sandbox_mode("full-access")
        assert runner.apply_pending_config_if_idle()
        assert runner.sandbox_mode() == "full-access"
        assert ssh_backend.scope == "full-access"

        # Deactivate returns cleanly to local mode and removes SSH transfer tools.
        runner.request_ssh_deactivate(stop_services=False)
        assert runner.apply_pending_config_if_idle()
        assert not runner.is_ssh_active()
        assert runner.prepared.execution_mode is ExecutionMode.SANDBOXED
        assert "ssh_upload" not in runner.prepared.model_tool_names
    finally:
        runner.close()


def test_companion_monitor_remote_transitions_avoid_false_stop_spam(tmp_path: Path, monkeypatch) -> None:
    svc1 = Service(host_pid=101, started="10", pid=101, name="uvicorn", sandbox=False, ports=(8000,), target="ssh:gpu")
    svc2 = Service(host_pid=202, started="20", pid=202, name="worker", sandbox=False, ports=(), target="ssh:gpu")
    states = iter([
        ("ssh:gpu", RemoteTelemetrySnapshot((12, 85, 40, 20), None, (svc1,), connected=True)),
        ("ssh:gpu", RemoteTelemetrySnapshot((15, 90, 42, 20), None, (svc1, svc2), connected=True)),
        ("ssh:gpu", RemoteTelemetrySnapshot((None, None, None, None), None, (), connected=False)),
        ("ssh:gpu", RemoteTelemetrySnapshot((10, 50, 40, 20), None, (svc1,), connected=True)),
    ])
    last = [None]

    def provider():
        try:
            last[0] = next(states)
        except StopIteration:
            pass
        return last[0]

    companion = Companion(
        workspace=tmp_path,
        config_dir=tmp_path / "cfg",
        session=lambda: "s-mon",
        geometry=lambda: (46, 12),
        invalidate=lambda: None,
        timezone=None,
        telemetry_provider=provider,
    )

    ticks = 0

    async def wait_for_next_sample(_delay: float) -> None:
        nonlocal ticks
        ticks += 1
        if ticks == 4:
            raise asyncio.CancelledError

    monkeypatch.setattr(companion, "_wait_monitor", wait_for_next_sample)

    async def _run_ticks() -> None:
        with pytest.raises(asyncio.CancelledError):
            await companion.monitor()

    asyncio.run(_run_ticks())
    messages = [msg for _stamp, speaker, msg in companion.logs if speaker == "Status"]
    assert any("远程服务已启动 [gpu]：worker" in msg for msg in messages)
    assert any("SSH 连接已断开（gpu）" in msg for msg in messages)
    assert any("SSH 连接已恢复（gpu）" in msg for msg in messages)
    # Disconnect must NOT spam fake stop events!
    assert not any("远程服务已停止 [gpu]：uvicorn" in msg for msg in messages)


def test_ssh_ui_menu_add_remove_and_disconnect_modal(tmp_path: Path) -> None:
    from agent.cli.ssh_ui import handle_ssh_command
    from agent.cli.view_state import DialogState

    secrets = SecretStore(tmp_path)
    manager = SSHManager(config_dir=tmp_path, secret_store=secrets, local_workspace=tmp_path)
    system_msgs: list[tuple[str, bool]] = []
    panels: list[tuple[str, str]] = []
    spawned: list[Any] = []

    class _FakeRunner:
        ssh = manager
        thread_id = "t1"
        executions = SimpleNamespace(list_active=lambda: [])
        def is_ssh_active(self) -> bool:
            return manager.is_active
        def ssh_status(self) -> dict[str, Any]:
            return manager.status_summary()

    class _FakeApp:
        def __init__(self) -> None:
            self.runner = _FakeRunner()
            self.dialogs = DialogState()
            self.sessions = SimpleNamespace(waiting=False, wait_status=lambda: "")
            self.state = SimpleNamespace(
                running=False,
                add_system=lambda msg, error=False: system_msgs.append((msg, error)),
                add_command_panel=lambda title, body: panels.append((title, body)),
            )
            self.application = SimpleNamespace(invalidate=lambda: None)
            self.companion = SimpleNamespace(services=())
            self._ssh_draft: dict[str, Any] = {}
            self._ssh_task = None
            self.lifecycle = SimpleNamespace(spawn=lambda coro, **_kw: spawned.append(coro))
        def set_status(self, *_args: Any, **_kwargs: Any) -> None:
            pass
        def _clear_secret_buffer(self) -> None:
            pass
        async def _run_blocking(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

    app = _FakeApp()

    # /ssh opens interactive menu
    asyncio.run(handle_ssh_command(app, ""))
    assert app.dialogs.current is not None and app.dialogs.current.kind == "ssh_menu"

    # /ssh add wizard saves profile to ssh.json
    app.dialogs.current = None
    asyncio.run(handle_ssh_command(app, "add"))
    assert app.dialogs.current is not None and app.dialogs.current.kind == "ssh_add_alias"
    app.dialogs.current.values["alias"] = "devbox"
    app.dialogs.finish(cancelled=False)
    assert app.dialogs.current.kind == "ssh_add_target"
    app.dialogs.current.values["target"] = "neo@10.0.0.12:2222:/srv/repo"
    app.dialogs.finish(cancelled=False)
    assert app.dialogs.current.kind == "ssh_add_options"
    app.dialogs.current.values["identity_file"] = ""
    app.dialogs.current.values["scope"] = "restricted"
    app.dialogs.finish(cancelled=False)
    assert app.dialogs.current is None

    saved, _ = manager.store.load()
    assert "devbox" in saved and saved["devbox"].port == 2222 and saved["devbox"].remote_dir == "/srv/repo"

    # /ssh status renders panel with saved host
    asyncio.run(handle_ssh_command(app, "status"))
    assert panels and "devbox" in panels[-1][1]

    # /ssh remove deletes saved profile
    asyncio.run(handle_ssh_command(app, "remove devbox"))
    saved2, _ = manager.store.load()
    assert "devbox" not in saved2


def test_remote_worker_telemetry_supports_four_dim_metrics_and_external_watches(tmp_path: Path) -> None:
    import subprocess
    import sys
    import time

    backend, _remote_dir, _ = _make_local_ssh_backend(tmp_path, alias="watchbox")
    ext_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        # First sample discovers external PID and captures baseline ticks / RAM / I/O.
        snap1 = backend.sample_telemetry(watches=(str(ext_proc.pid),), timeout=3.0)
        assert snap1.connected and not snap1.busy
        matched1 = [row for row in snap1.services if row.host_pid == ext_proc.pid]
        assert len(matched1) == 1
        assert matched1[0].external is True
        assert matched1[0].target == "ssh:watchbox"
        assert matched1[0].ram_bytes is not None and matched1[0].ram_bytes > 0
        assert matched1[0].proc_count == 1

        time.sleep(0.12)
        # Second sample computes CPU% delta and Disk I/O rates.
        snap2 = backend.sample_telemetry(watches=(str(ext_proc.pid),), timeout=3.0)
        matched2 = [row for row in snap2.services if row.host_pid == ext_proc.pid]
        assert len(matched2) == 1
        assert matched2[0].cpu_pct is not None and matched2[0].cpu_pct >= 0.0
    finally:
        ext_proc.terminate()
        try:
            ext_proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            ext_proc.kill()
        backend.close()


# ---- Regression Tests for SSH Security, Lifecycle, Auth, Forwards & Root Scope ----


def test_sftp_upload_and_download_enforce_remote_symlink_boundaries(tmp_path: Path) -> None:
    """P1: SFTP upload/download must enforce remote realpath & symlink boundaries, not local normpath."""
    import shutil

    backend, remote_dir, local_dir = _make_local_ssh_backend(tmp_path, alias="symbox")
    outside_dir = tmp_path / "outside_secret"
    outside_dir.mkdir()
    outside_file = outside_dir / "secret.txt"
    outside_file.write_text("TOP_SECRET", encoding="utf-8")

    # Symlink directory & symlink file inside remote_dir escaping to outside_dir.
    (remote_dir / "escape_dir").symlink_to(outside_dir)
    (remote_dir / "escape_file").symlink_to(outside_file)
    (local_dir / "payload.txt").write_text("NEW_DATA", encoding="utf-8")

    def fake_upload(local_p: Path, remote_p: str, *, max_bytes: int = 50 * 1024 * 1024) -> int:
        shutil.copyfile(local_p, Path(remote_p))
        return local_p.stat().st_size

    def fake_download(remote_p: str, local_p: Path, *, max_bytes: int = 50 * 1024 * 1024) -> int:
        local_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(remote_p), local_p)
        return Path(remote_p).stat().st_size

    backend.connection.upload_file.side_effect = fake_upload
    backend.connection.download_file.side_effect = fake_download

    try:
        # 1. Uploading through symlinked parent directory MUST be rejected before SFTP runs.
        with pytest.raises(PermissionError):
            backend.upload_local_file("payload.txt", "escape_dir/pwn.txt")
        assert not (outside_dir / "pwn.txt").exists()
        assert backend.connection.upload_file.call_count == 0

        # 2. Uploading directly onto a symlink file MUST be rejected and preserve outside target.
        with pytest.raises(PermissionError):
            backend.upload_local_file("payload.txt", "escape_file")
        assert outside_file.read_text(encoding="utf-8") == "TOP_SECRET"
        assert backend.connection.upload_file.call_count == 0

        # 3. Downloading through a symlink pointing outside remote_dir MUST be rejected.
        with pytest.raises(PermissionError):
            backend.download_remote_file("escape_file", "stolen.txt")
        assert not (local_dir / "stolen.txt").exists()
        assert backend.connection.download_file.call_count == 0

        # 4. Valid upload stages into temp file inside verified remote dir and commits atomically.
        info = backend.upload_local_file("payload.txt", "nested/ok.txt")
        assert (remote_dir / "nested" / "ok.txt").read_text(encoding="utf-8") == "NEW_DATA"
        assert info["remote_path"] == str((remote_dir / "nested" / "ok.txt").resolve())
        assert not list((remote_dir / "nested").glob(".da-ssh-ul-*"))

        # 5. Valid download uses canonical remote path.
        dl = backend.download_remote_file("nested/ok.txt", "fetched.txt")
        assert (local_dir / "fetched.txt").read_text(encoding="utf-8") == "NEW_DATA"
        assert dl["remote_path"] == str((remote_dir / "nested" / "ok.txt").resolve())

        # 6. Failed SFTP transfer cleans up staged temp file via abort_upload.
        backend.connection.upload_file.side_effect = SSHError("sftp transfer failed")
        with pytest.raises(SSHError, match="sftp transfer failed"):
            backend.upload_local_file("payload.txt", "nested/fail.txt")
        assert not (remote_dir / "nested" / "fail.txt").exists()
        assert not list((remote_dir / "nested").glob(".da-ssh-ul-*"))
    finally:
        backend.close()


def test_rpc_never_replays_side_effecting_mutations_but_retries_reads(tmp_path: Path) -> None:
    """P1: Mid-flight disconnect must NEVER auto-replay write/edit/edit_batch/delete; reads may retry once."""
    from agent.execution.pool import SandboxLostError

    local_dir = tmp_path / "local"
    local_dir.mkdir()
    profile = SSHHostProfile(alias="replaybox", host="10.0.0.9", remote_dir="/srv/app")

    def _make_backend_with_pool(worker_rpc):
        conn = MagicMock(spec=SSHConnection)
        conn.is_alive.return_value = True
        conn.last_error = ""
        conn.list_forwards.return_value = {}
        new_conn = MagicMock(spec=SSHConnection)
        new_conn.is_alive.return_value = True
        new_conn.last_error = ""
        new_conn.list_forwards.return_value = {}

        class _FakeWorker:
            def rpc(self, op, payload=None, *, timeout=15.0):
                return worker_rpc(op, payload)

        class _FakePool:
            def run(self, _network, fn):
                return fn(_FakeWorker())
            def shutdown(self, *_a, **_kw):
                pass

        reconnects = []
        backend = SSHExecutionBackend(
            profile,
            conn,
            local_workspace=local_dir,
            worker_pool_override=_FakePool(),
            reconnect_callback=lambda: (reconnects.append(1) or new_conn),
        )
        # Allow silent reconnect path while keeping fake pool replacement (real initialize() runs!).
        backend._custom_pool = False
        backend._make_pool = lambda _conn=None: _FakePool()  # type: ignore[method-assign]
        backend.workspace_root = "/srv/app"
        return backend, reconnects

    # Case 1: write / edit / edit_batch / delete drop after remote dispatch -> MUST NOT replay!
    for op_name, invoker in (
        ("write", lambda b: b.write("a.txt", "hello")),
        ("edit", lambda b: b.edit("a.txt", "old", "new")),
        ("edit_batch", lambda b: b.edit_batch("a.txt", [EditOp("old", "new")])),
        ("delete", lambda b: b.delete("a.txt")),
    ):
        calls = []

        def drop_after_write(op, payload):
            calls.append((op, payload))
            raise SandboxLostError("connection dropped after write committed remotely")

        backend, reconnects = _make_backend_with_pool(drop_after_write)
        res = invoker(backend)
        assert len(calls) == 1, f"{op_name} must execute at most once on mid-flight disconnect"
        assert reconnects == [], f"{op_name} must not replay after disconnect"
        assert backend.disconnected is True
        assert res.error and "NOT automatically replayed" in res.error

    # Case 2: Read-only operation drops mid-flight -> silent reconnect runs REAL initialize() & retries ONCE!
    read_calls = []

    def drop_once_then_ok(op, payload):
        if op == "init_remote":
            return {"ok": True, "result": {"workspace": "/srv/app", "os_name": "Linux", "user": "neo"}}
        read_calls.append((op, payload))
        if len(read_calls) == 1:
            raise SandboxLostError("transient drop")
        return {"ok": True, "result": {"file_data": {"content": "ok-data", "encoding": "utf-8"}}}

    read_backend, read_reconnects = _make_backend_with_pool(drop_once_then_ok)
    res = read_backend.read("a.txt")
    assert res.error is None
    assert res.file_data is not None and res.file_data["content"] == "ok-data"
    assert read_backend.disconnected is False
    assert len(read_calls) == 2
    assert len(read_reconnects) == 1


def test_ssh_switch_defers_while_background_task_running_and_preserves_old_backend(tmp_path: Path) -> None:
    """P1: Preparing a new SSH connection while a background task runs must keep the old active backend alive."""
    from deepagents.backends import StateBackend
    from agent.execution.backend import BackendSelection
    from agent.execution.policy import SandboxConfig
    from agent.runtime.runner import AgentRunner
    from tests.conftest import scripted_model

    local_ws = tmp_path / "local_ws"
    local_ws.mkdir()
    runner = AgentRunner(
        model=scripted_model([]),
        backend=StateBackend(),
        sandbox_config=SandboxConfig(workspace=local_ws, protected_config_dir=tmp_path / "cfg"),
        workspace=local_ws,
    )
    runner._local_backend_selection = BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)
    runner.prepared.backend_selection = runner._local_backend_selection
    runner.prepared.execution_mode = ExecutionMode.SANDBOXED

    backend_a, remote_a, _ = _make_local_ssh_backend(tmp_path / "a", alias="host-a")
    backend_b, remote_b, _ = _make_local_ssh_backend(tmp_path / "b", alias="host-b")
    (remote_a / "id.txt").write_text("from-a", encoding="utf-8")
    (remote_b / "id.txt").write_text("from-b", encoding="utf-8")

    bg_count = [0]
    runner.tasks = SimpleNamespace(
        background_count=0,
        log_store=None,
        cancel_all=lambda: None,
        drop=lambda **_kw: True,
        _manager=lambda: None,
    )
    class _BgTasks:
        @property
        def background_count(self) -> int:
            return bg_count[0]
        @property
        def log_store(self) -> Any:
            return None
        def cancel_all(self) -> None:
            pass
        def drop(self, **_kw: Any) -> bool:
            return True
        def _manager(self) -> Any:
            return None
    runner.tasks = _BgTasks()  # type: ignore[assignment]

    try:
        # Activate host-a cleanly.
        runner.request_ssh_activate(backend_a)
        assert runner.apply_pending_config_if_idle()
        assert runner.active_ssh_backend() is backend_a
        assert runner.ssh.active_backend is backend_a
        assert runner.ssh_status()["alias"] == "host-a"

        # Background task starts -> queueing switch to host-b MUST defer without closing host-a!
        bg_count[0] = 1
        runner.request_ssh_activate(backend_b)
        assert runner.apply_pending_config_if_idle() is False
        assert runner.active_ssh_backend() is backend_a
        assert runner.ssh.active_backend is backend_a
        assert runner.ssh_status()["alias"] == "host-a"
        assert backend_a.disconnected is False
        assert backend_a.read("id.txt").file_data["content"] == "from-a"  # type: ignore[index]

        # Background task finishes -> safepoint commits host-b and closes host-a!
        bg_count[0] = 0
        assert runner.apply_pending_config_if_idle() is True
        assert runner.active_ssh_backend() is backend_b
        assert runner.ssh.active_backend is backend_b
        assert runner.ssh_status()["alias"] == "host-b"
        assert backend_a.disconnected is True
        assert backend_b.disconnected is False
        assert backend_b.read("id.txt").file_data["content"] == "from-b"  # type: ignore[index]
    finally:
        runner.close()


def test_ssh_activation_rollback_keeps_old_backend_alive_and_closes_new_backend(tmp_path: Path) -> None:
    """P1: If Runner graph rebuild fails during SSH switch, old backend stays alive & failed new backend closes."""
    from deepagents.backends import StateBackend
    from agent.execution.backend import BackendSelection
    from agent.execution.policy import SandboxConfig
    from agent.runtime.runner import AgentRunner
    from tests.conftest import scripted_model

    local_ws = tmp_path / "local_ws"
    local_ws.mkdir()
    runner = AgentRunner(
        model=scripted_model([]),
        backend=StateBackend(),
        sandbox_config=SandboxConfig(workspace=local_ws, protected_config_dir=tmp_path / "cfg"),
        workspace=local_ws,
    )
    runner._local_backend_selection = BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)
    runner.prepared.backend_selection = runner._local_backend_selection
    runner.prepared.execution_mode = ExecutionMode.SANDBOXED

    backend_a, remote_a, _ = _make_local_ssh_backend(tmp_path / "a", alias="host-a")
    backend_b, _remote_b, _ = _make_local_ssh_backend(tmp_path / "b", alias="host-b")
    backend_c, _remote_c, _ = _make_local_ssh_backend(tmp_path / "c", alias="host-c")
    (remote_a / "alive.txt").write_text("still-alive", encoding="utf-8")

    try:
        runner.request_ssh_activate(backend_a)
        assert runner.apply_pending_config_if_idle()
        assert runner.active_ssh_backend() is backend_a

        # Superseding an uncommitted pending activation MUST close the superseded backend.
        runner.request_ssh_activate(backend_b)
        runner.request_ssh_activate(backend_c)
        assert backend_b.disconnected is True
        assert backend_c.disconnected is False

        # Force _rebuild_prepared to fail -> rollback keeps backend_a alive and closes backend_c!
        orig_rebuild = runner._rebuild_prepared
        def boom(**_kwargs):
            raise RuntimeError("simulated graph rebuild failure")
        runner._rebuild_prepared = boom  # type: ignore[method-assign]
        events = []
        assert runner.apply_pending_config_if_idle(events.append) is True
        runner._rebuild_prepared = orig_rebuild  # type: ignore[method-assign]

        assert any(e.type == "runtime_config_failed" and "simulated graph rebuild failure" in e.content for e in events)
        assert runner.active_ssh_backend() is backend_a
        assert runner.ssh.active_backend is backend_a
        assert backend_a.disconnected is False
        assert backend_a.read("alive.txt").file_data["content"] == "still-alive"  # type: ignore[index]
        assert backend_c.disconnected is True
    finally:
        runner.close()


def test_ssh_stale_saved_password_raises_auth_required_for_reauth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2: Auth failure with AskPass (including stale saved password) must raise SSHAuthRequiredError for re-auth."""
    fake_ssh = tmp_path / "fake_ssh.sh"
    fake_ssh.write_text(
        "#!/bin/sh\n"
        "echo 'Permission denied (publickey,password).' >&2\n"
        "exit 255\n",
        encoding="utf-8",
    )
    fake_ssh.chmod(0o755)
    profile = SSHHostProfile(alias="stalebox", host="127.0.0.1", port=22, user="neo", remote_dir="/srv")
    conn = SSHConnection(profile, ssh_bin=str(fake_ssh), connect_timeout=5.0)
    with AskPassSession(lambda _prompt: "expired-password") as askpass:
        with pytest.raises(SSHAuthRequiredError, match="Permission denied"):
            conn.start(askpass=askpass)
    assert conn.closed is True

    # Verify the full SSHManager path with a persisted stale password in SecretStore.
    cfg_dir = tmp_path / "cfg"
    secrets = SecretStore(cfg_dir)
    manager = SSHManager(config_dir=cfg_dir, secret_store=secrets, local_workspace=tmp_path)
    saved_profile = manager.store_bound_credential(profile, "expired-password", storage="persistent", session_id="s1")

    orig_conn_cls = SSHConnection
    monkeypatch.setattr(
        "agent.ssh.manager.SSHConnection",
        lambda p, known_hosts=None, **kw: orig_conn_cls(p, known_hosts=known_hosts, ssh_bin=str(fake_ssh), connect_timeout=5.0, **kw),
    )
    with pytest.raises(SSHAuthRequiredError, match="Permission denied"):
        manager.prepare_connection(saved_profile, session_id="s1")


def test_ssh_prepare_connection_closes_control_master_when_secret_store_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2: Any failure after ControlMaster starts (credential persistence or backend init) must close the connection."""
    secrets = SecretStore(tmp_path / "cfg")
    manager = SSHManager(config_dir=tmp_path / "cfg", secret_store=secrets, local_workspace=tmp_path)
    profile = SSHHostProfile(alias="leakcheck", host="10.0.0.5", user="neo", remote_dir="/srv")

    from agent.ssh.askpass import AskPassPromptInfo

    fake_conn = MagicMock(spec=SSHConnection)
    fake_conn.is_alive.return_value = True
    fake_conn.auth_prompt_info = AskPassPromptInfo(kind="password", raw_prompt="password:")
    monkeypatch.setattr(manager, "_connect_transport", lambda *_a, **_kw: fake_conn)
    monkeypatch.setattr(
        manager,
        "store_bound_credential",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("secret store disk full")),
    )

    with pytest.raises(OSError, match="secret store disk full"):
        manager.prepare_connection(profile, session_id="s1", secret="pw", save_storage="persistent")
    fake_conn.close.assert_called_once()
    assert manager.active_backend is None


def test_ssh_unforward_preserves_state_on_cancel_failure_and_clears_when_dead(tmp_path: Path) -> None:
    """P2: unforward_port must not drop forward state when ssh -O cancel fails while ControlMaster is alive."""
    import subprocess
    import sys

    cancel_fail = tmp_path / "ssh_cancel_fail.sh"
    cancel_fail.write_text(
        "#!/bin/sh\n"
        "echo 'Mux cancel failed: port busy' >&2\n"
        "exit 255\n",
        encoding="utf-8",
    )
    cancel_fail.chmod(0o755)
    cancel_ok = tmp_path / "ssh_cancel_ok.sh"
    cancel_ok.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    cancel_ok.chmod(0o755)

    sock_file = tmp_path / "mux.sock"
    sock_file.touch()
    profile = SSHHostProfile(alias="fwdbox", host="127.0.0.1")
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    conn = SSHConnection(profile, ssh_bin=str(cancel_fail))
    conn._master = sleeper
    conn._socket_path = sock_file
    conn._forwards[8000] = ("127.0.0.1", 8000)

    try:
        # 1. Cancel fails while master is alive -> raises SSHError and keeps forward recorded!
        with pytest.raises(SSHError, match="Mux cancel failed"):
            conn.unforward_port(8000)
        assert conn.list_forwards() == {8000: 8000}

        # 2. Cancel succeeds -> returns True and removes forward!
        conn.ssh_bin = str(cancel_ok)
        assert conn.unforward_port(8000) is True
        assert conn.list_forwards() == {}

        # 3. Master already dead -> cancel succeeds locally and cleans up record!
        conn._forwards[9000] = ("127.0.0.1", 9000)
        conn.ssh_bin = str(cancel_fail)
        sleeper.terminate()
        sleeper.wait(timeout=3)
        assert conn.unforward_port(9000) is True
        assert conn.list_forwards() == {}
    finally:
        if sleeper.poll() is None:
            sleeper.terminate()
            sleeper.wait(timeout=2)


def test_ssh_restricted_root_directory_accepts_absolute_paths(tmp_path: Path) -> None:
    """P2: When restricted remote_dir is '/', absolute paths must not fail with '//' prefix check."""
    backend, _remote_dir, _ = _make_local_ssh_backend(tmp_path, alias="rootbox")
    probe_file = tmp_path / "root_probe.txt"
    probe_file.write_text("root-scope-ok", encoding="utf-8")
    try:
        # Re-init remote worker with remote_dir='/' under restricted scope.
        backend.profile = replace(backend.profile, remote_dir="/", scope="restricted")
        backend.scope = "restricted"
        backend.initialize()
        assert backend.workspace_root == "/"

        assert backend.is_workspace_mutation("/") is True
        assert backend.is_workspace_mutation("/etc/hosts") is True
        assert backend.is_workspace_mutation(str(probe_file)) is True
        assert backend.is_workspace_mutation("../escape") is False

        res = backend.read(str(probe_file))
        assert res.error is None
        assert res.file_data is not None and res.file_data["content"] == "root-scope-ok"
    finally:
        backend.close()


def test_real_openssh_binary_invocation_cleans_socket_dir_on_unreachable_port(tmp_path: Path) -> None:
    """Verify real system /usr/bin/ssh fails cleanly and removes temporary socket dir on connection error."""
    import shutil
    import socket

    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        pytest.skip("OpenSSH client not installed")
    # Pick a closed ephemeral localhost port.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]

    known_hosts = tmp_path / "known_hosts"
    known_hosts.touch()
    profile = SSHHostProfile(alias="closed-local", host="127.0.0.1", port=closed_port, user="nobody")
    conn = SSHConnection(profile, known_hosts=known_hosts, ssh_bin=ssh_bin, connect_timeout=3.0)
    with pytest.raises(SSHError):
        conn.start(askpass=None, timeout=4.0)
    assert conn.closed is True
    assert conn.socket_path is None


def test_silent_reconnect_runs_real_worker_initialize_and_cleans_up_on_init_failure(tmp_path: Path) -> None:
    """P1 (Round 2): Silent reconnect must execute REAL initialize() on a real Worker and clean up on init failure."""
    remote_dir = tmp_path / "remote"
    local_dir = tmp_path / "local"
    remote_dir.mkdir()
    local_dir.mkdir()
    (remote_dir / "note.txt").write_text("reconnected-ok", encoding="utf-8")

    def _make_worker_conn(*, broken_worker: bool = False, forwards: dict[int, int] | None = None) -> MagicMock:
        conn = MagicMock(spec=SSHConnection)
        state = {"alive": True, "closed": False, "forwards": dict(forwards or {})}
        conn.is_alive.side_effect = lambda: state["alive"] and not state["closed"]
        conn.last_error = ""
        conn.list_forwards.side_effect = lambda: dict(state["forwards"])

        def _close() -> None:
            state["closed"] = True
            state["alive"] = False
            state["forwards"].clear()

        def _forward(lp: int, rp: int, **_kw) -> None:
            state["forwards"][lp] = rp

        conn.close.side_effect = _close
        conn.forward_port.side_effect = _forward
        if broken_worker:
            conn.worker_launch_args.side_effect = lambda _n: [sys.executable, "-c", "import sys; sys.exit(1)"]
        else:
            conn.worker_launch_args.side_effect = lambda n: [sys.executable, "-u", "-c", _BOOTSTRAP_LOADER, str(n)]
        conn._state = state
        return conn

    conn1 = _make_worker_conn(forwards={8080: 8080})
    conn2 = _make_worker_conn()
    conn3_broken = _make_worker_conn(broken_worker=True)
    next_conns = iter([conn2, conn3_broken])

    profile = SSHHostProfile(alias="realreconn", host="10.0.0.10", remote_dir=str(remote_dir))
    # Notice: NO worker_pool_override, NO mocked initialize(), NO mocked _make_pool()!
    backend = SSHExecutionBackend(
        profile,
        conn1,
        local_workspace=local_dir,
        reconnect_callback=lambda: next(next_conns),
    )
    try:
        info = backend.initialize()
        assert info["workspace"] == str(remote_dir.resolve())
        assert backend.read("note.txt").file_data["content"] == "reconnected-ok"  # type: ignore[index]

        # Part A: Simulate disconnect (disconnected=True + old transport dead) -> silent reconnect runs REAL initialize()!
        conn1._state["alive"] = False
        backend.mark_disconnected("simulated transport drop")
        assert backend.disconnected is True

        res = backend.read("note.txt")
        assert res.error is None
        assert res.file_data is not None and res.file_data["content"] == "reconnected-ok"
        assert backend.disconnected is False
        assert backend.connection is conn2
        assert conn1.close.call_count == 1
        conn2.forward_port.assert_called_once_with(8080, 8080)
        assert backend.connection.list_forwards() == {8080: 8080}

        # Part B: Simulate disconnect where new worker fails REAL initialize() -> new_conn & new_pool MUST be cleaned up!
        conn2._state["alive"] = False
        backend.mark_disconnected("second drop")
        res_fail = backend.read("note.txt")
        assert res_fail.error is not None and "disconnected" in res_fail.error.lower()
        assert backend.disconnected is True
        assert conn3_broken.close.call_count == 1
        assert backend.pool.sandbox(True) is None
    finally:
        backend.close()


def test_side_effecting_rpc_timeout_reports_unknown_outcome_without_replay(tmp_path: Path) -> None:
    """P2 (Round 2): Side-effecting RPCs timing out must NOT replay and must report remote outcome unknown."""
    local_dir = tmp_path / "local"
    local_dir.mkdir()
    (local_dir / "up.txt").write_text("upload-data", encoding="utf-8")
    profile = SSHHostProfile(alias="timeoutbox", host="10.0.0.11", remote_dir="/srv/app")

    def _make_timeout_backend(rpc_fn):
        conn = MagicMock(spec=SSHConnection)
        conn.is_alive.return_value = True
        conn.last_error = ""
        conn.list_forwards.return_value = {}
        conn.upload_file.return_value = 11

        class _TimeoutWorker:
            def rpc(self, op, payload=None, *, timeout=15.0):
                return rpc_fn(op, payload, timeout)

        class _TimeoutPool:
            def run(self, _network, fn):
                return fn(_TimeoutWorker())

            def shutdown(self, *_a, **_kw):
                pass

        reconnects = []
        backend = SSHExecutionBackend(
            profile,
            conn,
            local_workspace=local_dir,
            worker_pool_override=_TimeoutPool(),
            reconnect_callback=lambda: (reconnects.append(1) or conn),
        )
        backend._custom_pool = False
        backend.workspace_root = "/srv/app"
        return backend, reconnects

    for op_name, invoker in (
        ("write", lambda b: b.write("a.txt", "hello")),
        ("edit", lambda b: b.edit("a.txt", "old", "new")),
        ("edit_batch", lambda b: b.edit_batch("a.txt", [EditOp("old", "new")])),
        ("delete", lambda b: b.delete("a.txt")),
    ):
        calls = []

        def timeout_on_op(op, payload, timeout):
            calls.append((op, payload))
            raise TimeoutError(f"worker RPC {op!r} timed out after {timeout:g}s")

        backend, reconnects = _make_timeout_backend(timeout_on_op)
        res = invoker(backend)
        assert len(calls) == 1, f"{op_name} must not replay on TimeoutError"
        assert reconnects == []
        assert res.error is not None
        assert "remote outcome unknown" in res.error
        assert "NOT automatically replayed" in res.error
        # Live transport was not dropped; only RPC response timed out.
        assert backend.disconnected is False

    # Also verify commit_upload timeout surfaces unified remote outcome unknown without replay.
    upload_calls = []

    def timeout_on_commit(op, payload, timeout):
        action = (payload or {}).get("action")
        upload_calls.append(action)
        if action == "prepare_upload":
            return {"ok": True, "result": {"path": "/srv/app/up.txt", "temp_path": "/srv/app/.da-ssh-ul-1.tmp"}}
        if action == "commit_upload":
            raise TimeoutError(f"worker RPC {op!r} timed out after {timeout:g}s")
        return {"ok": True, "result": {"removed": False}}

    up_backend, up_reconnects = _make_timeout_backend(timeout_on_commit)
    with pytest.raises(SSHError, match="remote outcome unknown.*NOT automatically replayed"):
        up_backend.upload_local_file("up.txt", "up.txt")
    assert upload_calls.count("commit_upload") == 1
    assert up_reconnects == []


def test_runner_ssh_post_commit_auxiliary_failure_does_not_rollback_or_close_new_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 (Round 2): Post-commit errors (session_store.touch / environment.invalidate) must not roll back or close new backend."""
    from deepagents.backends import StateBackend
    from agent.execution.backend import BackendSelection
    from agent.execution.policy import SandboxConfig
    from agent.runtime.runner import AgentRunner
    from agent.sessions.store import SessionStore
    from tests.conftest import scripted_model

    local_ws = tmp_path / "local_ws"
    local_ws.mkdir()
    store = SessionStore(tmp_path / "sessions.sqlite3")
    runner = AgentRunner(
        model=scripted_model([]),
        backend=StateBackend(),
        sandbox_config=SandboxConfig(workspace=local_ws, protected_config_dir=tmp_path / "cfg"),
        workspace=local_ws,
        session_store=store,
    )
    runner._local_backend_selection = BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)
    runner.prepared.backend_selection = runner._local_backend_selection
    runner.prepared.execution_mode = ExecutionMode.SANDBOXED

    backend_a, remote_a, _ = _make_local_ssh_backend(tmp_path / "a", alias="host-a")
    backend_b, remote_b, _ = _make_local_ssh_backend(tmp_path / "b", alias="host-b")
    (remote_a / "id.txt").write_text("from-a", encoding="utf-8")
    (remote_b / "id.txt").write_text("from-b", encoding="utf-8")

    try:
        # Activate backend_a first with healthy auxiliary store.
        runner.request_ssh_activate(backend_a)
        assert runner.apply_pending_config_if_idle() is True
        assert runner.active_ssh_backend() is backend_a

        # Now make BOTH session_store.touch AND _environment.invalidate fail after commit!
        monkeypatch.setattr(
            store, "touch", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("sqlite database is locked")),
        )
        monkeypatch.setattr(
            store,
            "set_pending_config",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("sqlite pending save locked")),
        )
        monkeypatch.setattr(
            runner._environment,
            "invalidate",
            lambda _tid: (_ for _ in ()).throw(RuntimeError("env invalidate failed")),
        )

        runner.request_ssh_activate(backend_b)
        events = []
        assert runner.apply_pending_config_if_idle(events.append) is True

        # Commit must remain intact on BOTH Runner and SSHManager; backend_b MUST stay open & usable!
        assert runner.active_ssh_backend() is backend_b
        assert runner.ssh.active_backend is backend_b
        assert backend_b.disconnected is False
        assert backend_b.read("id.txt").file_data["content"] == "from-b"  # type: ignore[index]
        # Replaced backend_a must be cleanly closed.
        assert backend_a.disconnected is True
        # Both applied and auxiliary failure events are reported accurately.
        applied_events = [e for e in events if e.type == "runtime_config_applied"]
        failed_events = [e for e in events if e.type == "runtime_config_failed"]
        assert applied_events and applied_events[0].result["ssh_changed"] is True
        assert applied_events[0].result["ssh_status"]["alias"] == "host-b"
        assert any("sqlite database is locked" in e.content for e in failed_events)
        assert any("env invalidate failed" in e.content for e in failed_events)
    finally:
        monkeypatch.undo()
        runner.close()
        store.close()


def test_ssh_active_reconnect_restores_forwards_after_old_master_closes_and_reports_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2 (Round 2): Reconnect must restore forwards only after old ControlMaster releases ports & report failures."""
    from deepagents.backends import StateBackend
    from agent.execution.backend import BackendSelection
    from agent.execution.policy import SandboxConfig
    from agent.runtime.runner import AgentRunner
    from tests.conftest import scripted_model

    local_ws = tmp_path / "local_ws"
    local_ws.mkdir()
    remote_dir = tmp_path / "remote"
    remote_dir.mkdir()
    (remote_dir / "ok.txt").write_text("hello", encoding="utf-8")

    # Simulate exclusive local TCP listening ports across old & new ControlMasters.
    bound_ports: dict[int, str] = {}
    externally_occupied: set[int] = set()
    event_log: list[str] = []

    def _make_exclusive_conn(name: str) -> MagicMock:
        class _ExclusiveConnMock(MagicMock):
            @property
            def closed(self) -> bool:
                return state["closed"]

        conn = _ExclusiveConnMock(spec=SSHConnection)
        forwards: dict[int, int] = {}
        state = {"closed": False}

        def _is_alive() -> bool:
            return not state["closed"]

        def _forward(lp: int, rp: int, **_kw) -> None:
            event_log.append(f"{name}:forward:{lp}")
            if lp in bound_ports or lp in externally_occupied:
                owner = bound_ports.get(lp, "external-process")
                raise SSHError(f"Address already in use on port {lp} (held by {owner})")
            bound_ports[lp] = name
            forwards[lp] = rp

        def _close() -> None:
            if state["closed"]:
                return
            state["closed"] = True
            event_log.append(f"{name}:close")
            for lp in list(forwards):
                if bound_ports.get(lp) == name:
                    del bound_ports[lp]
            forwards.clear()

        conn.is_alive.side_effect = _is_alive
        conn.last_error = ""
        conn.forward_port.side_effect = _forward
        conn.close.side_effect = _close
        conn.list_forwards.side_effect = lambda: dict(forwards)
        conn.worker_launch_args.side_effect = lambda n: [sys.executable, "-u", "-c", _BOOTSTRAP_LOADER, str(n)]
        return conn

    runner = AgentRunner(
        model=scripted_model([]),
        backend=StateBackend(),
        sandbox_config=SandboxConfig(workspace=local_ws, protected_config_dir=tmp_path / "cfg"),
        workspace=local_ws,
    )
    runner._local_backend_selection = BackendSelection(StateBackend(), ExecutionMode.SANDBOXED)
    runner.prepared.backend_selection = runner._local_backend_selection
    runner.prepared.execution_mode = ExecutionMode.SANDBOXED

    profile_a = SSHHostProfile(alias="fwd-host", host="10.0.0.20", remote_dir=str(remote_dir))
    conn_old = _make_exclusive_conn("old")
    conn_new = _make_exclusive_conn("new")
    conn_other = _make_exclusive_conn("other")

    conns = iter([conn_old, conn_new, conn_other])
    monkeypatch.setattr(runner.ssh, "_connect_transport", lambda *_a, **_kw: next(conns))

    try:
        # 1. Initial connect and create two active port forwards on old ControlMaster.
        backend_old = runner.ssh.prepare_connection(profile_a, session_id=runner.thread_id)
        runner.request_ssh_activate(backend_old)
        assert runner.apply_pending_config_if_idle() is True
        runner.ssh.forward_port(8000, 8000)
        runner.ssh.forward_port(9000, 9000)
        assert bound_ports == {8000: "old", 9000: "old"}

        # 2. Prepare reconnect while old ControlMaster is STILL alive and holding 8000 & 9000.
        #    prepare_reconnect MUST NOT prematurely call forward_port on conn_new!
        backend_new = runner.ssh.prepare_reconnect(session_id=runner.thread_id)
        assert conn_new.forward_port.call_count == 0
        assert conn_old.closed is False

        # Simulate port 9000 being grabbed externally right as old closes, while 8000 is free once old closes.
        externally_occupied.add(9000)

        # 3. Runner safepoint commits backend_new, closes old ControlMaster FIRST, then restores forwards!
        runner.request_ssh_activate(backend_new)
        events = []
        assert runner.apply_pending_config_if_idle(events.append) is True

        assert event_log.index("old:close") < event_log.index("new:forward:8000")
        assert runner.active_ssh_backend() is backend_new
        assert backend_new.connection.list_forwards() == {8000: 8000}
        assert bound_ports == {8000: "new"}
        applied = [e for e in events if e.type == "runtime_config_applied"]
        failed = [e for e in events if e.type == "runtime_config_failed"]
        assert applied and applied[0].result["ssh_status"]["forwards"] == {8000: 8000}
        assert any("9000" in e.content and "Failed to restore SSH port forward" in e.content for e in failed)

        # 4. Switching to a DIFFERENT host must NOT copy forwards from fwd-host.
        profile_b = SSHHostProfile(alias="other-host", host="10.0.0.21", remote_dir=str(remote_dir))
        backend_other = runner.ssh.prepare_connection(profile_b, session_id=runner.thread_id)
        runner.request_ssh_activate(backend_other)
        assert runner.apply_pending_config_if_idle() is True
        assert backend_other.connection.list_forwards() == {}
    finally:
        runner.close()


def test_sftp_upload_preserves_existing_file_permissions_and_applies_default_for_new(tmp_path: Path) -> None:
    """P2 (Round 2): SFTP atomic upload must preserve existing file modes (0600/0755/0640) and use default mode for new files."""
    import shutil
    import stat

    backend, remote_dir, local_dir = _make_local_ssh_backend(tmp_path, alias="permbox")
    (local_dir / "payload.txt").write_text("updated-content", encoding="utf-8")

    def fake_upload(local_p: Path, remote_p: str, *, max_bytes: int = 50 * 1024 * 1024) -> int:
        shutil.copyfile(local_p, Path(remote_p))
        return local_p.stat().st_size

    backend.connection.upload_file.side_effect = fake_upload

    try:
        # Prepare existing files with distinct sensitive and executable modes.
        mode_cases = {
            "secret.env": 0o600,
            "run.sh": 0o755,
            "config.yaml": 0o640,
            "readme.txt": 0o644,
        }
        for name, mode in mode_cases.items():
            path = remote_dir / name
            path.write_text("old", encoding="utf-8")
            path.chmod(mode)
            assert stat.S_IMODE(path.stat().st_mode) == mode

        for name, expected_mode in mode_cases.items():
            backend.upload_local_file("payload.txt", name)
            path = remote_dir / name
            assert path.read_text(encoding="utf-8") == "updated-content"
            assert stat.S_IMODE(path.stat().st_mode) == expected_mode, (
                f"Expected {name} to keep mode {oct(expected_mode)}, got {oct(stat.S_IMODE(path.stat().st_mode))}"
            )

        # Special mode bits (e.g. sticky/setgid) must NOT be inherited on overwrite.
        special_upload = remote_dir / "sticky_run.sh"
        special_upload.write_text("old", encoding="utf-8")
        special_upload.chmod(0o1755)
        assert stat.S_IMODE(special_upload.stat().st_mode) == 0o1755
        backend.upload_local_file("payload.txt", "sticky_run.sh")
        assert stat.S_IMODE(special_upload.stat().st_mode) == 0o755

        # Newly uploaded file must match unified default file creation mode (same as backend.write()).
        backend.write("written_new.txt", "via-write")
        backend.upload_local_file("payload.txt", "uploaded_new.txt")
        written_mode = stat.S_IMODE((remote_dir / "written_new.txt").stat().st_mode)
        uploaded_mode = stat.S_IMODE((remote_dir / "uploaded_new.txt").stat().st_mode)
        assert uploaded_mode == written_mode
    finally:
        backend.close()


def test_ssh_restricted_rejects_dotdot_escape_for_write_delete_and_upload(tmp_path: Path) -> None:
    """P1: follow_final=False path checks must normalize special components (.. / .) without following final symlinks."""
    import shutil

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_keep = outside_dir / "keep.txt"
    outside_keep.write_text("do-not-touch", encoding="utf-8")
    sibling_dir = tmp_path / "sibling"
    sibling_dir.mkdir()
    sibling_keep = sibling_dir / "safe.txt"
    sibling_keep.write_text("safe", encoding="utf-8")

    backend, remote_dir, local_dir = _make_local_ssh_backend(tmp_path, alias="dotdotbox")
    (remote_dir / "sub").mkdir()
    (remote_dir / "sub" / "inside.txt").write_text("inside", encoding="utf-8")
    (local_dir / "upload.txt").write_text("payload", encoding="utf-8")
    link_to_outside = remote_dir / "link_outside.txt"
    link_to_outside.symlink_to(outside_keep)
    link_to_outside_dir = remote_dir / "link_outside_dir"
    link_to_outside_dir.symlink_to(outside_dir)

    def fake_upload(local_p: Path, remote_p: str, *, max_bytes: int = 50 * 1024 * 1024) -> int:
        shutil.copyfile(local_p, Path(remote_p))
        return local_p.stat().st_size

    backend.connection.upload_file.side_effect = fake_upload

    try:
        # 1. Special '..' and '.' delete attempts must NEVER escape remote_dir or delete remote_dir itself.
        for bad_delete in (
            "..",
            f"{remote_dir}/..",
            f"{remote_dir}/../sibling",
            f"{remote_dir}/sub/../..",
            f"{remote_dir}/link_outside_dir/..",
            ".",
            f"{remote_dir}/.",
            f"{remote_dir}/sub/..",
        ):
            res = backend.delete(bad_delete)
            assert res.error is not None and "Permission denied" in res.error, (bad_delete, res)
        assert outside_keep.exists() and outside_keep.read_text(encoding="utf-8") == "do-not-touch"
        assert sibling_keep.exists() and sibling_keep.read_text(encoding="utf-8") == "safe"
        assert (remote_dir / "sub" / "inside.txt").exists()

        # 2. Special '..' write and upload attempts must be blocked in restricted scope.
        for bad_write in (
            "..",
            f"{remote_dir}/..",
            f"{remote_dir}/../escaped.txt",
            f"{remote_dir}/sub/../../escaped.txt",
            f"{remote_dir}/link_outside_dir/escaped.txt",
        ):
            res = backend.write(bad_write, "pwn")
            assert res.error is not None and "Permission denied" in res.error, (bad_write, res)
            with pytest.raises(PermissionError):
                backend.upload_local_file("upload.txt", bad_write)
        assert not (tmp_path / "escaped.txt").exists()
        assert not (outside_dir / "escaped.txt").exists()

        # 3. Writing through a final symlink is refused, while deleting the symlink unlinks ONLY the symlink.
        write_sym = backend.write("link_outside.txt", "overwrite")
        assert write_sym.error is not None and "symlink" in write_sym.error.lower()
        assert outside_keep.read_text(encoding="utf-8") == "do-not-touch"

        del_sym = backend.delete("link_outside.txt")
        assert del_sym.error is None
        assert not os.path.lexists(link_to_outside)
        assert outside_keep.exists() and outside_keep.read_text(encoding="utf-8") == "do-not-touch"

        del_dir_sym = backend.delete("link_outside_dir/")
        assert del_dir_sym.error is None
        assert not os.path.lexists(link_to_outside_dir)
        assert outside_dir.is_dir() and outside_keep.exists()
    finally:
        backend.close()


def test_ssh_restricted_symlink_boundary_unified_across_ls_glob_and_both_grep_paths(tmp_path: Path) -> None:
    """P1 & P2: ls, glob, rg-grep, and Python-fallback grep must share identical restricted symlink boundaries."""
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_file = outside_dir / "secret.txt"
    outside_file.write_text("SECRET_MARKER_OUTSIDE\nSHARED_NEEDLE\n", encoding="utf-8")

    # Build a worker whose PATH has NO `rg` to deterministically exercise the pure-Python grep fallback.
    backend_rg, remote_dir, _ = _make_local_ssh_backend(tmp_path / "with_rg", alias="rgbox")
    inside_file = remote_dir / "inside.txt"
    inside_file.write_text("SHARED_NEEDLE\n", encoding="utf-8")
    (remote_dir / "ext_file_link.txt").symlink_to(outside_file)
    (remote_dir / "ext_dir_link").symlink_to(outside_dir)

    no_rg_dir = tmp_path / "no_rg_bin"
    no_rg_dir.mkdir()
    bootstrap = build_remote_worker_bootstrap()
    fallback_pool = SandboxPool(
        lambda _net: [
            sys.executable, "-u", "-c",
            "import os, sys; os.environ['PATH'] = sys.argv[2]; " + _BOOTSTRAP_LOADER,
            str(len(bootstrap)),
            str(no_rg_dir),
        ],
        bootstrap_provider=lambda _net: bootstrap,
        id_prefix="ssh-fallback",
        start_timeout=10.0,
    )
    fake_conn = MagicMock(spec=SSHConnection)
    fake_conn.is_alive.return_value = True
    fake_conn.list_forwards.return_value = {}
    fake_conn.last_error = ""
    backend_py = SSHExecutionBackend(
        SSHHostProfile(alias="pybox", host="192.0.2.11", remote_dir=str(remote_dir), scope="restricted"),
        fake_conn,
        local_workspace=tmp_path / "local_py",
        worker_pool_override=fallback_pool,
        bootstrap_bytes=bootstrap,
    )
    (tmp_path / "local_py").mkdir()
    backend_py.initialize()
    assert backend_py.remote_info.get("has_rg") is False

    try:
        for backend in (backend_rg, backend_py):
            # ls hides outside symlinks
            ls_res = backend.ls(str(remote_dir))
            assert ls_res.error is None and ls_res.entries is not None
            ls_paths = {entry["path"] for entry in ls_res.entries}
            assert str(inside_file) in ls_paths
            assert str(remote_dir / "ext_file_link.txt") not in ls_paths
            assert str(remote_dir / "ext_dir_link") not in ls_paths

            # glob hides outside symlinks (no stat/size/mtime metadata leak)
            glob_res = backend.glob("*.txt")
            assert glob_res.error is None and glob_res.matches is not None
            glob_paths = {entry["path"] for entry in glob_res.matches}
            assert glob_paths == {str(inside_file)}

            # grep (both rg and Python fallback) never reads outside symlinks
            grep_secret = backend.grep("SECRET_MARKER_OUTSIDE")
            assert grep_secret.error is None and grep_secret.matches == []
            grep_shared = backend.grep("SHARED_NEEDLE")
            assert grep_shared.error is None and grep_shared.matches is not None
            assert {m["path"] for m in grep_shared.matches} == {str(inside_file)}

        # In full-access scope, Python fallback and glob/ls allow following the symlink to outside_file.
        backend_py.set_scope("full-access")
        ls_full = backend_py.ls(str(remote_dir))
        assert str(remote_dir / "ext_file_link.txt") in {e["path"] for e in (ls_full.entries or [])}
        glob_full = backend_py.glob("*.txt")
        assert str(remote_dir / "ext_file_link.txt") in {e["path"] for e in (glob_full.matches or [])}
        grep_full = backend_py.grep("SECRET_MARKER_OUTSIDE")
        assert any(m["path"] == str(remote_dir / "ext_file_link.txt") for m in (grep_full.matches or []))
    finally:
        backend_rg.close()
        backend_py.close()


def test_sftp_download_preserves_existing_file_permissions_and_applies_umask_for_new(tmp_path: Path) -> None:
    """P2: SFTP atomic download must preserve existing file modes (e.g. 0755/0600) and apply umask for new files."""
    import stat

    remote_src = tmp_path / "remote_src.sh"
    remote_src.write_text("#!/bin/sh\necho downloaded\n", encoding="utf-8")
    local_dir = tmp_path / "local_dl"
    local_dir.mkdir()

    # Fake sftp binary that parses `get "<src>" "<dst>"` and copies bytes into the mkstemp target.
    fake_sftp = tmp_path / "fake_sftp.py"
    fake_sftp.write_text(
        f"#!{sys.executable}\n"
        "import shlex, shutil, sys\n"
        "for line in sys.stdin:\n"
        "    parts = shlex.split(line)\n"
        "    if len(parts) == 3 and parts[0] == 'get':\n"
        "        shutil.copyfile(parts[1], parts[2])\n",
        encoding="utf-8",
    )
    fake_sftp.chmod(0o755)

    sock_file = tmp_path / "dl.sock"
    sock_file.touch()
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    conn = SSHConnection(SSHHostProfile(alias="dlbox", host="127.0.0.1"), sftp_bin=str(fake_sftp))
    conn._master = sleeper
    conn._socket_path = sock_file

    try:
        mode_cases = {
            "deploy.sh": 0o755,
            "secret.env": 0o600,
            "config.yaml": 0o640,
            "readme.txt": 0o644,
        }
        for name, mode in mode_cases.items():
            dst = local_dir / name
            dst.write_text("old", encoding="utf-8")
            dst.chmod(mode)
            conn.download_file(str(remote_src), dst)
            assert dst.read_text(encoding="utf-8") == "#!/bin/sh\necho downloaded\n"
            assert stat.S_IMODE(dst.stat().st_mode) == mode, (
                f"Expected {name} to keep mode {oct(mode)}, got {oct(stat.S_IMODE(dst.stat().st_mode))}"
            )

        # Special mode bits (e.g. sticky/setgid) must NOT be inherited on download overwrite.
        special_dl = local_dir / "sticky_deploy.sh"
        special_dl.write_text("old", encoding="utf-8")
        special_dl.chmod(0o1755)
        assert stat.S_IMODE(special_dl.stat().st_mode) == 0o1755
        conn.download_file(str(remote_src), special_dl)
        assert stat.S_IMODE(special_dl.stat().st_mode) == 0o755

        # New downloaded file must follow default file creation mode (not mkstemp's 0600).
        probe = local_dir / "probe_default.txt"
        fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.close(fd)
        expected_new_mode = stat.S_IMODE(probe.stat().st_mode)

        fresh = local_dir / "fresh.txt"
        conn.download_file(str(remote_src), fresh)
        assert stat.S_IMODE(fresh.stat().st_mode) == expected_new_mode

        # Overwriting a symlink or directory is rejected and cleans up temp files.
        outside = tmp_path / "outside_target.txt"
        outside.write_text("keep", encoding="utf-8")
        sym = local_dir / "sym.txt"
        sym.symlink_to(outside)
        with pytest.raises(PermissionError, match="symlink"):
            conn.download_file(str(remote_src), sym)
        assert outside.read_text(encoding="utf-8") == "keep"

        subdir = local_dir / "adir"
        subdir.mkdir()
        with pytest.raises(IsADirectoryError):
            conn.download_file(str(remote_src), subdir)
        assert not list(local_dir.glob(".ssh-dl-*.tmp"))
    finally:
        if sleeper.poll() is None:
            sleeper.terminate()
            sleeper.wait(timeout=2)
