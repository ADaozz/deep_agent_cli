"""Protect domain rules from adapter dependencies and exercise their invariants."""
from __future__ import annotations

import ast
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

import pytest

from agent.execution.types import ExecutionMode
from agent.models.catalog import ModelCatalog
from agent.models.profile import ModelProfile
from agent.runtime.configuration import RuntimeConfiguration
from agent.runtime.permissions import PermissionMode
from agent.sessions.contracts import SessionInfo
from agent.sessions.lifecycle import SessionRuntime


PURE_MODULES = (
    "redaction.py",
    "core/edit_ops.py", "core/error_taxonomy.py", "core/http_env.py",
    "core/io_atomic.py", "core/path_rules.py", "core/proc_sampler.py", "core/repo_search.py", "core/usage.py",
    "cli/display.py",
    "models/profile.py", "models/catalog.py", "execution/policy.py", "execution/types.py",
    "context/contracts.py", "context/metrics.py",
    "runtime/contracts.py", "runtime/configuration.py", "runtime/permissions.py",
    "sessions/contracts.py", "sessions/images.py",
    "sessions/snapshots.py", "sessions/summary.py", "mcp/contracts.py", "subagents/configuration.py",
    "tools/catalog.py",
)

_AGENT_ROOT = Path("agent")


def _is_type_checking_if(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _walk_runtime_nodes(node: ast.AST):
    if _is_type_checking_if(node):
        for stmt in node.orelse:
            yield from _walk_runtime_nodes(stmt)
        return
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _walk_runtime_nodes(child)


def _walk_top_level_nodes(stmts: list[ast.stmt]):
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if _is_type_checking_if(node):
            yield from _walk_top_level_nodes(node.orelse)
            continue
        yield node
        for attr in ("body", "orelse", "finalbody"):
            sub = getattr(node, attr, None)
            if isinstance(sub, list):
                yield from _walk_top_level_nodes(sub)
        if isinstance(node, ast.Try):
            for handler in node.handlers:
                yield from _walk_top_level_nodes(handler.body)


def _module_name_for(path: Path) -> tuple[str, list[str]]:
    rel = path.relative_to(_AGENT_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts == ["__init__"]:
        return "agent", []
    if parts[-1] == "__init__":
        return "agent." + ".".join(parts[:-1]), parts[:-1]
    return "agent." + ".".join(parts), parts[:-1]


def _resolved_imports(path: Path, *, top_level_only: bool = False) -> list[str]:
    _, pkg_parts = _module_name_for(path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = _walk_top_level_nodes(tree.body) if top_level_only else _walk_runtime_nodes(tree)
    deps: list[str] = []
    for node in nodes:
        if isinstance(node, ast.Import):
            deps.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                up = node.level - 1
                base = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
                target = "agent" + (("." + ".".join(base)) if base else "") + (("." + mod) if mod else "")
                deps.append(target)
                deps.extend(f"{target}.{a.name}" for a in node.names if a.name != "*")
            elif mod:
                deps.append(mod)
                if mod == "agent" or mod.startswith("agent."):
                    deps.extend(f"{mod}.{a.name}" for a in node.names if a.name != "*")
    return deps


def _tarjan_sccs(nodes: set[str], edges: dict[str, set[str]]) -> list[list[str]]:
    idx = [0]
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        indices[v] = lowlink[v] = idx[0]
        idx[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(edges.get(v, ())):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1:
                sccs.append(sorted(scc))

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)
    return sccs

# 纯常量目录：权限规则可引用，但不允许依赖其它 tools 实现。
_ALLOWED_TOOLS_IMPORTS = frozenset({"agent.tools.catalog"})


@pytest.mark.parametrize("module", PURE_MODULES)
def test_domain_rules_do_not_import_infrastructure(module):
    source = Path("agent") / module
    tree = ast.parse(source.read_text())
    forbidden = ("agent.bootstrap", "agent.cli", "agent.tools", "agent.middleware",
                 "sqlite3", "yaml", "httpx", "langchain", "langgraph", "deepagents")
    forbidden_modules = {"agent.sessions.store", "agent.sessions.attachments", "agent.sessions.locks",
                         "agent.execution.backend", "agent.execution.process", "agent.execution.pool"}
    for node in ast.walk(tree):
        modules = ([node.module or ""] if isinstance(node, ast.ImportFrom)
                   else [v.name for v in node.names] if isinstance(node, ast.Import) else [])
        for dependency in modules:
            if dependency in _ALLOWED_TOOLS_IMPORTS or dependency.startswith("agent.tools.catalog."):
                continue
            assert not dependency.startswith(forbidden), (source, dependency)
            assert dependency not in forbidden_modules, (source, dependency)


@pytest.mark.parametrize("module", (
    "model_selection", "theme_selection", "access_selection", "attachments_controller", "transcript_navigation",
    "run_dispatch", "run_events_controller", "interaction_flow", "session_controller", "lifecycle",
    "skill_selection", "context_compaction", "session_summaries",
    "modal_host", "ui_context", "mcp_ui", "ssh_ui",
))
def test_ui_workflows_do_not_depend_on_the_application(module):
    tree = ast.parse(Path(f"agent/cli/{module}.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "agent.cli.app"
        if isinstance(node, ast.Import):
            assert all(alias.name != "agent.cli.app" for alias in node.names)
        if isinstance(node, ast.Attribute):
            assert node.attr != "_app"


def test_core_kernel_is_pure_stdlib():
    stdlib = sys.stdlib_module_names | {"__future__"}
    kernel_files = [*sorted((_AGENT_ROOT / "core").glob("*.py")), _AGENT_ROOT / "redaction.py"]
    assert len(kernel_files) >= 8
    for path in kernel_files:
        is_redaction = path.name == "redaction.py"
        for dep in _resolved_imports(path):
            top = dep.split(".")[0]
            if top == "agent":
                assert not is_redaction, f"{path} must not import any agent module: {dep}"
                assert dep == "agent.redaction" or dep.startswith(("agent.core.", "agent.redaction.")), (path, dep)
            else:
                assert top in stdlib, f"Non-stdlib import in Layer 0 kernel {path}: {dep}"


def test_package_layer_boundaries():
    lower_no_ui = {
        "core", "redaction", "secrets", "models", "execution", "ssh",
        "sessions", "mcp", "tools", "subagents", "context", "middleware", "runtime",
    }
    lower_no_bootstrap = lower_no_ui - {"runtime"} | {"companion"}
    lower_no_orchestrator = lower_no_bootstrap
    execution_forbidden = {"ssh", "mcp", "sessions", "models", "secrets", "cli", "companion", "bootstrap"}
    secrets_allowed = {"core", "redaction", "secrets"}
    context_forbidden = {"runtime", "middleware", "bootstrap", "cli", "companion", "models", "secrets", "ssh"}
    context_forbidden_external = ("langchain.agents", "langgraph.types", "langchain_openai")
    context_upstream_adapters = {"_upstream.py", "archive.py"}

    for path in sorted(_AGENT_ROOT.rglob("*.py")):
        rel = path.relative_to(_AGENT_ROOT)
        pkg = rel.parts[0] if len(rel.parts) > 1 else ("redaction" if rel.name == "redaction.py" else "<root>")
        deps = _resolved_imports(path)
        for dep in deps:
            if pkg == "cli":
                assert not dep.startswith(("langgraph.checkpoint", "sqlite3")), (path, dep)
            if pkg == "context":
                assert not dep.startswith(context_forbidden_external), (path, dep)
                if path.name not in context_upstream_adapters:
                    assert not dep.startswith("deepagents.middleware"), (path, dep)
            if not (dep == "agent" or dep.startswith("agent.")):
                continue
            segs = dep.split(".")
            dst = segs[1] if len(segs) > 1 else "<root>"
            if pkg in lower_no_ui:
                assert dst not in {"cli", "companion"}, (path, dep)
            if pkg in lower_no_bootstrap:
                assert dst != "bootstrap", (path, dep)
            if pkg in lower_no_orchestrator:
                assert not dep.startswith(("agent.runtime.runner", "agent.runtime.reconciler")), (path, dep)
            if pkg == "secrets":
                assert dst in secrets_allowed, (path, dep)
            if pkg == "context":
                assert dst not in context_forbidden, (path, dep)
            if pkg == "execution":
                assert dst not in execution_forbidden, (path, dep)


def test_no_top_level_module_import_cycles():
    all_mods: dict[str, Path] = {}
    for path in sorted(_AGENT_ROOT.rglob("*.py")):
        mod, _ = _module_name_for(path)
        all_mods[mod] = path
    edges: dict[str, set[str]] = defaultdict(set)
    for mod, path in all_mods.items():
        for dep in _resolved_imports(path, top_level_only=True):
            if dep in all_mods and dep != mod:
                edges[mod].add(dep)
    assert _tarjan_sccs(set(all_mods), edges) == []


def test_no_cross_package_module_import_cycles():
    all_mods: dict[str, Path] = {}
    for path in sorted(_AGENT_ROOT.rglob("*.py")):
        mod, _ = _module_name_for(path)
        all_mods[mod] = path
    edges: dict[str, set[str]] = defaultdict(set)
    for mod, path in all_mods.items():
        for dep in _resolved_imports(path, top_level_only=False):
            if dep in all_mods and dep != mod:
                edges[mod].add(dep)
    cross_pkg_cycles = [
        scc for scc in _tarjan_sccs(set(all_mods), edges)
        if len({m.split(".")[1] if "." in m else "<root>" for m in scc}) > 1
    ]
    assert cross_pkg_cycles == []


def test_cold_import_latency_and_laziness():
    code = """
import sys, time
t0 = time.perf_counter()
import agent
import agent.cli.main
dt_ms = (time.perf_counter() - t0) * 1000.0
heavy = (
    "langchain", "langchain_core", "langchain_openai", "langgraph", "deepagents",
    "httpx", "prompt_toolkit", "rich", "yaml", "sqlite3", "fastmcp",
    "cryptography", "pydantic", "PIL", "pygments",
)
loaded = [m for m in heavy if m in sys.modules]
assert not loaded, f"Heavy modules eagerly imported on cold startup: {loaded}"
assert dt_ms < 150.0, f"Cold import too slow: {dt_ms:.1f}ms (budget < 150ms)"
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_loading_domain_contracts_does_not_initialize_runtime_adapters():
    code = '''
import sys
from agent import ModelProfile, RunEvent, ImageAttachmentRef
from agent.mcp import MCPResult, ServerStatus
assert not any(name in sys.modules for name in ("yaml", "sqlite3", "httpx", "agent.runtime.runner"))
'''
    subprocess.run([sys.executable, "-c", code], check=True)


def test_invalid_model_request_keeps_previous_pending_selection():
    configuration = RuntimeConfiguration(current_model_id="alpha")
    beta = ModelProfile(id="beta", model="beta", reasoning_efforts=("high",))
    configuration.request_model(beta, "high")
    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        configuration.request_model(beta, "invalid")
    assert configuration.pending_model_id == "beta"
    assert configuration.pending_reasoning_effort == "high"
    assert configuration.current_model_id == "alpha"
    configuration.request_model(ModelProfile(id="alpha", model="alpha"))
    assert not configuration.has_pending()


def test_allow_is_rejected_without_a_sandbox_without_changing_pending_state():
    configuration = RuntimeConfiguration()
    with pytest.raises(ValueError, match="SANDBOXED"):
        configuration.request_permission("allow", ExecutionMode.CUSTOM)
    assert configuration.pending_permission_mode is None
    assert configuration.permission_mode is PermissionMode.ASK
    configuration.request_permission("allow", ExecutionMode.SANDBOXED)
    assert configuration.pending_permission_mode is PermissionMode.ALLOW
    assert configuration.permission_mode is PermissionMode.ASK


def test_restore_policy_uses_model_catalog_without_configuration_io():
    catalog = ModelCatalog((ModelProfile(id="available", model="local"),), "available")
    runtime = SessionRuntime(session_store=None, checkpointer=None, settings=catalog)
    now = datetime.now(timezone.utc)
    info = SessionInfo(id="saved", title="", created_at=now, updated_at=now, status="waiting",
                       model_id="removed", reasoning_effort="high", permission_mode="allow")
    plan = runtime.restore_plan(info, execution_mode=ExecutionMode.CUSTOM)
    assert plan.model_id == "available"
    assert plan.reasoning_effort == "default"
    assert plan.permission_mode is PermissionMode.ASK
    assert len(plan.notices) == 3


def test_session_checkpoint_lookup_uses_repository_port():
    class Repository:
        def has_checkpoint(self, thread_id):
            return thread_id == "saved"
    runtime = SessionRuntime(session_store=Repository(), checkpointer=None, settings=None)
    assert runtime.thread_has_checkpoint("saved")
    assert not runtime.thread_has_checkpoint("missing")
