"""验证系统提示词组装、原生技能目录及工具 Schema 未被运行期改写。"""
from dataclasses import replace
from datetime import datetime, timezone

import pytest
from deepagents.backends.filesystem import FilesystemBackend
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from agent.bootstrap.config import Settings
from agent.execution.policy import SandboxConfig
from agent.bootstrap.factory import AgentSpec, compose_system_prompt, create_agent
from agent.prompts import read_prompt
from agent.execution.backend import BackendSelection
from agent.execution.types import ExecutionMode
from tests.conftest import graph_tool_names, scripted_model

# 内置文件工具：描述与参数说明由工具定义提供，不应在模型请求阶段被改写。
UPSTREAM_TOOLS = ("ls", "read", "write", "edit", "delete", "compact_conversation")


@pytest.mark.parametrize('role', ['main', 'subagent'])
@pytest.mark.parametrize('timezone_name, dates', [
    ('Asia/Shanghai', ['2026-10-29', '2026-10-30']),
    ('America/Los_Angeles', ['2026-10-28', '2026-10-29']),
])
def test_current_user_date_refreshes_in_configured_timezone(tmp_path, monkeypatch, role, timezone_name, dates):
    now = [datetime(2026, 10, 28, 16, 30, tzinfo=timezone.utc)]

    class Clock:
        @staticmethod
        def now(tz):
            return now[0].astimezone(tz)

    monkeypatch.setattr('agent.middleware.model_hooks.datetime', Clock)
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    prepared = create_agent(
        model=scripted_model([AIMessage(content='first'), AIMessage(content='second')]),
        backend=backend,
        backend_selection=BackendSelection(backend, ExecutionMode.SANDBOXED),
        settings=replace(Settings(), ui_timezone=timezone_name),
        skills=[], role=role,
    )
    capture = CaptureSystem()
    config = {'configurable': {'thread_id': 'current-date'}, 'callbacks': [capture]}
    for day in (28, 29):
        now[0] = now[0].replace(day=day)
        payload = {'messages': [HumanMessage(content='hello')]}
        prepared.graph.invoke(payload, config)
    assert len(capture.messages) == 2
    for message, date in zip(capture.messages, dates):
        content = str(message.content)
        assert f'Date: {date}' in content
        assert f'Timezone: {timezone_name}' in content
        assert content.count('## Current date and timezone') == 1
    assert '## Current date and timezone' not in prepared.system_prompt


class CaptureSystem(BaseCallbackHandler):
    def __init__(self):
        self.messages = []

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.messages.extend(message for batch in messages for message in batch if isinstance(message, SystemMessage))


@pytest.mark.parametrize("with_skills", [False, True])
def test_system_prompt_composition_and_native_tool_schemas(tmp_path, with_skills, monkeypatch):
    skill = tmp_path / "skills" / "demo" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: demo\ndescription: 示例技能\n---\n技能正文")
    (tmp_path / "AGENTS.md").write_text("保留项目约定。")
    model = scripted_model([AIMessage(content="完成")])
    schemas = {}
    original_bind = type(model).bind_tools

    def capture_tools(self, tools, **kwargs):
        schemas.update({tool.name if hasattr(tool, "name") else tool["name"]: tool for tool in tools})
        return original_bind(self, tools, **kwargs)

    monkeypatch.setattr(type(model), "bind_tools", capture_tools)
    prepared = create_agent(
        model=model,
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        sandbox_config=SandboxConfig(workspace=tmp_path),
        instructions="保留用户约定。", skills=["/skills/"] if with_skills else None,
    )
    capture = CaptureSystem()
    config = {"configurable": {"thread_id": "prompt"}, "callbacks": [capture]}
    payload = {"messages": [HumanMessage(content="你好")]}
    result = prepared.graph.invoke(payload, config)
    assert result["messages"][-1].content == "完成"
    # 模型绑定的 Schema 与工具定义逐一致：没有请求期翻译或参数描述覆盖。
    assert set(UPSTREAM_TOOLS) <= set(schemas)
    bound = prepared.graph.nodes["tools"].bound.tools_by_name
    for name in UPSTREAM_TOOLS:
        assert convert_to_openai_tool(bound[name]) == convert_to_openai_tool(schemas[name])
    assert len(capture.messages) == 1
    content = str(capture.messages[0].content)
    for expected in ("## User instructions", "保留用户约定。", "## Project instructions", "保留项目约定。"):
        assert expected in content
    if with_skills:
        # 上游 SkillsMiddleware 渲染技能目录，技能可被发现并呈现。
        assert content.count("## Skills System") == 1
        assert "demo" in content and "示例技能" in content and "/skills/demo/SKILL.md" in content
    assert {"read", "request_human_input", "compact_conversation"} <= graph_tool_names(prepared.graph)


def test_root_and_subagent_share_the_system_prompt(tmp_path):
    (tmp_path / "AGENTS.md").write_text("保留项目约定。", encoding="utf-8")
    root = compose_system_prompt(AgentSpec(instructions="保留用户约定。"), tmp_path)
    child = compose_system_prompt(
        AgentSpec(instructions="保留用户约定。", role="subagent"), tmp_path,
    )
    shared = "You are a coding agent running in Deep Agent CLI."
    assert root.startswith(shared) and child.startswith(shared)
    assert "## Delegated task" not in root
    assert "## Delegated task" in child
    assert root.split(shared, 1)[1].split("## User instructions", 1)[0] in child
    assert "保留用户约定。" in child and "保留项目约定。" in child
    with pytest.raises(FileNotFoundError, match="missing"):
        read_prompt(tmp_path / "missing.md")


def test_core_modules_load_prompts_without_companion():
    import agent.bootstrap.factory as factory
    import agent.companion.config as companion_config
    import agent.prompts as prompts
    import agent.runtime.approval_policy as policy
    import agent.tools.subagent_tasks as tasks

    assert factory.read_prompt is prompts.read_prompt
    assert policy.read_prompt is prompts.read_prompt
    assert tasks.read_prompt is prompts.read_prompt
    assert not hasattr(companion_config, "read_prompt")


def test_global_agents_md_seeded_and_local_overrides_global_with_status_display(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from agent.bootstrap.setup import initialize_user_files
    from agent.cli.ui_context import format_status_panel
    from agent.prompts import resolve_agents_md
    from agent.runtime.permissions import PermissionMode

    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir()
    work.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("DEEP_AGENT_CONFIG", raising=False)

    # Built-in system.md no longer embeds the Chinese engineering standards block.
    raw_system = read_prompt(
        __import__("pathlib").Path("agent/bootstrap/prompts/system.md")
    )
    assert "你是一个能力极强的 AI 助手" not in raw_system

    # First launch seeds ~/.deep-agent/AGENTS.md (0600) with the default engineering standards.
    initialize_user_files(workspace=work)
    global_agents = home / ".deep-agent" / "AGENTS.md"
    assert global_agents.is_file()
    assert (global_agents.stat().st_mode & 0o777) == 0o600
    assert "你是一个能力极强的 AI 助手" in global_agents.read_text(encoding="utf-8")
    assert "采用整洁架构" in global_agents.read_text(encoding="utf-8")

    # User edits to ~/.deep-agent/AGENTS.md are preserved on subsequent launches.
    global_agents.write_text("全局自定义规范。", encoding="utf-8")
    initialize_user_files(workspace=work)
    assert global_agents.read_text(encoding="utf-8") == "全局自定义规范。"

    cfg_dir = home / ".deep-agent"
    spec = AgentSpec(sandbox=SandboxConfig(workspace=work, protected_config_dir=cfg_dir))
    fake_runner = SimpleNamespace(
        current_model=lambda: None,
        thread_id="s1",
        sandbox_mode=lambda: "restricted",
        permission_mode=lambda: PermissionMode.ASK,
        ssh_status=lambda: {"active": False},
        reasoning_effort=lambda: "default",
        context_window=lambda: 128_000,
        settings=SimpleNamespace(config_dir=cfg_dir),
    )
    fake_state = SimpleNamespace(usage=None, context_pristine=True, running=False)

    # 1. Workspace has no AGENTS.md -> falls back to global; /status shows "(global)".
    assert resolve_agents_md(work, config_dir=cfg_dir) == ("global", global_agents.resolve(), "全局自定义规范。")
    for text in (compose_system_prompt(spec, work), compose_system_prompt(replace(spec, role="subagent"), work)):
        assert "## Global instructions\n全局自定义规范。" in text
        assert "## Project instructions" not in text
    status_global, _ = format_status_panel(fake_runner, fake_state, work, "")
    assert "(global)" in status_global and "AGENTS.md:" in status_global

    # 2. Workspace AGENTS.md exists but is empty/whitespace -> still falls back to global!
    local_agents = work / "AGENTS.md"
    local_agents.write_text("   \n\t\n", encoding="utf-8")
    assert resolve_agents_md(work, config_dir=cfg_dir) == ("global", global_agents.resolve(), "全局自定义规范。")
    assert "## Global instructions\n全局自定义规范。" in compose_system_prompt(spec, work)
    status_empty_local, _ = format_status_panel(fake_runner, fake_state, work, "")
    assert "(global)" in status_empty_local

    # 3. Workspace AGENTS.md has content -> OVERRIDES global (local only); /status shows "(local)".
    local_agents.write_text("项目局部规范。", encoding="utf-8")
    assert resolve_agents_md(work, config_dir=cfg_dir) == ("local", local_agents.resolve(), "项目局部规范。")
    for text in (compose_system_prompt(spec, work), compose_system_prompt(replace(spec, role="subagent"), work)):
        assert "## Project instructions\n项目局部规范。" in text
        assert "## Global instructions" not in text
        assert "全局自定义规范。" not in text
    status_local, _ = format_status_panel(fake_runner, fake_state, work, "")
    assert "(local)" in status_local and "(global)" not in status_local

    # 4. Neither local nor global has content (or global is symlink) -> None & /status shows "<none>".
    local_agents.unlink()
    global_agents.write_text("   \n", encoding="utf-8")
    assert resolve_agents_md(work, config_dir=cfg_dir) is None
    assert "## Global instructions" not in compose_system_prompt(spec, work)
    status_none, _ = format_status_panel(fake_runner, fake_state, work, "")
    assert "AGENTS.md:           <none>" in status_none
    target = tmp_path / "outside.md"
    target.write_text("外链内容", encoding="utf-8")
    global_agents.unlink()
    global_agents.symlink_to(target)
    assert resolve_agents_md(work, config_dir=cfg_dir) is None


@pytest.mark.parametrize("role", ["main", "subagent"])
def test_project_snapshot_on_agent_rebuild(tmp_path, role):
    project = tmp_path / "AGENTS.md"
    project.write_text("project-before", encoding="utf-8")
    (tmp_path / "AGENT.md").write_text("singular-ignored", encoding="utf-8")

    def prepare():
        model = scripted_model([AIMessage(content="ok"), AIMessage(content="ok")])
        return create_agent(
            model=model, role=role, skills=[], permission_mode="ask",
            backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
            sandbox_config=SandboxConfig(workspace=tmp_path),
        )

    capture = CaptureSystem()
    config = {"configurable": {"thread_id": "snapshot"}, "callbacks": [capture]}

    def invoke(prepared):
        prepared.graph.invoke({"messages": [HumanMessage(content="hello")]}, config)

    prepared = prepare()
    invoke(prepared)
    project.write_text("project-after", encoding="utf-8")
    invoke(prepared)
    invoke(prepare())
    assert len(capture.messages) == 3
    for message, expected in zip(capture.messages, ("project-before", "project-before", "project-after")):
        content = message.text
        assert content.count(expected) == 1
        assert "singular-ignored" not in content
