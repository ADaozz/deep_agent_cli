import json
import pytest

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from deepagents.backends import StateBackend
from agent.bootstrap.factory import create_agent
from agent.bootstrap.config import Settings
from tests.host_command import HostCommandBackend
from tests.example_tools import build_example_tools
from agent.runtime.permissions import ask_interrupt_on
from agent.runtime.events import classify_interrupt, is_valid_hitl_interrupt
from agent.runtime.runner import AgentRunner, _tool_decisions
from agent.runtime.contracts import InterruptKind, UnknownInterruptError
from tests.conftest import graph_tool_names, scripted_model


@pytest.mark.parametrize(("configured", "window", "expected"), [
    (0.6, 128_000, ("fraction", 0.6)),
    (0.95, 128_000, ("fraction", 0.85)),
    (0.6, None, ("tokens", 170_000)),
])
def test_auto_and_manual_compaction_share_configured_trigger(monkeypatch, configured, window, expected) -> None:
    import agent.bootstrap.factory as factory

    model = scripted_model([AIMessage(content="done")])
    model.profile = {"max_input_tokens": window} if window else None
    settings = Settings.from_mapping({"agent": {"compaction": {"threshold": configured}}})
    original = factory.create_deep_agent
    captured = {}

    def capture(**kwargs):
        captured["middleware"] = kwargs["middleware"]
        return original(**kwargs)

    monkeypatch.setattr(factory, "create_deep_agent", capture)
    prepared = create_agent(model=model, backend=StateBackend(), skills=[], settings=settings)
    cm = prepared.context_manager
    assert cm is not None
    assert prepared.compact_middleware is not None
    assert prepared.compact_middleware.manager is cm
    assert cm.thresholds.auto_trigger == expected
    if window:
        auto_tokens = cm.thresholds.auto_trigger_tokens(window)
        prune_tokens = cm.thresholds.prune_trigger_tokens(window)
        assert auto_tokens == int(window * expected[1])
        assert prune_tokens is not None and prune_tokens < auto_tokens


def test_factory_exposes_local_tools_and_marks_confirm(fake_done, monkeypatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    prepared = create_agent(model=fake_done, backend=StateBackend(), skills=[])
    # Ask offers no delegation; tasks from another mode can still be read, checked, and cancelled.
    assert prepared.exposed_tool_names == ["read_task", "cancel_task"]
    assert prepared.interrupt_on == ask_interrupt_on()
    assert prepared.system_prompt
    names = graph_tool_names(prepared.graph)
    assert "handoff_to_human" not in names
    assert "request_human_input" in names
    assert "lookup_docs" not in names
    assert "send_email" not in names
    assert "write_todos" not in names
    assert "compact_conversation" in names
    assert "execute" not in names
    assert {"read_task", "cancel_task"} <= names
    assert "start_task" not in names
    assert {"read", "write", "edit"} <= names
    assert not {"task", "read_subagent_log", "read_file", "write_file", "edit_file"} & names
    assert len(names) == 9


def test_manual_compaction_force_and_gated_modes() -> None:
    model = scripted_model([
        AIMessage(
            content="done",
            usage_metadata={"input_tokens": 1000, "output_tokens": 10, "total_tokens": 1010},
            response_metadata={"model_provider": "openai"},
        ),
        AIMessage(content="forced short summary"),
    ])
    model.profile = {"max_input_tokens": 128_000}
    runner = AgentRunner(
        model=model, backend=StateBackend(),
        settings=Settings.from_mapping({"llm": {"default": "local/test", "models": {"local": {"context_window": "128k", "models": {"test": {}}}}}}),
    )
    assert runner.invoke("hello").status == "completed"
    before = runner.prepared.graph.get_state(runner._thread_config()).values["messages"]
    # Gated mode (force=False) still respects eligibility without mutating checkpoint.
    gated = runner.compact_context(force=False)
    assert gated.status == "ineligible"
    assert gated.percent == pytest.approx(1000 / 128000 * 100)
    assert runner.prepared.graph.get_state(runner._thread_config()).values["messages"] == before

    # Default manual mode (force=True) compacts short sessions cleanly into summary + task state
    # with zero synthetic AIMessage/ToolMessage entries added to checkpoint history.
    forced = runner.compact_context(reason="manual", instructions="focus on hello", force=True)
    assert forced.status == "compacted"
    state = runner.prepared.graph.get_state(runner._thread_config())
    assert state.next == ()
    assert state.values["messages"] == before
    event = state.values["_summarization_event"]
    assert event["cutoff_index"] == len(before)
    assert "<runtime_task_state" in event["summary_message"].content
    assert event["summary_message"].content.endswith("forced short summary\n</summary>")
    assert runner.latest_usage() == {}


def test_manual_compaction_archives_history_and_leaves_graph_ready() -> None:
    model = scripted_model([
        AIMessage(
            content="done",
            usage_metadata={"input_tokens": 60_000, "output_tokens": 10, "total_tokens": 60_010},
            response_metadata={"model_provider": "openai"},
        ),
        AIMessage(content="short summary"),
        AIMessage(content="next answer"),
    ])
    model.profile = {"max_input_tokens": 128_000}
    runner = AgentRunner(
        model=model, backend=StateBackend(),
        settings=Settings.from_mapping({"llm": {"default": "local/test", "models": {"local": {"context_window": "128k", "models": {"test": {}}}}}}),
    )
    assert runner.invoke("long " * 15_000).status == "completed"
    result = runner.compact_context()
    assert result.status == "compacted"
    state = runner.prepared.graph.get_state(runner._thread_config())
    assert state.next == ()
    event = state.values["_summarization_event"]
    assert event["summary_message"].content.endswith("short summary\n</summary>")
    assert event["file_path"] in state.values["files"]
    assert runner.latest_usage() == {}
    assert runner.invoke("next").output == "next answer"


def test_stale_approval_target_cannot_approve_other_calls() -> None:
    pending = [{"toolCallId": "a"}, {"toolCallId": "b"}]
    with pytest.raises(ValueError, match="no longer pending"):
        _tool_decisions(pending, decision_type="approve", tool_call_ids=["stale"])
    assert _tool_decisions(pending, decision_type="approve", tool_call_ids=["a"]) == {
        "decisions": [
            {"type": "approve"},
            {"type": "reject", "message": "另一个并发的待确认调用未包含在本次人工决策中，按拒绝处理"},
        ]
    }
    assert _tool_decisions(
        pending, decision_type="approve", tool_call_ids=["a", "b"], others="same",
    ) == {"decisions": [{"type": "approve"}, {"type": "approve"}]}


def test_allow_tool_runs_locally() -> None:
    prepared = create_agent(model=scripted_model([
            AIMessage(content="", tool_calls=[{
                "id": "call-1", "name": "lookup_docs", "args": {"query": "middleware"},
            }]),
            AIMessage(content="中间件栈已说明。"),
        ]), backend=StateBackend(), extra_tools=build_example_tools())
    runner = AgentRunner(
        prepared=prepared,
        thread_id="allow",
    )
    result = runner.invoke("查 middleware")
    assert result.status == "completed"
    assert result.output == "中间件栈已说明。"


def test_confirm_tool_interrupts_then_resumes() -> None:
    prepared = create_agent(model=scripted_model([
            AIMessage(content="", tool_calls=[{
                "id": "call-write",
                "name": "write",
                "args": {"file_path": "/workspace/note.txt", "content": "hello"},
            }]),
            AIMessage(content="写入完成。"),
        ]), backend=StateBackend())
    runner = AgentRunner(
        prepared=prepared,
        thread_id="confirm",
    )
    waiting = runner.invoke("写入 note.txt")
    assert waiting.status == "waiting_confirmation"
    assert waiting.pending_tool_calls[0]["name"] == "write"
    assert waiting.pending_tool_calls[0]["toolCallId"] == "call-write"
    resumed = runner.approve_tool("call-write")
    assert resumed.status == "completed"
    assert resumed.output == "写入完成。"


def test_parallel_renamed_file_mutations_to_same_path_are_rejected() -> None:
    path = "/workspace/note.txt"
    runner = AgentRunner(model=scripted_model([
        AIMessage(content="", tool_calls=[
            {"id": "first", "name": "write", "args": {"file_path": path, "content": "one"}},
            {"id": "second", "name": "write", "args": {"file_path": path, "content": "two"}},
        ]),
        AIMessage(content="done"),
    ]), backend=StateBackend())
    try:
        waiting = runner.invoke("Write two versions")
        assert waiting.status == "waiting_confirmation"
        result = runner.decide_tools([
            {"tool_call_id": "first", "decision": "approve"},
            {"tool_call_id": "second", "decision": "approve"},
        ])
        assert result.status == "completed"
        messages = runner.prepared.graph.get_state(runner._thread_config()).values["messages"]
        results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
        assert results["first"].name == results["second"].name == "write"
        assert results["first"].status == "success"
        assert results["second"].status == "error"
        assert "parallel file mutations to the same path" in results["second"].content
    finally:
        runner.close()


def test_request_human_input_interrupts_then_resumes() -> None:
    runner = AgentRunner(
        model=scripted_model([
            AIMessage(content="", tool_calls=[{
                "id": "input-1",
                "name": "request_human_input",
                "args": {"reason": "缺业务决策", "question": "用方案 A 还是 B？"},
            }]),
            AIMessage(content="将按方案 A 继续。"),
        ]),
        backend=StateBackend(),
        thread_id="human",
    )
    waiting = runner.invoke("请实现")
    assert waiting.status == "waiting_human"
    assert waiting.human_input["question"] == "用方案 A 还是 B？"
    resumed = runner.submit_human_input({"text": "方案 A"})
    assert resumed.status == "completed"
    assert resumed.output == "将按方案 A 继续。"


def test_human_input_rejects_wrong_interrupt_entry() -> None:
    runner = AgentRunner(
        model=scripted_model([
            AIMessage(content="", tool_calls=[{
                "id": "input-reject",
                "name": "request_human_input",
                "args": {"reason": "缺业务决策", "question": "用方案 A 还是 B？"},
            }]),
            AIMessage(content="不应继续。"),
        ]),
        backend=StateBackend(),
        thread_id="human-reject",
    )
    waiting = runner.invoke("请实现")
    assert waiting.status == "waiting_human"
    with pytest.raises(ValueError, match="continue_run requires a paused interrupt"):
        runner.continue_run()
    assert runner.current_interrupt().kind is InterruptKind.WAITING_HUMAN
    with pytest.raises(ValueError, match="approve_tool requires a waiting_confirmation interrupt"):
        runner.approve_tool("input-reject")
    assert runner.current_interrupt().kind is InterruptKind.WAITING_HUMAN
    resumed = runner.submit_human_input({"text": "方案 A"})
    assert resumed.status == "completed"
    assert resumed.output == "不应继续。"


def test_execute_tool_event_uses_artifact_status() -> None:
    runner = AgentRunner(model=scripted_model([AIMessage(content="done")]), backend=StateBackend())
    events = []
    runner._emit_update_events({"tools": {"messages": [ToolMessage(
        content="Exit code: 7\nCancelled by user.", name="execute", tool_call_id="real-success",
        artifact={"exit_code": 0, "truncated": False, "termination_reason": None},
    )]}}, events.append)
    assert len(events) == 1
    assert events[0].artifact["exit_code"] == 0
    assert events[0].is_error is False


def test_runner_forwards_generic_tool_artifact() -> None:
    runner = AgentRunner(model=scripted_model([AIMessage(content="done")]), backend=StateBackend())
    events = []
    runner._emit_update_events({"tools": {"messages": [ToolMessage(
        content="Web search results for: deepagents", name="web_search", tool_call_id="search-1",
        artifact={"provider": "deepseek", "query": "deepagents", "results": [
            {"title": "Deep Agents", "url": "https://example.com"},
        ]},
    )]}}, events.append)
    assert len(events) == 1
    assert events[0].artifact["provider"] == "deepseek"
    assert events[0].artifact["results"][0]["url"] == "https://example.com"


def test_ai_message_usage_reaches_runner_event() -> None:
    runner = AgentRunner(model=scripted_model([AIMessage(content="done")]), backend=StateBackend())
    events = []
    runner._emit_update_events({"model": {"messages": [AIMessage(
        content="done",
        usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
    )]}}, events.append)
    assert [event.result for event in events if event.type == "usage"] == [
        {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
    ]


def test_ai_message_without_usage_emits_no_usage_event() -> None:
    runner = AgentRunner(model=scripted_model([AIMessage(content="done")]), backend=StateBackend())
    events = []
    runner._emit_update_events({"model": {"messages": [AIMessage(content="done")]}}, events.append)
    assert [event.result for event in events if event.type == "usage"] == []


def test_latest_usage_reads_the_most_recent_ai_message() -> None:
    runner = AgentRunner(
        model=scripted_model([
            AIMessage(content="first", usage_metadata={
                "input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
            }),
            AIMessage(content="second", usage_metadata={
                "input_tokens": 40, "output_tokens": 5, "total_tokens": 45,
            }),
        ]),
        backend=StateBackend(),
    )
    assert runner.latest_usage() == {}
    assert runner.invoke("hello").status == "completed"
    assert runner.latest_usage()["total_tokens"] == 12
    assert runner.invoke("again").status == "completed"
    assert runner.latest_usage()["total_tokens"] == 45


def test_context_window_comes_from_the_active_profile() -> None:
    settings = Settings.from_mapping({
        "llm": {
            "default": "local/big",
            "models": {"local": {"models": {"big": {"model": "qwen3.5-plus", "context_window": 1_000_000}}}},
        },
    })
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="unused")]),
        backend=StateBackend(),
        settings=settings,
    )
    assert runner.context_window() == 1_000_000
    assert AgentRunner(
        model=scripted_model([AIMessage(content="unused")]), backend=StateBackend(),
    ).context_window() == 0


def test_execute_artifact_reaches_runner_event_after_approval(tmp_path) -> None:
    backend = HostCommandBackend(tmp_path, max_output_bytes=8)
    prepared = create_agent(
        model=scripted_model([
            AIMessage(content="", tool_calls=[{
                "id": "exec-artifact", "name": "execute",
                "args": {"command": "printf ABCDefgh1234"},
            }]),
            AIMessage(content="done"),
        ]),
        backend=backend, skills=[],
    )
    runner = AgentRunner(prepared=prepared, thread_id="exec-artifact")
    events = []
    assert runner.invoke("run", on_event=events.append).status == "waiting_confirmation"
    assert runner.approve_tool("exec-artifact", on_event=events.append).status == "completed"
    completed = [event for event in events if event.type == "tool_completed" and event.name == "execute"]
    assert len(completed) == 1
    assert completed[0].artifact["truncated"] is True
    assert completed[0].artifact["agent_log_path"].startswith(f"{tmp_path.resolve().as_posix()}/.deep-agent/logs/exec/")
    assert completed[0].artifact["exit_code"] == 0


def test_request_human_input_structured_fields() -> None:
    fields = [{
        "id": "access_scope",
        "type": "single_select",
        "label": "请选择权限范围",
        "required": True,
        "options": [
            {"value": "department_only", "label": "仅允许访问所在部门"},
            {"value": "global", "label": "允许跨部门访问"},
        ],
    }, {"id": "comment", "type": "textarea", "label": "补充说明", "required": False}]
    runner = AgentRunner(
        model=scripted_model([
            AIMessage(content="", tool_calls=[{
                "id": "hi-1",
                "name": "request_human_input",
                "args": {
                    "reason": "需求与部门隔离冲突",
                    "question": "管理员是否允许跨部门访问项目？",
                    "interaction_type": "decision",
                    "title": "确认管理员权限边界",
                    "fields": fields,
                },
            }]),
            AIMessage(content="将按部门隔离继续设计。"),
        ]),
        backend=StateBackend(),
        thread_id="schema",
    )
    waiting = runner.invoke("请设计权限")
    assert waiting.status == "waiting_human"
    payload = waiting.human_input
    assert payload["interactionType"] == "decision"
    assert payload["fields"][0]["type"] == "single_select"
    assert payload["interactionId"]
    assert "RadioGroup" not in json.dumps(payload)
    resumed = runner.submit_human_input({
        "access_scope": "department_only", "comment": "超级管理员后续再设计",
    })
    assert resumed.status == "completed"


def test_request_human_input_recovers_from_stringified_fields() -> None:
    # 模型经常把嵌套参数整体 json.dumps 成字符串；工具要自己还原，不能让它变成校验失败。
    runner = AgentRunner(
        model=scripted_model([
            AIMessage(content="", tool_calls=[{
                "id": "hi-str",
                "name": "request_human_input",
                "args": {
                    "reason": "缺少接入信息",
                    "question": "demo 用哪种 SDK 形态？",
                    "fields": json.dumps([{
                        "id": "sdk_choice", "type": "single_select", "label": "SDK 形态",
                        "options": [{"value": "deepagents", "label": "官方 deepagents 包"}],
                    }], ensure_ascii=False),
                    "impact": json.dumps(["SDK 选择决定依赖清单"], ensure_ascii=False),
                },
            }]),
            AIMessage(content="按 deepagents 继续。"),
        ]),
        backend=StateBackend(),
        thread_id="stringified",
    )
    waiting = runner.invoke("写个 demo")
    assert waiting.status == "waiting_human"
    payload = waiting.human_input
    assert payload["fields"][0]["type"] == "single_select"
    assert payload["fields"][0]["options"][0]["value"] == "deepagents"
    assert payload["impact"] == ["SDK 选择决定依赖清单"]
    assert runner.submit_human_input({"sdk_choice": "deepagents"}).status == "completed"


def test_invalid_tool_args_return_actionable_hint() -> None:
    runner = AgentRunner(
        model=scripted_model([
            AIMessage(content="", tool_calls=[{
                "id": "hi-bad",
                "name": "request_human_input",
                "args": {"reason": "r", "question": "q", "fields": "五个字段，见上文"},
            }]),
            AIMessage(content="改成纯文本提问。"),
        ]),
        backend=StateBackend(),
        thread_id="bad-args",
    )
    assert runner.invoke("写个 demo").status == "completed"
    messages = runner.prepared.graph.get_state(runner._thread_config()).values["messages"]
    errors = [m for m in messages if isinstance(m, ToolMessage) and m.status == "error"]
    assert len(errors) == 1
    assert errors[0].tool_call_id == "hi-bad"
    content = str(errors[0].content)
    assert "Please fix the error" not in content
    assert "五个字段，见上文" in content


def test_pause_interrupts_at_safe_point_then_continues() -> None:
    runner = AgentRunner(
        model=scripted_model([AIMessage(content="暂停后继续完成。")]),
        backend=StateBackend(),
        thread_id="pause",
    )
    runner.request_pause()
    paused = runner.invoke("开始")
    assert paused.status == "paused"
    resumed = runner.continue_run()
    assert resumed.status == "completed"
    assert resumed.output == "暂停后继续完成。"


def test_prepared_runner_uses_its_pause_control() -> None:
    prepared = create_agent(model=scripted_model([AIMessage(content="done")]), backend=StateBackend())
    runner = AgentRunner(prepared=prepared)
    assert runner.control is prepared.run_controller
    runner.request_pause()
    assert runner.invoke("start").status == "paused"
    assert runner.continue_run().output == "done"


def test_tool_error_does_not_repeat_a_possible_side_effect() -> None:
    attempts = 0

    def update_record() -> str:
        """Update a record once."""
        nonlocal attempts
        attempts += 1
        raise TimeoutError("response lost after update")

    prepared = create_agent(
        model=scripted_model([
            AIMessage(content="", tool_calls=[{"id": "update-1", "name": "update_record", "args": {}}]),
            AIMessage(content="I cannot verify the update"),
        ]),
        backend=StateBackend(),
        extra_tools=[StructuredTool.from_function(update_record)],
    )
    result = AgentRunner(prepared=prepared).invoke("update")
    assert result.status == "failed"
    assert "response lost" in result.error
    assert attempts == 1


def test_failed_run_arms_recovery_for_the_same_runner() -> None:
    def fail_once() -> str:
        """Simulate a failed tool."""
        raise TimeoutError("unknown outcome")

    prepared = create_agent(
        model=scripted_model([
            AIMessage(content="", tool_calls=[{"id": "fail-1", "name": "fail_once", "args": {}}]),
            AIMessage(content="continued"),
        ]), backend=StateBackend(), extra_tools=[StructuredTool.from_function(fail_once)],
    )
    runner = AgentRunner(prepared=prepared)
    assert runner.invoke("first").status == "failed"
    assert runner._resume_context is not None
    assert runner.invoke("inspect the state").output == "continued"
    assert runner._resume_context is None


def test_runner_rejects_concurrent_run_before_changing_state() -> None:
    from threading import Event, Thread

    entered = Event()
    release = Event()
    runner = AgentRunner(
        prepared=create_agent(model=scripted_model([AIMessage(content="done")]),
                              backend=StateBackend(), skills=[]),
    )
    results = []

    def on_event(event) -> None:
        if event.type == "run_started":
            entered.set()
            assert release.wait(5)

    thread = Thread(target=lambda: results.append(runner.invoke("first", on_event=on_event)))
    thread.start()
    assert entered.wait(5)
    try:
        original_thread = runner.thread_id
        with pytest.raises(RuntimeError, match="active operation"):
            runner.invoke("second")
        with pytest.raises(RuntimeError, match="active operation"):
            runner.continue_run()
        with pytest.raises(RuntimeError, match="active operation"):
            runner.new_session()
        assert runner.thread_id == original_thread
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert results[0].status == "completed"


def _hitl_payload(name: str = "write", args: dict | None = None) -> dict:
    return {
        "action_requests": [{"name": name, "args": args or {"file_path": "/workspace/note.txt"}}],
        "review_configs": [{"action_name": name, "allowed_decisions": ["approve", "reject"]}],
    }


def _graph_with_tool_calls(calls: list | None = None):
    from types import SimpleNamespace

    return SimpleNamespace(get_state=lambda _config: SimpleNamespace(values={
        "messages": [AIMessage(content="", tool_calls=calls or [])],
    }))


def test_classify_interrupt_accepts_known_protocols() -> None:
    graph = _graph_with_tool_calls([{
        "id": "c1", "name": "write", "args": {"file_path": "/workspace/note.txt"},
    }])
    human = classify_interrupt(
        [{"type": "human_input", "fields": [], "question": "选哪个？"}], graph, {},
    )
    assert human.kind is InterruptKind.WAITING_HUMAN
    assert human.payload["question"] == "选哪个？"

    paused = classify_interrupt([{"type": "pause"}], graph, {})
    assert paused.kind is InterruptKind.PAUSED

    hitl = classify_interrupt([_hitl_payload()], graph, {})
    assert hitl.kind is InterruptKind.WAITING_CONFIRMATION
    assert hitl.pending_tools[0]["toolCallId"] == "c1"
    assert is_valid_hitl_interrupt(_hitl_payload())


def test_classify_interrupt_rejects_unknown_and_malformed() -> None:
    graph = _graph_with_tool_calls()
    with pytest.raises(UnknownInterruptError, match="Unsupported interrupt type"):
        classify_interrupt([{"type": "something_new"}], graph, {})
    with pytest.raises(UnknownInterruptError):
        classify_interrupt([{"action_requests": [{"name": "write", "args": {}}]}], graph, {})
    with pytest.raises(UnknownInterruptError):
        classify_interrupt([{
            "action_requests": [{"name": "write"}],
            "review_configs": [{"action_name": "write", "allowed_decisions": ["approve"]}],
        }], graph, {})
    with pytest.raises(UnknownInterruptError, match="no recognizable payload"):
        classify_interrupt(["not-a-dict"], graph, {})
    assert not is_valid_hitl_interrupt({"action_requests": [{"name": "write", "args": {}}]})


def test_current_interrupt_is_none_without_pending_interrupt() -> None:
    runner = AgentRunner(model=scripted_model([AIMessage(content="done")]), backend=StateBackend())
    assert runner.current_interrupt() is None
    assert runner.invoke("go").status == "completed"
    assert runner.current_interrupt() is None


def test_latest_usage_keeps_last_input_count_after_response_without_usage():
    runner = AgentRunner(model=scripted_model([
        AIMessage(content="first", usage_metadata={"input_tokens": 30, "output_tokens": 5, "total_tokens": 35}),
        AIMessage(content="no usage"),
    ]), backend=StateBackend())
    runner.invoke("first")
    assert runner.latest_usage()["input_tokens"] == 30
    runner.invoke("second")
    assert runner.latest_usage()["input_tokens"] == 30


def test_usage_identity_is_checkpointed_and_preserved_on_cancel():
    runner = AgentRunner(model=scripted_model([
        AIMessage(content="first", usage_metadata={"input_tokens": 0, "output_tokens": 5, "total_tokens": 5}),
    ]), backend=StateBackend())
    runner.invoke("first")
    assert runner.latest_usage()["input_tokens"] == 0
    last = runner.prepared.graph.get_state(runner._thread_config()).values["messages"][-1]
    assert last.response_metadata["deep_agent_model_id"] == runner.configuration.current_model_id
    from agent.sessions.contracts import StopReason
    runner._touch_status(StopReason.ABORTED)
    assert runner.latest_usage()["input_tokens"] == 0


def test_legacy_checkpoint_usage_is_unknown_without_model_identity():
    runner = AgentRunner(model=scripted_model([]), backend=StateBackend())
    runner.prepared.graph.update_state(runner._thread_config(), {"messages": [AIMessage(
        content="legacy", usage_metadata={"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
    )]})
    assert runner.latest_usage() == {}


@pytest.mark.parametrize("input_tokens", [0, 37])
def test_graph_update_without_usage_preserves_current_stream_usage(input_tokens):
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk
    from agent.cli.state import CliState
    runner = AgentRunner(model=scripted_model([]), backend=StateBackend())
    state = CliState()
    callback = runner._run_config(None, state.apply)["callbacks"][0]
    callback.on_llm_start({}, [])
    callback.on_llm_new_token("", chunk=ChatGenerationChunk(message=AIMessageChunk(
        content="", usage_metadata={"input_tokens": input_tokens, "output_tokens": 1, "total_tokens": input_tokens + 1},
    )))
    runner._emit_update_events({"model": {"messages": [AIMessage(content="done")]}}, state.apply)
    assert state.usage["input_tokens"] == input_tokens
    assert runner._context_usage_invalidated is False
    # An empty start or graph update preserves the last reported reading.
    callback.on_llm_start({}, [])
    runner._emit_update_events({"model": {"messages": [AIMessage(content="no usage")]}}, state.apply)
    assert state.usage["input_tokens"] == input_tokens
    assert runner._context_usage_invalidated is False


@pytest.mark.parametrize("error", [TypeError("signature changed"), RuntimeError("bad summary")])
def test_latest_usage_recovers_as_unknown_when_summary_projection_fails(monkeypatch, error):
    import agent.runtime.runner as runner_mod

    runner = AgentRunner(model=scripted_model([AIMessage(content="done", usage_metadata={
        "input_tokens": 37, "output_tokens": 1, "total_tokens": 38,
    })]), backend=StateBackend())
    runner.invoke("hi")
    assert runner.latest_usage()["input_tokens"] == 37
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(runner_mod, "_usage_from_messages", fail)
    assert runner.latest_usage() == {}


def test_decide_tools_mixed_batch_validates_and_preserves_order() -> None:
    runner = AgentRunner(
        model=scripted_model([
            AIMessage(content="", tool_calls=[
                {"id": "a", "name": "write", "args": {"file_path": "/workspace/a.txt", "content": "yes"}},
                {"id": "b", "name": "write", "args": {"file_path": "/workspace/b.txt", "content": "no"}},
            ]),
            AIMessage(content="finished"),
        ]), backend=StateBackend(), thread_id="mixed-batch",
    )
    try:
        assert runner.invoke("write files").status == "waiting_confirmation"
        for decisions in (
            [{"tool_call_id": "a", "decision": "approve"}],
            [{"tool_call_id": "a", "decision": "approve"}] * 2,
            [{"tool_call_id": "stale", "decision": "approve"}],
            [{"tool_call_id": "a", "decision": "invalid"}],
        ):
            with pytest.raises(ValueError):
                runner.decide_tools(decisions)
            assert runner.current_interrupt().kind is InterruptKind.WAITING_CONFIRMATION
        result = runner.decide_tools([
            {"tool_call_id": "b", "decision": "reject", "message": "Leave it absent"},
            {"tool_call_id": "a", "decision": "approve"},
        ])
        assert result.status == "completed"
        assert result.output == "finished"
        files = runner.prepared.graph.get_state(runner._thread_config()).values["files"]
        assert "/workspace/a.txt" in files
        assert "/workspace/b.txt" not in files
    finally:
        runner.close()


def _required_input_runner(*, required=True):
    return AgentRunner(
        model=scripted_model([
            AIMessage(content="", tool_calls=[{
                "id": "required-input", "name": "request_human_input",
                "args": {"reason": "Need input", "question": "Answer?", "fields": [
                    {"id": "answer", "type": "text", "required": required},
                    {"id": "note", "type": "textarea", "required": False},
                ]},
            }]),
            AIMessage(content="Accepted"),
        ]), backend=StateBackend(), thread_id="required-input",
    )


@pytest.mark.parametrize("values", [{}, {"answer": None}, {"answer": ""},
                                  {"answer": " \t\n"}, {"answer": []}, []])
def test_required_human_input_rejects_before_resume_and_can_retry(values):
    from unittest.mock import patch

    runner = _required_input_runner()
    try:
        assert runner.invoke("Ask me").status == "waiting_human"
        state = runner.current_interrupt()
        checkpoint = runner.prepared.graph.get_state(runner._thread_config()).config
        with patch.object(runner, "_resume", wraps=runner._resume) as resume:
            with pytest.raises(ValueError):
                runner.submit_human_input(values)
            resume.assert_not_called()
            assert runner.current_interrupt() == state
            assert runner.prepared.graph.get_state(runner._thread_config()).config == checkpoint
            assert runner.submit_human_input({"answer": "fixed"}).status == "completed"
            assert resume.call_count == 1
    finally:
        runner.close()


@pytest.mark.parametrize("values", [
    {"answer": "yes"}, {"answer": False}, {"answer": "yes", "note": None},
    {"answer": "yes", "note": ""}, {"answer": "yes", "note": " \t\n"},
    {"answer": "yes", "note": []},
])
def test_human_input_optional_empty_and_false_remain_valid(values):
    from unittest.mock import patch

    runner = _required_input_runner()
    try:
        assert runner.invoke("Ask me").status == "waiting_human"
        with patch.object(runner, "_resume", wraps=runner._resume) as resume:
            assert runner.submit_human_input(values).status == "completed"
            assert resume.call_args.args[0]["values"] == values
    finally:
        runner.close()


@pytest.mark.parametrize("values", [{}, {"answer": None}, {"answer": ""},
                                  {"answer": " \t\n"}, {"answer": []}])
def test_human_input_all_optional_can_be_omitted_or_empty(values):
    runner = _required_input_runner(required=False)
    try:
        assert runner.invoke("Ask me").status == "waiting_human"
        assert runner.submit_human_input(values).status == "completed"
    finally:
        runner.close()


def test_runner_cancels_running_execute_tool(tmp_path) -> None:
    """C08: cancelling a long execute still kills it and ends the run promptly."""
    import threading
    import time

    marker = tmp_path / "started"
    backend = HostCommandBackend(tmp_path)
    prepared = create_agent(model=scripted_model([
        AIMessage(content="", tool_calls=[{"id": "long-exec", "name": "execute",
                                           "args": {"command": f"touch {marker}; sleep 60"}}]),
        AIMessage(content="unused"),
    ]), backend=backend, skills=[])
    runner = AgentRunner(prepared=prepared, thread_id="exec-cancel")
    try:
        assert runner.invoke("run").status == "waiting_confirmation"
        results = []
        worker = threading.Thread(target=lambda: results.append(runner.approve_tool("long-exec")))
        worker.start()
        deadline = time.monotonic() + 10
        while not marker.exists():
            assert time.monotonic() < deadline
            time.sleep(0.02)
        started = time.monotonic()
        runner.request_cancel()
        worker.join(5)
        assert not worker.is_alive() and time.monotonic() - started < 5
        assert results[0].status == "cancelled"
    finally:
        runner.close()


def test_model_stream_cancelled_without_cancel_request_is_a_failure() -> None:
    from agent.models.stream_lifecycle import ModelStreamCancelled

    class StoppedModel(type(scripted_model([]))):
        def _generate(self, *args, **kwargs):
            raise ModelStreamCancelled("stopped by someone else")

    runner = AgentRunner(model=StoppedModel(messages=iter([])), backend=StateBackend(), thread_id="not-cancel")
    try:
        events = []
        result = runner.invoke("hello", on_event=events.append)
        assert result.status == "failed"
        assert "stopped unexpectedly" in result.error
        assert [event.type for event in events if event.type.startswith("run_")][-1] == "run_failed"
    finally:
        runner.close()


@pytest.mark.parametrize("api", ["chat_completions", "responses"])
def test_http_errors_stay_failures_and_respect_retry_budget(api) -> None:
    from agent.models.profile import ModelProfile
    from tests.model_stream_server import ScriptedSSEServer

    with ScriptedSSEServer(api, []) as server:
        settings = Settings(llm_profiles=(ModelProfile("local/e", "e", base_url=server.base_url, api=api),),
                            llm_default="local/e")
        runner = AgentRunner(settings=settings, backend=StateBackend(), thread_id="http-error")
        try:
            result = runner.invoke("hello")
        finally:
            runner.close()
    assert result.status == "failed"
    # One streaming budget: the original request plus five retries.
    assert len(server.errors) == 6


def test_run_started_carries_the_user_question() -> None:
    from langchain_core.messages import HumanMessage

    from agent.runtime.runner import _user_turn_text
    from agent.subagents.notifications import notification_message

    events = []
    runner = AgentRunner(
        prepared=create_agent(
            model=scripted_model([AIMessage(content="done")]),
            backend=StateBackend(),
            skills=[],
        ),
    )
    try:
        runner.invoke("fix the parser", on_event=events.append)
    finally:
        runner.close()
    started = next(event for event in events if event.type == "run_started")
    assert started.content == "fix the parser"
    notice = notification_message({
        "run_id": "r", "tool_call_id": "t", "status": "completed", "content": "background done",
    })
    assert _user_turn_text({"messages": [notice]}) == ""
    assert _user_turn_text({"messages": [HumanMessage(content="hello"), notice]}) == "hello"
    assert _user_turn_text(None) == ""
