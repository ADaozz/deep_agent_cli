"""Public task cards show delegation and final results, never child internals."""
from contextlib import closing
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from deepagents.backends import StateBackend
import pytest

from agent.cli.previews import build_task_preview
from agent.cli.rendering import _tool_status_marker, render_transcript
from agent.cli.state import CliState, ToolBlock
from agent.cli.display import UiDisplayLimits
from agent.runtime.runner import AgentRunner
from agent.runtime.contracts import RunEvent
from agent.sessions.store import SessionStore
from agent.sessions.transcript import messages_to_transcript
from tests.cli_support import plain, with_painted_app
from tests.conftest import scripted_model


def start(state, identifier, description):
    state.apply(RunEvent(type='tool_started', name='start_task', tool_call_id=identifier,
                         arguments={'description': description}))


@pytest.mark.parametrize('scheduler_first', [False, True])
def test_counter_tracks_cards_when_scheduler_and_tool_events_arrive_separately(scheduler_first):
    state = CliState()
    state.apply(RunEvent(type='run_started'))

    def assert_count(expected):
        assert state.subagent_count == expected
        assert plain(render_transcript(state, 100)).count('Running SubAgent') == expected

    start(state, 'a', 'First task')
    assert_count(1)
    state.apply(RunEvent(type='subagents_changed', result={'count': 1}))
    start(state, 'b', 'Second task')
    assert_count(2)
    state.apply(RunEvent(type='subagents_changed', result={'count': 2}))
    for identifier, remaining in [('a', 1), ('b', 0)]:
        events = [
            RunEvent(type='subagents_changed', result={'count': remaining}),
            RunEvent(
                type='tool_completed', name='start_task', tool_call_id=identifier, content='Result',
                artifact={"mode": "sync", "status": "completed", "run_id": identifier, "result": "Result"},
            ),
        ]
        if not scheduler_first:
            events.reverse()
        expected = remaining + 1
        for event in events:
            state.apply(event)
            if event.type == 'tool_completed':
                expected = remaining
            assert_count(expected)
    # Late/replayed runtime events cannot revive a completed card's count.
    state.apply(RunEvent(type='subagents_changed', result={'count': 2}))
    assert_count(0)


@pytest.mark.parametrize('terminal_event', ['run_completed', 'run_failed', 'run_cancelled', 'interaction_requested'])
def test_counter_settles_with_cards_on_parent_terminal_event(terminal_event):
    state = CliState()
    state.apply(RunEvent(type='run_started'))
    start(state, 'a', 'First task')
    start(state, 'b', 'Second task')
    state.apply(RunEvent(type=terminal_event))
    assert state.subagent_count == 0
    assert 'Running SubAgent' not in plain(render_transcript(state, 100))


def test_counter_ignores_other_tools_duplicate_starts_and_failed_delegations():
    state = CliState()
    start(state, 'a', 'Task')
    start(state, 'a', 'Task')
    state.apply(RunEvent(type='tool_started', name='read', tool_call_id='file'))
    assert state.subagent_count == 1
    state.apply(RunEvent(type='tool_completed', tool_call_id='a',
                         content='Subagent failed: Subagent concurrency limit reached'))
    assert state.subagent_count == 0
    start(state, 'b', 'Another task')
    assert state.subagent_count == 1
    state.clear()
    assert state.subagent_count == 0


def test_parallel_tasks_update_separately_and_keep_running_spinner(monkeypatch):
    state = CliState()
    state.apply(RunEvent(type='run_started'))
    start(state, 'a', 'Fix median3')
    start(state, 'b', 'Fix is_leap_year')
    state.apply(RunEvent(type='subagents_changed', result={'count': 2}))
    text = plain(render_transcript(state, 100))
    assert text.count('Running SubAgent') == 2
    assert 'Fix median3' in text and 'Fix is_leap_year' in text
    assert 'Explored' not in text
    first, second = state.blocks
    state.apply(RunEvent(
        type='tool_completed', name='start_task', tool_call_id='a', content='All median tests passed',
        artifact={"run_id": "a", "mode": "sync", "status": "completed", "result": "All median tests passed"},
    ))
    state.apply(RunEvent(type='subagents_changed', result={'count': 1}))
    assert state.blocks[0] is first and state.blocks[1] is second
    assert first.status == 'completed' and second.status == 'running'
    assert first.output == 'All median tests passed' and second.output == ''
    text = plain(render_transcript(state, 100))
    assert text.count('Running SubAgent') == 1 and 'All median tests passed' in text
    assert '└ result' not in text
    assert state.subagent_count == 1
    from agent.cli.theme import DEFAULT_THEME, to_rich_style

    running_color = to_rich_style(DEFAULT_THEME.tokens.status_running)
    completed_color = to_rich_style(DEFAULT_THEME.tokens.status_completed)
    monkeypatch.setattr('agent.cli.rendering._spinner_tick', lambda: 0)
    assert _tool_status_marker('running') == ('⠋', running_color)
    monkeypatch.setattr('agent.cli.rendering._spinner_tick', lambda: 1)
    assert _tool_status_marker('running') == ('⠙', running_color)
    assert _tool_status_marker('completed') == ('•', completed_color)


@pytest.mark.parametrize('status,card_status', [
    ('completed', 'completed'),
    ('failed', 'error'),
    ('cancelled', 'cancelled'),
])
def test_runner_and_history_share_structured_task_status(status, card_status):
    calls = [AIMessage(content='', tool_calls=[{'id': 'd', 'name': 'start_task', 'args': {
        'description': 'Fix median3'}}])]
    payload = {"run_id": "abc", "mode": "sync", "status": status, "result": "median reviewed"}
    message = ToolMessage(content=json.dumps(payload), artifact=payload, tool_call_id='d', name='start_task')
    runner = AgentRunner(model=scripted_model([]), backend=StateBackend())
    state = CliState()
    events = []
    def emit(event):
        events.append(event)
        state.apply(event)
    try:
        runner._emit_update_events({'model': {'messages': calls}}, emit)
        runner._emit_update_events({'tools': {'messages': [message]}}, emit)
        card = state.blocks[0]
        assert isinstance(card, ToolBlock) and card.status == card_status
        assert events[-1].name == 'start_task' and events[-1].is_error is False
        restored = CliState()
        restored.load_transcript(messages_to_transcript([*calls, message]))
        other = restored.blocks[0]
        assert (other.name, other.arguments, other.output, other.status, other.is_error) == (
            card.name, card.arguments, card.output, card.status, card.is_error)
        rendered = plain(render_transcript(state, 100))
        assert plain(render_transcript(restored, 100)) == rendered
        if card_status == 'completed':
            assert '— failed' not in rendered and '— cancelled' not in rendered
        if card_status == 'error':
            assert '— failed' in rendered
    finally:
        runner.close()


def test_long_result_folds_tail_and_control_o_expands_full_text():
    output = '\n'.join(f'line {n}' for n in range(40))
    def scenario(app):
        app.state.clear()
        start(app.state, 'd', 'Fix median3')
        app.state.apply(RunEvent(
            type='tool_completed', name='start_task', tool_call_id='d', content=output,
            artifact={"mode": "sync", "status": "completed", "run_id": "d", "result": output},
        ))
        limits = UiDisplayLimits(tail_lines=3)
        collapsed = plain(render_transcript(app.state, 100, limits=limits))
        assert 'Ctrl+A to expand' in collapsed and 'line 0' not in collapsed
        assert 'line 39' in collapsed and app.state.blocks[0].output == output
        assert '└ result' not in collapsed
        binding = next(b for b in app.bindings.bindings if b.keys == ('c-a',))
        binding.handler(None)
        expanded = plain(render_transcript(app.state, 100, limits=limits))
        assert app.state.tasks_expanded
        assert 'line 0' in expanded and 'line 39' in expanded
        assert 'output lines hidden' not in expanded
    with_painted_app('task-result-expand', scenario, lines=0)


@pytest.mark.parametrize('event,status', [('run_cancelled', 'cancelled'), ('run_failed', 'error'), ('run_completed', 'interrupted')])
def test_unfinished_tasks_keep_description_without_fabricating_results(event, status):
    state = CliState()
    start(state, 'd', 'Fix median3')
    state.apply(RunEvent(type=event, content=''))
    card = state.blocks[0]
    assert card.status == status and card.output == ''
    text = plain(render_transcript(state, 100))
    assert 'Fix median3' in text and 'Running SubAgent' not in text
    assert '└ result' not in text
    if status == 'cancelled':
        assert 'cancelled' in text


def test_title_is_bounded_single_line_and_preserves_delegation():
    from prompt_toolkit.utils import get_cwidth
    from agent.cli.rendering import _subagent_title

    description = 'Fix\n  median3\t' + 'details ' * 40
    block = ToolBlock('d', 'start_task', {'description': description})
    preview = build_task_preview(block)
    assert preview.target == description
    assert '\n' not in preview.summary
    assert block.arguments['description'] == description

    # Direct shared renderer keeps bounded single line within max_width.
    for max_width in (44, 64, 96):
        title = _subagent_title('running', preview.target, max_width=max_width).plain
        assert '\n' not in title
        assert title[1] == ' '
        assert title[2:].startswith('Running SubAgent · Fix median3 ')
        assert title.endswith('…')
        assert get_cwidth(title) <= max_width

    # Rendered root card stays strictly single-line with long description across widths.
    for width in (48, 64, 100):
        state = CliState()
        start(state, 'd', description)
        all_lines = [line.rstrip() for line in plain(render_transcript(state, width)).splitlines() if line.strip()]
        assert all_lines[0].startswith('DeepAgentCLI') and set(all_lines[1]) == {'─'}
        lines = all_lines[2:]
        assert len(lines) == 1
        assert lines[0].endswith('…')
        assert get_cwidth(lines[0]) <= width - 2
        assert state.blocks[0].arguments['description'] == description

    # Short description renders in full without ellipsis.
    short_state = CliState()
    start(short_state, 's', 'Fix median3')
    short_lines = [line.rstrip() for line in plain(render_transcript(short_state, 80)).splitlines() if line.strip()][2:]
    assert len(short_lines) == 1
    assert short_lines[0].endswith('Running SubAgent · Fix median3')
    assert '…' not in short_lines[0]


def test_subagent_title_cjk_status_suffixes_and_nested_tree_stay_single_line():
    from prompt_toolkit.utils import get_cwidth

    mixed = '分析并修复中文长任务描述与 English mixed tokens ' * 6
    # Background + terminal suffixes keep markers, prefix, background tag, and status suffix intact.
    for width in (58, 80, 120):
        for status, is_error, bg, expected_suffix in (
            ('running', False, True, ' · background'),
            ('error', True, True, ' · background — failed'),
            ('cancelled', True, False, ' — cancelled'),
            ('interrupted', False, False, ' — interrupted (completion unconfirmed)'),
        ):
            state = CliState()
            args = {'description': mixed, 'run_in_background': bg} if bg else {'description': mixed}
            state.blocks.append(ToolBlock(
                tool_call_id='bg-long', name='start_task', arguments=args,
                status=status, is_error=is_error,
            ))
            lines = [line.rstrip() for line in plain(render_transcript(state, width)).splitlines() if line.strip()][2:]
            assert len(lines) == 1, f'expected single line for width={width} status={status}: {lines}'
            line = lines[0]
            assert get_cwidth(line) <= width - 2
            assert ('Running SubAgent · ' if status == 'running' else 'SubAgent · ') in line
            assert line.endswith(expected_suffix)
            assert '…' in line

    # Root and recursive nested subtasks use the exact same single-line truncation behavior.
    state = CliState()
    start(state, 'root-call', mixed)
    _task_update(state, run_id='r1', parent_run_id='root', depth=1, description=mixed, tool_call_id='root-call')
    _task_update(
        state, run_id='r2', parent_run_id='r1', depth=2,
        description='二级中文子任务：' + mixed, tool_call_id='c2', status='failed',
    )
    _task_update(
        state, run_id='r3', parent_run_id='r2', depth=3,
        description='三级递归子任务：' + mixed, tool_call_id='c3', status='running',
    )
    for width in (60, 90):
        lines = [line.rstrip() for line in plain(render_transcript(state, width)).splitlines() if line.strip()][2:]
        assert len(lines) == 3, f'root + 2 nested subtasks must render as 3 lines at width={width}: {lines}'
        assert all(get_cwidth(line) <= width - 2 for line in lines)
        assert 'Running SubAgent · ' in lines[0] and lines[0].endswith('…')
        assert '└ ' in lines[1] and 'SubAgent · 二级中文子任务' in lines[1] and lines[1].endswith('… — failed')
        assert '└ ' in lines[2] and 'Running SubAgent · 三级递归子任务' in lines[2] and lines[2].endswith('…')
        # Deeper child starts further right due to tree indentation.
        assert lines[2].index('Running SubAgent') > lines[1].index('SubAgent') > lines[0].index('Running SubAgent')
        assert state.blocks[0].arguments['description'] == mixed


def test_resume_persists_independent_tasks_and_unfinished_description(tmp_path):
    path = tmp_path / 'sessions.sqlite3'
    calls = AIMessage(content='', tool_calls=[{'id': name, 'name': 'start_task', 'args': {
        'description': f'Fix {name}'}} for name in ['a', 'b']])
    with closing(SessionStore(path)) as store:
        runner = AgentRunner(model=scripted_model([]), backend=StateBackend(), session_store=store)
        identifier = runner.thread_id
        runner.prepared.graph.update_state(runner._thread_config(), {'messages': [
            HumanMessage(content='Two independent fixes'), calls,
            ToolMessage(
                content=json.dumps({"run_id": "a", "mode": "sync", "status": "failed", "result": "unavailable"}),
                artifact={"run_id": "a", "mode": "sync", "status": "failed", "result": "unavailable"},
                tool_call_id='a', name='start_task',
            ),
        ]}, as_node='tools')
        runner.close()
    with closing(SessionStore(path)) as store:
        runner = AgentRunner(model=scripted_model([]), backend=StateBackend(), session_store=store)
        try:
            snapshot = runner.switch_session(identifier)
            cards = [b for b in snapshot.transcript if b.kind == 'tool']
            assert len(cards) == 2
            assert cards[0].status == 'error' and 'unavailable' in cards[0].content
            assert cards[1].status == 'interrupted' and cards[1].content == ''
            assert cards[1].arguments['description'] == 'Fix b'
        finally:
            runner.close()


def test_child_internal_tools_and_thinking_do_not_create_main_cards(tmp_path, monkeypatch):
    import agent.bootstrap.factory as factory
    from agent.bootstrap.config import Settings
    from agent.execution.backend import BackendSelection
    from agent.execution.types import ExecutionMode
    backend = StateBackend()
    monkeypatch.setattr(factory, 'select_backend', lambda cfg: BackendSelection(backend, ExecutionMode.SANDBOXED))
    model = scripted_model([
        AIMessage(content='', tool_calls=[{'name': 'start_task', 'id': 'delegate', 'args': {
            'description': 'Inspect isolated file'}}]),
        AIMessage(content='', additional_kwargs={'reasoning_content': 'private child thinking'},
                  tool_calls=[{'name': 'read', 'id': 'private-read', 'args': {'file_path': '/private-child.txt'}}]),
        AIMessage(content='Final child result'), AIMessage(content='Parent final answer'),
    ])
    events = []
    state = CliState()
    def emit(event):
        events.append(event)
        state.apply(event)
    runner = AgentRunner(model=model, settings=Settings(config_dir=tmp_path), on_event=emit)
    runner.request_permission_change('allow')
    try:
        result = runner.invoke('Inspect independent tasks')
        assert result.status == 'completed'
        cards = [b for b in state.blocks if isinstance(b, ToolBlock)]
        assert len(cards) == 1 and cards[0].name == 'start_task'
        assert 'Final child result' in cards[0].output
        assert not any(e.tool_call_id == 'private-read' for e in events)
        text = plain(render_transcript(state, 100))
        assert 'private child thinking' not in text and '/private-child.txt' not in text
        saved = runner.prepared.graph.get_state(runner._thread_config()).values['messages']
        restored = [b for b in messages_to_transcript(saved) if b.kind == 'tool']
        assert len(restored) == 1 and restored[0].name == 'start_task'
    finally:
        runner.close()


def _task_update(state, **fields):
    payload = {
        'run_id': 'a', 'parent_run_id': 'root', 'depth': 1, 'description': '执行与取消链路',
        'status': 'running', 'tool_call_id': 'card-a', 'elapsed_seconds': 1.2,
    }
    payload.update(fields)
    state.apply(RunEvent(type='subagent_update', result=payload))


def test_nested_tasks_update_in_place_and_do_not_finish_the_parent():
    state = CliState()
    state.apply(RunEvent(type='run_started'))
    start(state, 'card-a', '执行与取消链路')
    start(state, 'card-b', '审批与权限链路')
    _task_update(state)
    _task_update(
        state, run_id='a1', parent_run_id='a', depth=2, description='RunController 取消传播',
        tool_call_id='inner-1', elapsed_seconds=0.2,
    )
    _task_update(
        state, run_id='a2', parent_run_id='a', depth=2, description='异步调用与资源回收',
        tool_call_id='inner-2', elapsed_seconds=0.1,
    )
    # Two root cards plus two running children. A closing HTTP stream is not a third source.
    state.apply(RunEvent(type='subagents_changed', result={'count': 9}))
    assert state.subagent_count == 4
    text = plain(render_transcript(state, 120))
    assert 'Running SubAgent · RunController 取消传播' in text
    assert 'Running SubAgent · 异步调用与资源回收' in text
    assert 'general-purpose' not in text and 'tok' not in text and 'tps' not in text
    child = next(line for line in text.splitlines() if 'RunController 取消传播' in line).rstrip()
    parent = next(line for line in text.splitlines() if '执行与取消链路' in line).rstrip()
    # Root card carries disclosure triangle; nested rows reuse the root title with only the tree prefix.
    assert '▾ ' in parent and '▾' not in child and '▸' not in child
    assert child[child.index('Running SubAgent'):] == 'Running SubAgent · RunController 取消传播'
    assert parent[parent.index('Running SubAgent'):] == 'Running SubAgent · 执行与取消链路'
    assert '├ ' in child and '├─' not in child
    assert child.index('Running SubAgent') > child.index('├')
    assert '审批与权限链路' in text and 'RunController 取消传播' in text.split('审批与权限链路')[0]

    _task_update(
        state, run_id='a1', parent_run_id='a', depth=2, description='RunController 取消传播',
        status='completed', elapsed_seconds=0.4,
        result='取消传播已核对',
    )
    assert state.blocks[0].status == 'running' and state.blocks[1].status == 'running'
    assert state.subagent_count == 3
    text = plain(render_transcript(state, 120))
    assert 'SubAgent · RunController 取消传播' in text and 'Running SubAgent · 异步调用与资源回收' in text
    child_done = next(line for line in text.splitlines() if 'RunController 取消传播' in line)
    assert '▾' not in child_done and '▸' not in child_done
    answer = next(line for line in text.splitlines() if '取消传播已核对' in line)
    assert '│' in answer and '├' not in answer
    assert answer.index('取消传播已核对') == text.splitlines()[text.splitlines().index(answer) - 1].index('SubAgent')

    _task_update(
        state, run_id='a2', parent_run_id='a', depth=2, description='异步调用与资源回收',
        status='completed', elapsed_seconds=0.5,
    )
    assert state.blocks[0].status == 'running'
    assert state.subagent_count == 2
    settled = plain(render_transcript(state, 120))
    assert 'SubAgent · RunController 取消传播' in settled and 'SubAgent · 异步调用与资源回收' in settled
    nested_lines = [line for line in settled.splitlines() if '├' in line or '└' in line]
    assert all('▾' not in line and '▸' not in line for line in nested_lines)

    state.apply(RunEvent(
        type='tool_completed', name='start_task', tool_call_id='card-a',
        content='汇总完成，其中引用了 cancelled by user。',
        artifact={
            "mode": "sync", "status": "completed", "run_id": "a",
            "result": "汇总完成，其中引用了 cancelled by user。",
        },
    ))
    parent, other = state.blocks[0], state.blocks[1]
    assert parent.status == 'completed' and not parent.is_error
    assert other.status == 'running'
    done = plain(render_transcript(state, 120))
    assert '汇总完成' in done and '— failed' not in done
    assert '└ result' not in done
    assert 'SubAgent · RunController 取消传播' in done


def test_task_card_leaves_one_blank_line_before_the_next_tool():
    state = CliState()
    start(state, 'a', '隔离')
    folded = '\n'.join(f'line {n}' for n in range(5))
    state.apply(RunEvent(
        type='tool_completed', name='start_task', tool_call_id='a',
        content=folded,
        artifact={"mode": "sync", "status": "completed", "run_id": "a", "result": folded},
    ))
    start(state, 'b', '重绘')
    lines = [line.rstrip() for line in plain(
        render_transcript(state, 80, limits=UiDisplayLimits(tail_lines=3)),
    ).splitlines()]
    last = max(index for index, line in enumerate(lines) if 'line 4' in line)
    blanks = 0
    for line in lines[last + 1:]:
        if line:
            break
        blanks += 1
    assert blanks == 1
    assert '重绘' in lines[last + 1 + blanks]
    assert 'line 0' not in '\n'.join(lines) and 'line 2' in lines[last - 2]


def test_failed_child_shows_its_reason_on_its_own_row():
    state = CliState()
    start(state, 'card-b', '审批与权限链路')
    _task_update(state, run_id='b', tool_call_id='card-b', description='审批与权限链路', parent_run_id='root')
    _task_update(
        state, run_id='b1', parent_run_id='b', depth=2, description='Ask / Auto 审批',
        tool_call_id='b1-call', status='running', elapsed_seconds=0.2,
    )
    _task_update(
        state, run_id='b2', parent_run_id='b', depth=2, description='Flash 审批与恢复',
        tool_call_id='b2-call', status='failed', reason='model unavailable', elapsed_seconds=0.3,
    )
    assert state.blocks[0].status == 'running' and not state.blocks[0].is_error
    assert state.subagent_count == 2
    text = plain(render_transcript(state, 120))
    assert 'Running SubAgent · Ask / Auto 审批' in text
    assert 'SubAgent · Flash 审批与恢复' in text
    assert '— failed' in text and 'model unavailable' in text
    failed = next(line for line in text.splitlines() if 'Flash 审批与恢复' in line)
    reason = next(line for line in text.splitlines() if 'model unavailable' in line)
    assert '▾' not in failed and '▸' not in failed
    assert '├' not in reason and reason.startswith(' ' * failed.index('SubAgent'))
    # A late progress tick must not reopen the failed row or add it back to the count.
    _task_update(
        state, run_id='b2', parent_run_id='b', depth=2, description='Flash 审批与恢复',
        status='running', tool_call_id='b2-call',
    )
    assert state.subagent_count == 2
    _task_update(
        state, run_id='b1', parent_run_id='b', depth=2, description='Ask / Auto 审批',
        status='completed', tool_call_id='b1-call', elapsed_seconds=0.4,
    )
    assert state.blocks[0].status == 'running'
    assert state.subagent_count == 1
    settled = plain(render_transcript(state, 120))
    nested_settled = [line for line in settled.splitlines() if '├' in line or '└' in line]
    assert all('▾' not in line and '▸' not in line for line in nested_settled)
    assert '— failed' in settled and 'model unavailable' in settled


def test_parent_card_does_not_rewrite_a_running_child():
    state = CliState()
    start(state, 'card-b', '审批与权限链路')
    _task_update(state, run_id='b', tool_call_id='card-b', description='审批与权限链路', parent_run_id='root')
    _task_update(
        state, run_id='b1', parent_run_id='b', depth=2, description='still going',
        tool_call_id='b1-call', status='running',
    )
    state.apply(RunEvent(
        type='tool_completed', name='start_task', tool_call_id='card-b',
        content='parent done',
        artifact={"mode": "sync", "status": "completed", "run_id": "b", "result": "parent done"},
    ))
    child = state.subagent_nodes['b1']
    assert state.blocks[0].status == 'completed'
    assert child.status == 'running'
    text = plain(render_transcript(state, 120))
    assert 'Running SubAgent · still going' in text
