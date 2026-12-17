# 作为 Python 库使用

`agent` 包可以脱离终端界面使用。这是在其他 Python 程序中复用运行核心的方式。公开 API 在第一个稳定版之前可能变化。

## 导入方式

应用级类型和工厂函数从根包导入：

```python
from agent import AgentRunner, ModelProfile, RunEvent, create_agent
```

配置加载使用 `from agent.bootstrap.config import Settings`。需要直接引用领域模块时，参见 [领域模块与接口](domain-design.md#模块与接口)。

## 基本用法

```python
from agent import AgentRunner, create_agent
from agent.bootstrap.config import Settings

settings = Settings.load()                 # 读取 ~/.deep-agent/config.yaml 或 DEEP_AGENT_CONFIG
prepared = create_agent(settings=settings)
runner = AgentRunner(
    prepared=prepared,
    settings=settings,
    on_delta=lambda kind, text: print(text, end=""),
    on_event=print,
)
result = runner.invoke("列出项目工作区下的文件")
print(result.status, result.output)
runner.close()
```

注意：

- `create_agent()` 不会自动读取配置文件，也不会读取 `mcp.json`。不传 `settings` 时使用代码内默认值（`http://localhost:8000/v1`，模型 `qwen3.5-plus`）。需要与 CLI 一致时显式传入 `Settings.load()`。要使用 MCP，自行构造 `MCPManager`，`load()` 后传给 `create_agent(mcp=manager)` 或 `AgentRunner(mcp_manager=manager)`。根级 `enabled` 为 `false` 或存在配置错误时不注入 `MCPMiddleware`，工具表与未传入 manager 相同。MCP 连接在宿主进程中建立，不进入 Bubblewrap。
- 默认模板中的工具挂载来自配置文件；直接构造 `Settings()` 或 `SandboxConfig()` 不会自动添加这些条目，也不做工具链发现。NVM 版本、Cargo / Rustup、浏览器缓存及 PATH 由调用方配置，见 [默认工具挂载](configuration.md#默认工具挂载)。
- 不传 `backend` 时与 CLI 一样做沙箱预检，失败时抛出 `SandboxUnavailableError`。Bubblewrap 是必需的。
- 不传 `session_store` 时，会话只保存在内存中。持久化可参考 `agent/cli/main.py` 中的 `create_runner()`。
- `AgentRunner` 同一时间只允许一个操作；并发调用会抛出 `RuntimeError`。

## 上下文预算与手动压缩

在上例的 `runner.close()` 之前，`context_budget()` 返回当前请求预算。调用 `compact_context()` 前应等待本轮结束，处理完审批、补充输入和排队消息。

```python
budget = runner.context_budget()
print(budget.estimated_input_tokens, budget.available_input_tokens)
result = runner.compact_context(instructions="保留失败测试与后续修复计划")
print(result.status, result.summarized_count, result.file_path)
```

默认 `force=True`，手动压缩无需达到自动阈值。摘要模型与长度由 [`agent.compaction`](configuration.md#agent-说明agent) 控制。原始历史和结构化任务状态的处理见[架构说明](architecture.md#上下文管理压缩与溢出恢复)。

## SubAgent 委派

与 CLI 使用同一套 `settings.subagents` 配置，在 `auto` 或 `allow` 权限下提供原生同步 `start_task` 和后台委派工具（`subagents.background`）。
`create_agent` 和 `AgentRunner` 默认使用 `ask`，此时不提供委派；需要委派时向 `create_agent` 传入 `permission_mode="auto"` 或 `"allow"`，或调用 `runner.request_permission_change(...)`。
若只用 `create_agent` 恢复曾用过 Auto 的 Ask 会话，须传入同一 `thread_id`（及该会话的 Checkpointer），才会安装 Auto 重放防护；省略时按普通 Ask 构建。`AgentRunner` 会在绑定会话后自动对齐。
只有问题能分解为多个独立、互不干扰的子问题时，主 Agent 才应派生 SubAgent。
共享工作区不会自动隔离文件修改；存在依赖或修改冲突的步骤由主 Agent 顺序处理。

子任务复用工厂图和已验证的 Backend/Pool，不创建新的 Runner；每父节点默认直接子并发 4、全树累计最多 10、最多两层 SubAgent 嵌套（均与用户配置取最小），超限立即返回错误。
`AgentRunner` 的单操作限制仍然有效，不能通过并发调用同一 Runner 的 `invoke()` 派生任务。
子任务使用独立上下文和主任务的权限模式，不装载 MCP、调用方的 `extra_tools` 或人工输入；深度上限内可同步嵌套委派；
显式注入的 `CUSTOM` Backend 没有已验证沙箱身份，只能使用 `ask`，因此也没有委派。主任务取消及 Runner 关闭会传播到关联子任务。

默认模型 Profile 继承主模型，思考强度 `default/null` 使用子模型原生默认；独立客户端在任务结束后关闭。
直接注入的自定义 `BaseChatModel` 保留原对象，强度覆盖需显式指定子模型 Profile。
执行摘要独立持久化且按父会话隔离，只精确替换已知密钥；完整配置与查询工具见 [SubAgent 配置](configuration.md#subagent-委派)。

后台任务可以比启动它的 `invoke()` 活得更久。运行期间到达的结果会在下一个模型边界自动注入；
`invoke()` 返回后才完成的任务会发出 `subagent_finished` 事件并把结果留在通知队列中，调用方需要自行取回：

```python
result = runner.invoke("...")
# 收到 subagent_finished 事件后，或在合适的时机：
followup = runner.deliver_notifications()   # 没有可送达的结果或存在待处理中断时返回 None
```

`runner.tasks.background_count` 返回仍在运行的后台任务数，`runner.tasks.cancel_all()` 只取消后台任务，`runner.secrets` 与 `runner.executions` 分别提供会话绑定的凭据与交互进程端口；
`request_cancel()`、新建或切换会话以及 `close()` 也会取消后台任务。空闲时的事件通过构造 Runner 时传入的 `on_event` 送达。

## 处理中断

`invoke()` 返回的 `RunResult.status` 可能是：

| 状态 | 含义与继续方式 |
|---|---|
| `completed` | 正常结束，回答在 `result.output` |
| `failed` | 出错，原因在 `result.error` |
| `cancelled` | 被 `request_cancel()` 取消，本轮在取消生效前未产生最终回答；若无法确认模型请求已关闭，`result.error` 非空。最终回答已写入 checkpoint 后才到达的取消不改变 `completed` |
| `waiting_confirmation` | 等待审批：`runner.approve_tool(tool_call_id)` 或 `runner.reject_tool(tool_call_id, message)`；待审批调用在 `result.pending_tool_calls` |
| `waiting_human` | 等待回答：`runner.submit_human_input(values)`；问题在 `result.human_input`。只有自由文本框时传 `{"text": "..."}`，有字段时按字段 `id` 传值 |
| `paused` | 已暂停：`runner.continue_run()` |
| `runtime_config_boundary` | 停在排队的模型 / 权限切换处：`runner.resume_runtime_config()` |

当前中断也可以通过 `runner.current_interrupt()` 查询。

一批工具需要分别批准或拒绝时，使用 `runner.decide_tools(decisions)`，每项包含 `tool_call_id`、`decision`（`approve` / `reject`）及可选的拒绝 `message`。必须覆盖每个待审批调用且不能重复；整个批次在一次恢复操作中提交。

运行中可以从其他线程调用 `runner.steer(text)`、`runner.follow_up(text)`、`runner.request_pause()`、`runner.request_cancel()`。

## 事件

`on_delta(kind, text)` 接收流式的思考与回答增量。`on_event(RunEvent)` 接收结构化事件，不含 ANSI 序列或终端宽度信息。

原生 `start_task` 的开始和完成事件可用于构建独立任务卡片。同步结果和后台终态都带结构化 `status`。历史恢复读取任务日志里的 start 与 finish，不根据通知正文推断。

`subagent_finished` 事件在后台任务结束时发出，可能发生在没有运行的空闲期间：`content` 是最终结果或失败/取消说明，
`result` 包含 `run_id`、`tool_call_id`、`status`（`completed` / `failed` / `cancelled`）和父会话 ID。
`start_task` 且 `run_in_background=true` 的 `tool_completed` 只表示启动成功，不代表任务完成。

`subagents_changed` 事件的 `result["count"]` 是实际运行数量（同步与后台合计）。子任务不采集 Token、TPS、TTFT 或压缩状态，思考、中间回答和内部工具调用不进入主界面。模型增量、思考和原始工具输出不写入摘要，也不转发给主 Runner 的流式回调。摘要仅记录起止、工具操作与状态、耗时及有界最终结果；正常 task 最终结果返回保持完整。

`execute` 的 `tool_completed` 事件中，`result` 包含 `exit_code`、`truncated`、`host_log_path`、`agent_log_path`、`termination_reason`；`content` 是发给模型的文本。所有工具的 `ToolMessage.artifact` 原样放在 `RunEvent.artifact` 中。`execute` / `write_stdin` 的 artifact 还包含本次调用的原始增量输出 `output` 和统一截断元数据，TUI 实时展示与历史恢复直接使用这些结构化字段，不从模型可见的 `content` 反解。

## 自定义工具与审批

```python
from agent import create_agent
from agent.tools.examples import build_example_tools

prepared = create_agent(
    extra_tools=build_example_tools(),           # 示例：只读的 lookup_docs
    interrupt_on={"my_side_effect_tool": True},  # 有副作用的自定义工具需显式加入审批
)
```

- `interrupt_on` 与 `ask` 模式的内置规则合并；与内置规则冲突时抛出 `ValueError`。
- 工具抛出的异常不会自动重试，以免重复产生副作用。
- `instructions="..."` 覆盖配置中的 `agent.instructions`；`skills=[...]` 指定 Skills 来源。
- 自定义模型通过 `model=` 传入。只有 `ChatOpenAI` 子类或声明了 `materializes_attachment_refs = True` 的模型支持图片附件。

## 会话

- `runner.list_sessions()`、`runner.new_session()`、`runner.switch_session(id)`。
- `SessionInfo.summary` 为可选中文摘要，与真实 `id` 分开保存。没有摘要时，展示层应回退为 ID。
- CLI 收到新会话的第一条用户提问时立即在后台生成摘要，与主任务并行。使用配置模型客户端且启用持久化存储的 Runner，其 `session_summary_requested` 事件的 `result` 是 `agent.sessions.summary.SessionSummaryRequest`，包含绑定的 thread_id、脱敏限长的第一轮用户提问、该轮模型 ID。库调用方可自行订阅；Runner 本身不会额外调用模型。摘要生成不属于对话 checkpoint。
- 目标会话被其他进程持有时，`switch_session` 抛出 `SessionLockBusyError`。
- 切换会话前需要先用 `runner.take_unapplied_messages()` 取回未生效的 steering / follow-up，否则抛出 `RuntimeError`。
- 主 Agent 的人工输入仅使用 `request_human_input`；会话目录初始化时补齐可选摘要列，不支持的数据库结构会明确报错。
