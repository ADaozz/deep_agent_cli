# Harness 架构

`deep_agent_cli` 使用 Deep Agents 和 LangGraph 执行 Agent 图。Harness 负责将模型、工具、工作区、人工干预、沙箱、会话和终端界面组织成可控制、可恢复的运行系统，不另行实现推理循环。使用入口是交互式 CLI；嵌入其他 Python 程序时走 [Python API](library.md)。

本文描述当前实现与扩展边界。配置与专题机制见 [文档总览](README.md)、[沙箱与权限](sandbox.md)、[交互式命令执行](execution.md)、[安全凭据管理](secrets.md)、[SubAgent 委派](subagents.md) 与 [Python API](library.md)。

代码按领域目录组织；状态归属、依赖约束和模块接口见 [领域设计](domain-design.md)。

## 职责与设计约束

Harness 的职责包括图装配、运行控制、工具审批、命令隔离、状态持久化和终端事件转换。其中有几个需要始终分开的概念：

- 模型提出工具调用，Harness 按既定策略决定是否执行，以及在哪里执行。
- 权限模式决定调用前是否审批；沙箱决定执行进程能访问的资源。提示词、`AGENTS.md` 和工具描述不承担操作系统安全边界。
- 不同模型工具可以共享执行资源。`execute` 按有网和无网实例复用沙箱，并保留自己的参数、输出与审批语义。
- 取消不回滚已经发生的文件写入或外部副作用；Worker 失效不自动重放正在执行的命令。
- 同一 Runner 的模型、权限切换及新建、切换对话会话复用沙箱；文件系统模式变化或关闭 Runner 时清理沙箱。

本地 `start_task` 统一隔离 SubAgent 的同步与后台委派；只有问题可分解为多个独立、互不干扰的子问题时才应派生。没有容器编排、CPU、内存、磁盘或进程数的硬配额。MCP 工具在宿主进程中执行，不进入 Bubblewrap；沙箱权限模式不决定某个 MCP 服务是否可信。

## 分层

文件与进程是两条不同的访问通路：普通文件工具在宿主 Python 进程中通过 Backend 访问授权路径；Shell 命令在 Bubblewrap 或已连接的远程 SSH 环境中运行。模型工具表不包含 `grep` 和 `glob`。代码搜索和文件发现通过 `execute` 调用沙箱 `PATH` 上的 `rg`。

| 层 | 实现 | 职责 |
|---|---|---|
| 基础内核 | `agent/core/`、`agent/redaction.py` | 零第三方依赖纯标准库基元：原子写盘、私有运行时目录与 `O_NOFOLLOW` 校验、路径规则、编辑批处理、错误分类、HTTP 环境、进程采样、仓库搜索与精确脱敏 |
| 交互入口 | `agent/cli/`（含 `modal_host.py`、`ui_context.py`） | 输入、渲染、可编程弹窗宿主（`ModalHost`）、审批与提问界面；挂载 Lain 侧栏 |
| 运行控制 | `agent/runtime/`（含 `runner.py`、`reconciler.py`） | Run 生命周期、配置协调与类型化端口（`runner.secrets` / `runner.executions` / `runner.tasks`）、中断恢复、取消、steering、统一事件 |
| 子任务 | `agent/subagents/` | 独立图执行、并发许可、取消关联和日志持久化 |
| 图装配 | `agent/bootstrap/factory.py`、`agent/middleware/` | 工具、中间件（含聚合后的 `model_hooks.py` 与薄上下文适配层 `context_management.py`）、Backend 与 Deep Agents 的接线 |
| 上下文管理 | `agent/context/`（含 `policies/`、`compactors/`） | 请求级预算（`budget.py`）、可见投影（`projection.py`）、确定性任务状态账本（`ledger.py`）、历史与工具结果归档（`archive.py`）、溢出恢复（`recovery.py`）、压缩策略与指标统计（`manager.py` / `metrics.py`） |
| 模型适配 | `agent/models/` | API 协议、思考流、工具调用、附件与 usage |
| 工具 | `agent/tools/`、上游文件工具、`agent/mcp/` | Schema、参数校验、结果与 artifact；MCP 在宿主注入 |
| 文件与执行环境 | `agent/execution/` | 工作区真实路径、命名空间、持久 Worker、Pipe/PTY、超时与清理 |
| 远程执行 | `agent/ssh/` | 远程 SSH 工作区连接、远端扩展、文件路由与交互式命令执行 |
| 安全凭据 | `agent/secrets/`、`agent/redaction.py` | 会话内存与 Fernet 持久化存储、作用域与消费者绑定、流式精确脱敏 |
| 会话状态 | `agent/sessions/`（含 `reader.py`） | Checkpoint、只读快照读取、元数据、附件、独占租约、恢复与会话标题 |
| Companion | `agent/companion/` | 侧栏监控、原始事件与统计、独立对话 Worker 与宿主只读 RPC |

核心 Runtime 不依赖终端格式；`RunEvent` 不带 ANSI 样式，由 TUI 转换和展示。

### TUI 展示职责与规范引用

全部工具卡片的标题、状态标记、颜色、树形连接、行号对齐、聚合、折叠与输入区布局统一收敛在 [TUI 展示规范](tui-rendering-spec.md)（唯一规范文档，由 `tests/test_tui_golden_snapshots.py` 锁定回归），本文不再重复维护具体标题或渲染细则。

架构层面的职责划分如下：

- `agent/tools/catalog.py`：维护工具名称与基础分类。
- `agent/cli/previews.py`：根据真实结构化工具状态生成预览语义、标题、统一行号槽宽及聚合数据，不硬编码树形连接符。
- `agent/cli/rendering.py` 与 `agent/cli/highlighting.py`：负责 Rich 渲染、状态标记/颜色、树干连接、折行与语法/Diff 叠色，不重复判断工具业务语义。
- `agent/cli/state.py` 与 `agent/sessions/transcript.py`：共享同一套执行状态投影规则，确保实时事件与历史恢复的卡片状态一致。

## 构图

`factory.build_agent()` 是统一的图装配入口，调用上游 `create_deep_agent()`；`create_agent()` 是便捷入口。`AgentSpec` 描述 instructions、扩展工具、Skills、Backend、沙箱配置和搜索密钥；`PreparedAgent` 保存图、模型、工具注册信息、审批规则、checkpointer、控制器和 SandboxPool 等装配结果。

### 工具注册

| 工具 | 来源与条件 | 默认 `ask` 下的交互 |
|---|---|---|
| `ls`、`read` | Deep Agents 文件系统中间件 | 免审批 |
| `write`、`edit`、`delete` | Deep Agents 文件系统中间件 | 执行前审批 |
| `execute` | Backend 支持命令执行时注册 | 每次审批 |
| `write_stdin` | Backend 支持交互式命令时注册 | 写入/关闭/取消按审批规则；空轮询不视为副作用 |
| `web_search`、`web_fetch` | 配置 `llm.models.deepseek.api_key` 时注册 | 每次审批 |
| `request_human_input` | 仅向主 Agent 注册 | 独立的人工输入中断 |
| `start_task` | 能继续派发、且权限为 `auto` 或 `allow` | 任务正文是 `description`。Root 可传 `run_in_background`；同步子 Agent 只能同步派发 |
| `read_task` | 能继续派发的 Agent，含 `ask` | 列出或查看自己的直接子任务；`include_logs=true` 读取一页日志 |
| `cancel_task` | 仅 Root，含 `ask` | 请求取消一个后台任务。取消请求不表示已经停止 |
| `compact_conversation` | `WorkspaceSummarizationToolMiddleware` | 上下文压缩工具（共享 `ContextManager`，支持可选聚焦 `instructions`） |
| `mcp_list` | 传入已 load 且全局开启的 `MCPManager` 时由 `MCPMiddleware` 注入 | 免审批 |
| `mcp_add`、`mcp_remove`、外部 MCP 工具 | 同上；外部工具名为 `mcp__<服务器>__<远程工具>` | 每次审批 |
| `extra_tools` | 调用方显式注入 | 有副作用的工具需显式加入审批规则 |

网页工具将搜索词或目标 URL 发往 DeepSeek 官方 API。请求由宿主进程发送，独立于 Shell 的网络命名空间。

文件工具由 `WorkspaceFilesystemMiddleware` 提供。它用相同中间件名称替换上游的 `FilesystemMiddleware`，修正 Composite Backend 的执行能力判断，使单独注册的 `execute` 仍对模型可见。注册给模型的文件工具只有 `ls`、`read`、`write`、`edit` 和 `delete`，不包含 `grep` 或 `glob`。

`ls`、`read`、`write`、`edit`、`delete` 的说明通过上游的 `custom_tool_descriptions` 替换为本地版本。上游 `ls` 要求读写文件前几乎总是先列目录，`read` 默认只读 100 行，两者都会让模型多出不必要的调用轮次。本地版本改为：已知路径直接读取，查找文件用 `rg --files`，阅读代码时按需传更大的 `limit`；同轮响应中指向同一 `file_path` 的多个 `edit` 自动合并为单次原子修改（按调用顺序在内存中合并应用，全成功才单次落盘，任一失败则零写盘回滚），而 `write` / `delete` 或与 `edit` 混合的同路径并发仍禁止，不同路径可以并行。调用方传入的 `custom_tool_descriptions` 优先于这些默认值。

主 Agent、同步子 Agent 和后台子 Agent 均经 `agent/bootstrap/factory.py` 的 `build_agent()` 建图。首次建图前，factory 在锁内替换进程级 `deepagents.graph._harness_profile_for_model(model, spec)`。DeepAgents 0.7.35 通过该私有绑定解析模型，公开构造函数没有逐图指定 HarnessProfile 的参数。项目统一返回设置 `general_purpose_subagent.enabled=False` 与 `excluded_middleware={"SummarizationMiddleware"}` 的 HarnessProfile，避免上游默认 `SummarizationMiddleware` 与项目统一的 `ContextManagementMiddleware` 重复挂载，由本地提示词、上下文管理器与工具策略决定行为。ProviderProfile 仍由 SDK 解析。本项目不注册子 Agent 类型，`start_task` 由本地工具直接调用 `SubAgentRuntime`。关闭 `subagents.enabled` 后不提供 `start_task`、`read_task` 或 `cancel_task`。

### 系统与委派提示词

构图时，主 Agent 和子 Agent 按以下顺序组装系统提示词。

1. 加载 `agent/bootstrap/prompts/system.md`，子 Agent 再追加 `subagent.md`。
2. 追加非空的 `agent.instructions`。
3. 自动读取工作区根目录的 `AGENTS.md`。文件不存在、读取发生 I/O 错误或内容全为空白时，回退到配置目录下的 `AGENTS.md`（默认 `~/.deep-agent/AGENTS.md`，全局文件不接受符号链接）。两者不合并，单数 `AGENT.md` 不参与加载。

每次模型调用都会携带已组装的系统提示词。复用同一张图时不会逐轮重读文件，重启或切换模型等触发重新构图后才会读取修改。主 Agent 注入 MCP 工具时追加宿主运行说明，运行时环境快照由中间件随模型调用附加。

`start_task` 的工具描述由 `agent/tools/prompts/delegation.md` 与当前角色适用的 `delegation_root.md` 或 `delegation_sync.md` 组成。当前容量由 `read_task` 返回。Flash 审查使用独立的 `agent/runtime/review.md`。

### SubAgent 委派边界

只有当问题能分解为多个独立、互不干扰的子问题时，主 Agent 才应派生 SubAgent。
这个条件写在 `start_task` 的工具描述里，不负责检测文件冲突，也不构成沙箱安全边界。
子任务共享工作区，依赖前一任务结果或会竞争修改同一文件的步骤应顺序执行。

每次委派由轻量 Runnable 复用统一工厂的图，不创建新的 AgentRunner 或 SessionRuntime。
`mode="isolated"` 仅接收委派描述，使用独立运行 ID、内存 checkpoint 和 RunController；
执行前清空父级隐式回调与配置上下文。每个父 Agent 默认最多 4 个同时运行的直接子任务，全树默认最多 10 个同时存在的子任务（均与用户配置取最小、受宿主硬顶约束），超限立即返回错误；
完成、失败和取消均释放许可。同步 `start_task` 返回 `run_id`、`mode`、`status` 和 `result`。后台启动只返回 `running`，终态稍后写入同一条任务记录。
主 Agent depth 为 0；每次 `start_task` 子代 depth = 父 depth + 1。默认与硬顶均为 `max_subagent_depth: 2`（与用户配置取最小）；达到上限后当前 Agent 仍执行任务但不能再委派。配额由 Root Manager 统一记账；子 Controller 注册到真实父 Agent，取消一级会递归二级。后台委派仅根可发起。日志仅直接父级可读；Flash 证据的 `user_messages` 沿树传递 Root 用户原文。

### 后台委派

同一个 `start_task` 同时承担同步和后台派发。需要结果才能继续时用 `run_in_background=false`，
子任务可以独立进行时用 `run_in_background=true`。同一次模型响应可以同时派发这两种任务，它们并行执行。没有使用上游 `AsyncSubAgentMiddleware`，
它依赖 Agent Protocol 服务器；这里复用同一个 `SubAgentRuntime` 和 `SubAgentManager`，在本进程的后台线程中执行。

- 启动：工具取得一个并发许可（与 `start_task` 共用每父节点 / 全树上限，超限立即返回错误）后启动线程并返回 `run_id`，
  主 Agent 继续推理、调用其他工具或结束本轮回答。执行环境、权限、工具集和 JSONL 日志与同步子任务相同。
- 回传：子任务完成或失败时，结果进入 `RunController` 的独立通知队列，并发出 `subagent_finished` 事件。
  通知队列不是用户输入队列：不会被回收到输入框，不显示为待发送消息，也不阻止会话切换。
- 注入：`SteeringMiddleware` 在 `before_model` 和 `after_agent` 先处理用户 steering，再把通知作为带
  `additional_kwargs["deep_agent_notification"]` 标记的 `HumanMessage` 写入对话；通知不会撤销模型已提议的工具调用。
  图返回后才到达的通知由 `AgentRunner` 的收尾循环作为新一轮继续。
- 空闲唤醒：这是 Runtime 的确定行为。主 Agent 已结束本轮时，TUI 收到 `subagent_finished` 后调用 `AgentRunner.deliver_notifications()` 自动发起新一轮；
  存在待审批或对话框时通知留在队列里，随恢复后的运行在下一个模型边界注入。模型不能选择是否唤醒，也不能通过工具等待结果。
- 取消：父任务取消（Esc）传播到全部后台子任务，主 Agent 空闲时 Esc 也会停止它们；`cancel_task` 只请求停止指定任务，并发名额要等任务真正结束才释放。
  被取消的子任务只更新卡片，不产生通知，也不唤醒主 Agent。
- 会话边界：新建会话、切换到其他会话或关闭 Runner 时取消全部后台任务并丢弃未送达的通知，结果不会进入另一个会话。
- 沙箱模式切换会丢弃沙箱内进程：空闲时若仍有后台任务，切换保持排队；在运行边界应用时，后台子任务正在执行的命令会失败并由子任务自行处理。

主 Agent 与后台子任务同时使用共享工作区，文件冲突仍只靠工具说明约束。进程退出时未完成或未送达的结果不进入 checkpoint，
恢复后对应卡片显示中断，JSONL 日志仍可通过 `read_task` 查看。

子任务共享父级的本地沙箱或 SSH 工作区后端，以主任务的权限模式（`auto` 或 `allow`）执行文件工具、execute、
已配置的网页工具和 Skills；不装载 MCP 或人工输入。在深度上限内可继续同步委派，并可读取自己直接子任务日志。
子任务没有审批入口，所以主 Agent 处于 `ask` 时工厂不注册 `start_task`；`read_task` 和 `cancel_task` 仍然保留。
`auto` 和 `allow` 要求本地沙箱或已连接的 SSH 后端，委派不会落到宿主上。
常规路径独立构造模型客户端，模型 Profile 可继承当前主模型，强度 `default/null` 使用模型原生默认，
显式强度按目标模型校验；关闭子客户端不影响主客户端。自定义注入模型的兼容路径见 [配置参考](configuration.md#subagent-委派)。

父任务取消传播到全部子任务的模型流和命令，单个子任务结束不关闭 Pool。
执行摘要写入受保护配置目录下的独立 JSONL，只记录任务起止、工具启动/完成/错误、
必要的简短模型错误和有界最终回答，不记录模型请求、Token、思考或原始工具输出。
操作描述由结构化参数直接生成，不额外调用模型；文件工具仅记录路径，execute 保留有界命令、
状态、退出码和已有命令日志路径。finish 记录调用数量、总耗时及最多 1,000 字符的最终回答摘要。
正常 task 向主 Agent 返回的最终结果保持完整，失败和取消保留最后的 tool_start 与终态。
已知密钥精确替换集中在 `agent/redaction.py`：收集配置中的模型 `api_key`（替换为 `$llm.models.…` 路径名）以及顶层 `redaction.replacements` 中的字面量（按用户写的展示名原样替换，可不带 `$`）。沙箱 `env_set` / `env_allowlist` 与 MCP `env_passthrough` / bearer 环境值**不**自动登记。按长度降序替换；等长冲突保留先登记的名称。Auto 证据、MCP、子任务日志、审批卡与 Companion 走这一路径，不对自由文本中的 JWT / `sk-` 等形态做正则遮盖。会话标题同样只做命名精确替换，公开网址与本地路径保留。历史数据中的 `[REDACTED]` / `[已隐藏]` 在读取与校验时仍兼容。
主上下文仅接收最终 task 结果，主动调用 `read_task` 才读取自己直接子任务的日志页。
TUI 将运行数量显示在 `Working…` 所在状态行，每个 task 显示独立卡片，按 tool_call_id 关联描述与最终返回结果。进度事件只带任务 ID、直接父节点、描述、深度、状态、耗时和最终结果或失败原因，不带 Token、TPS、TTFT 或压缩状态。思考、中间回答和内部工具调用不进入主界面。子图仍执行上下文压缩，但不记录或展示压缩过程。
后台任务使用同一种卡片：启动工具返回后保持运行状态，由 `subagent_finished` 事件结束；历史恢复时由通知消息回填结果，通知本身不显示为用户消息。
实时与历史恢复复用同一套任务树。终态来自任务记录和日志里的 finish，不根据正文推断。没有 finish 且没有存活记录时显示未确认。具体配置、日志大小和分页限制见 [SubAgent 委派](configuration.md#subagent-委派)。

### Middleware

传给 Deep Agents 的项目中间件按以下顺序排列；上游仍负责自身默认中间件与图执行机制。

| 中间件 | 控制位置与作用 |
|---|---|
| `EditBatchPlanMiddleware` | 最外层（审批之后）识别同批次纯 `edit` 同文件调用并登记原子合并计划 |
| `RuntimeConfigGateMiddleware` | 下一次模型调用前处理待生效的模型/权限切换 |
| `PauseGateMiddleware` | 下一次模型调用前响应暂停 |
| `RecoveryContextMiddleware` | 异常恢复后的首次模型请求附加说明，不写入 checkpoint |
| `EnvironmentContextMiddleware` | 每次模型调用附加当前沙箱的短快照，不写入 checkpoint |
| `CurrentTimeMiddleware` | 每次模型调用按 `ui.timezone` 注入当前日期（`yyyy-mm-dd`）和时区，主 Agent 与 SubAgent 共用，不写入 checkpoint |
| `UsageIdentityMiddleware` | 模型响应进入 checkpoint 前标记来源 |
| `SteeringMiddleware` | 注入运行中指令，必要时撤销尚未执行的工具提议并重新推理 |
| `ToolCancelMiddleware` | 为工具传递可取消上下文 |
| `EditBatchExecuteMiddleware` | 位于审批与取消门禁内层，执行已通过校验并原子预占的同文件 `edit` 合并计划 |
| `ToolArgHintMiddleware` | 为工具参数校验错误提供提示 |
| `WriteOperationMiddleware` | 标记 `write` 是新建还是覆盖 |
| `AttachmentMaterializationMiddleware` | 仅请求模型时将图片引用展开为内容 |
| `WorkspaceFilesystemMiddleware` | 文件工具及组合 Backend 能力适配 |
| `MCPMiddleware` | `mcp.json` 根级 `enabled` 为 true 且 Manager 无配置错误时注入管理工具和已连接服务的工具；全局关闭时不进入中间件列表 |
| `HiddenToolsMiddleware` | 按 `tools.hidden` 从模型请求中过滤工具，不改变审批规则 |
| `ContextManagementMiddleware` | 薄适配层，委托 `agent.context.manager.ContextManager` 执行两阶段确定性裁剪、自动摘要压缩、实时任务状态叠加与统一 `ContextOverflowRecovery` |
| `WorkspaceSummarizationToolMiddleware` | 提供 `compact_conversation` 工具，共享同一 `ContextManager` |

工具名称与基础分类的唯一来源是 `agent/tools/catalog.py`（副作用集合、文件系统有序名、MCP 保留名等）；Ask 的 `interrupt_on` 由 `ask_interrupt_on()` / `host_decision_rule()` 每次新建，避免共享可变 `allowed_decisions`。工具审批通过 `interrupt_on` 交给 Deep Agents HITL，不在各工具内部重复实现审批流程。`auto` 模式下由 `AutoApprovalMiddleware`（`agent/runtime/auto_approval.py` 与 `agent/runtime/approval_policy.py`）先按由 Ask 规则派生的静态规则判断，再把剩余调用交给 Flash 审查授权；被拦截的调用把原因返回给 Agent，仅将 `ask` 交给 HITL；决策与环境指纹写入 Session SQLite。全局关闭 MCP 或未传入 Manager 时，工具表与未配置 MCP 一致。权限可用性、降级文案与 CLI 展示元数据集中在 `permissions.py`。

## 运行与中断

```mermaid
sequenceDiagram
    participant U as TUI
    participant R as AgentRunner
    participant G as LangGraph
    participant T as Tool
    participant S as Checkpoint / Session
    U->>R: invoke(task)
    R->>S: 校验会话租约，标记 pending
    R->>G: graph.stream(durability=sync)
    G->>G: 模型生成回答或工具调用
    opt 工具需要审批
        G-->>R: interrupt
        R-->>U: waiting_confirmation
        U->>R: 批量 approve / reject
        R->>G: Command(resume=decisions)
    end
    opt 执行工具
        G->>T: 调用允许执行的工具
        T-->>G: ToolMessage / artifact
    end
    G-->>R: 状态更新、最终回答或中断
    R-->>U: RunEvent / RunResult
    R->>S: 记录结束原因或待恢复状态
```

`AgentRunner._stream()` 驱动图，使用 `stream_mode=["updates", "values"]` 和 `durability="sync"`。中断分类、消息文本和 `RunEvent` 的构造在 `agent/runtime/events.py`；`RunResult` 与 `RunEvent` 定义在 `agent/runtime/contracts.py` 并由根包 `agent` 导出。Runner 负责运行边界、待生效配置、恢复与后续消息，凭据、交互进程与后台任务操作分别收敛在 `reconciler.py` 的 `runner.secrets` / `runner.executions` / `runner.tasks` 端口。流式回答和思考通过既有流回调转发。`RunController` 仍是取消当前 Run 的唯一入口。

终端侧的所有者也是分开的：`Keymap` 只做按键映射，`InputActionRouter` 决定 Ctrl+C、Esc、Ctrl+D 和 `/exit`，`CliApplication` 执行界面动作，`AppLifecycle` 在离开全屏之后收尾界面任务，`Runner.close()` 才释放 Session 租约。离开 `ACTIVE` 之后不再登记新的 Run、Session 等待或 MCP 操作；已经在跑的工作仍由各自的所有者取消。MCP 的忙闲和工具表发布状态在 `MCPController`，连接和宿主执行仍在 `MCPManager`。`Esc` 取消 Session 等待会回到选择器；CLI 退出只取消等待，不打开选择器。

`RunResult` 的状态包括 `completed`、`failed`、`cancelled`、`waiting_confirmation`、`waiting_human`、`paused` 和 `runtime_config_boundary`。几类中断含义不同：审批是执行前授权；人工输入是 Agent 提问；暂停是用户请求；配置边界用于安全切换模型或权限。它们借助 checkpoint 恢复，但不能互相替代。

### 运行中控制

- `steer(text)` 在模型安全边界介入；模型刚生成但尚未执行的工具提议可以被丢弃，随后重新推理。
- `follow_up(text)` 排在当前任务后执行，不抢占活动工具。
- 暂停和排队的模型/权限修改在下一次模型调用前处理；切到 `allow` 不会自动同意已经等待中的审批。
- 用户追加的消息不被当作工具审批的同意。

`RunController` 按运行代际隔离取消信号，也处理已经调度但尚未 `begin_run` 的取消。取消会关闭模型流、请求图停止，并通知活动工具。`execute` 最终终止本条命令的进程组，正常情况下保留持久沙箱。

最终回答已经 checkpoint 后到达的取消，不把完成结果改写为取消。文件写入、外部请求等已经发生的副作用不会回滚；失败后需要核对 checkpoint 与实际工作区状态。

## 权限与执行模式

| 概念 | 决定什么 | 实现位置 |
|---|---|---|
| `ask` / `auto` / `allow` | 工具调用前是否审批 | `agent/tools/catalog.py`（工具分类）、`agent/runtime/permissions.py`（可用性与 interrupt_on）、Deep Agents HITL |
| `SANDBOXED` / `REMOTE_SSH` / `CUSTOM` | 进程在哪里运行、由谁隔离 | Backend 选择与沙箱配置 |
| `restricted` / `full-access` | 沙箱文件系统可见范围 | `SandboxConfig.mode` 与 Bubblewrap 挂载 |
| `execute.network` | 选择有网或无网实例，受权限模式约束 | execute、网络上下文与 SandboxPool |

`ask` 默认审批文件修改、每次 `execute`、每次 `web_search` 和 `web_fetch`，以及宿主 MCP 工具和 `mcp_add` / `mcp_remove`。`ls`、`read`、`mcp_list` 等只读查询免审批；通过 `execute` 调用 `rg` 的代码搜索仍需审批。`allow` 可在 `SANDBOXED` 或 `REMOTE_SSH` 下启用。在本地沙箱中，所有 execute 使用有网实例，即使参数为 `network=false`。`ask` 下的 `execute(network=true)` 仍需审批，获批后进入有网实例。

找不到 `bwrap` 时启动失败，没有宿主机执行回退。`CUSTOM` 由调用方注入的 Backend 决定资源边界。`restricted` 与 `full-access` 只改变文件系统挂载，不改变审批，也不提权。`/sandbox` 在下一次模型调用前更换挂载并关闭当前会话的两个沙箱；模式不写入会话库，恢复会话时回到配置文件中的 `sandbox.mode`。

## Backend 与路径

`WorkspaceCompositeBackend` 将模型看到的路径路由到授权根。工作区路径是宿主目录的真实绝对路径。路由在 Backend 初始化时固定，运行中不能新增挂载：

以下以工作区 `/mnt/d/test` 为例。两种模式使用同一条真实路径。

- `/mnt/d/test` → 工作区。普通文件操作由其 `FilesystemBackend` 能力在宿主执行；命令经 `BubblewrapBackend` 启动。
- `/skills` → 可写 Skills Backend，使用 `~/.deep-agent/skills/`（目录不存在时创建）。
- `sandbox.extra_read_write_mounts` 与 `extra_read_only_mounts` 的目标 → 对应宿主目录或单个文件。目录复用 `FilesystemBackend`；只读目录在写入前拒绝；单文件只匹配该路径。
- `restricted` 下，工作区、`/skills` 和声明挂载之外的路径 → 拒绝访问。`/home` 与 `/tmp` 不作为文件工具路径，命令通过沙箱挂载访问那两个持久目录。
- `full-access` 下，未命中更具体路由的路径走以 `/` 为根的文件系统。安装路径只读，配置目录及目录外的配置文件返回 Permission denied。`ls('/')` 列出真实根目录子项，并补上 `/skills` 这类沙箱顶层挂载。

Bubblewrap 在 `restricted` 下内置的系统运行时挂载（`/usr`、`/lib` 等）不进入文件工具路由。重复目标、后挂载盖住先挂载或错位嵌套在初始化时失败。同一宿主目录的只读和读写别名按各自路径分别授权。文件工具不能删除挂载点，也不能顺着符号链接删掉链接背后的文件，或绕过配置目录与安装目录保护。`/sandbox` 会按新模式刷新这张路由，工作区路径保持不变。

工具挂载由配置直接声明，没有工具链自动发现或版本选择层。默认模板不预置工具挂载；`restricted` 需要工具时由用户按示例挂载，例如把 NVM 的整个版本目录挂到 `/opt/node` 后在 PATH 中指定版本，Cargo 和 Rustup 分别挂载为 `/opt/cargo`、`/opt/rustup`，Chrome 程序只读、浏览器缓存单独可写。可选源不存在时在配置加载阶段跳过。具体路径及环境变量见 [默认工具挂载](configuration.md#默认工具挂载)。用户扩大或缩小挂载范围不改变审批策略；只读挂载仍允许读取其中的敏感内容。

`artifacts_root` 为 `<工作区真实路径>/.deepagents`，用于压缩历史等上游产物。文件工具的访问边界来自 Backend 路径约束，不能描述为所有读写都在 Bubblewrap 内。`.git/`、`.env` 等文件若在授权工作区内，也在 Agent 可访问范围内。

### 双持久沙箱

一个 Runner 按需保有 offline 和 online 两个 Bubblewrap 实例，每个实例以常驻 Python Worker 为主进程。三个模块的所有者是分开的：

| 模块 | 负责 | 不负责 |
|---|---|---|
| `agent/execution/policy.py`、`layout.py` | 按当前模式筛选用户挂载，并生成有效启动策略清单与挂载布局 | 启动沙箱、读取内核挂载表 |
| `agent/execution/backend.py` | 路径校验、挂载参数、文件工具路由、单次命令的输出收集与取消 | 跨会话复用沙箱进程 |
| `agent/execution/pool.py` | 有网和无网实例的懒启动、复用、失效替换，以及关闭 Runner 时的清理 | 改写 restricted / full-access 的挂载规则 |
| `agent/execution/worker.py` | 沙箱内常驻进程，按 request id 执行一条 shell 或 argv；`kill` 只作用于该命令 | import `agent`，或在 Worker 丢失后自动重放命令 |

`SandboxPool` 负责懒启动、复用、失效替换与 Runner 关闭时的清理；`PersistentSandbox` / `RemoteCommand` 通过控制管道、request ID 和输出事件管理每条命令。取消一条命令不会关闭 Pool，也不会影响另一个网络实例。

每次 `execute` 启动新的 `/bin/sh -lc`，Shell 变量和 `cd` 不跨调用保留；实例内 `/tmp`、`/home` 文件以及仍存活的后台进程可以保留。有网和无网实例绑定同一组 `/tmp` 与 `/home`：`restricted` 是专用持久目录，`full-access` 是当前环境的真实目录。切换回 `ask` 不会停止此前有网实例中的后台进程。`/sandbox` 会关闭两个实例。

模型、权限切换及新建、恢复对话会话复用当前 Runner 的 Pool，后台状态随 Runner 保留；等待其他窗口释放目标会话也不清理 Pool。不同 CLI 进程不共享 Pool，恢复会话不会接管其他进程的沙箱。新建和恢复会话仍恢复配置中的文件系统模式，只有模式确实变化时才清理 Pool；关闭 Runner 时清理全部实例。Worker 丢失时当前调用明确失败、不自动重放，下一次调用可以创建替代实例。

### 文件系统隔离与环境生命周期

文件系统模式划定执行环境能看见哪些路径，不负责管理用户开发环境的生命周期。权限隔离、环境持久化、环境独立性和工具审批是分开的：

1. **权限隔离**：`restricted` 使用受限文件系统视图；`full-access` 在当前用户的操作系统权限内访问真实文件系统。
2. **环境持久化**：`HOME` 和 `TMP` 落在持久目录上，不跟着 Bubblewrap 进程一起消失。
3. **环境独立性**：两种模式默认使用不同的 HOME，不要求用户级安装结果互相可用，也不自动复制或迁移。
4. **工具审批**：`ask` / `auto` / `allow` 只决定调用前要不要批准，不决定 HOME、工作区或系统目录怎么挂。

`restricted` 的持久 HOME（`~/.deep-agent/sandbox/home`）是沙箱运行数据，不是 Agent 配置或凭据目录。`full-access` 使用宿主机真实家目录。路径和切换时能观察到的行为见 [sandbox.md](sandbox.md#home-隔离与持久化)。

`/sandbox` 让 `SandboxPool` 结束当前实例，并在下次执行时按新挂载重建。已经写下的环境文件不删除。视图变了，不表示文件被搬走。

跨模式只约定这些事：两种模式看到同一条工作区绝对路径；每种模式自己的持久 HOME 可以在沙箱重建和 Agent 重启后继续用。不约定用户级 Python 包、全局工具或环境变量在两种模式里一致。出厂配置只提供上述最小基线，不代替部署方对可见目录和敏感路径的声明。显式挂载和环境变量可以扩大共享范围，但不能改写 Agent 安装目录和配置目录上的自保护。具体调整见 [sandbox.md](sandbox.md#文件系统模式)。

### 线程环境快照

固定系统提示在构图时生成，不包含环境快照。`EnvironmentContextMiddleware` 在每次模型调用时，把当前沙箱的短快照附到这条系统提示后面，不写入 checkpoint 的消息。快照描述这次 `execute` 会进入的沙箱，不描述 `read` 等文件工具的宿主访问范围。额外挂载只列沙箱内目标路径和 `ro`/`rw`，不写宿主源路径；超过 8 条时只列前 8 条并标出剩余数量。同一沙箱指纹下复用探测结果。`ask` / `auto` / `allow` 只更新审批和网络。`restricted` / `full-access`，或工作区、HOME、额外挂载变化后，下一次模型调用重新采集受影响的字段。恢复会话时丢掉内存里的旧快照，下一次模型调用按当前沙箱重新检查。已给出的字段直接使用，不要再查。

采集使用与 `execute` 相同的离线挂载做一次只读探测，不经过工具审批，也不扫描软件包、进程、CPU 负载或内存。探测失败的字段为 `unknown`，不中断线程。这里没有新的配置项。

### 隔离边界

默认工作区和 `/skills` 可写。`restricted` 下系统运行时目录只读，`/tmp` 与 `/home` 是 `~/.deep-agent/sandbox/` 下的持久目录；工作区仍通过它的真实绝对路径挂载。`full-access` 映射当前文件系统，再把 Agent 安装目录重新挂成只读、用权限 `000` 的 tmpfs 遮住配置目录及宿主私有运行时目录（承载 SSH `AskPass` / `ControlMaster` Socket）。两种模式的 `/dev` 默认都是沙箱自己的设备 tmpfs；宿主设备节点由 `extra_read_write_mounts` 的 `dev_bind` 覆盖。沙箱使用独立 PID、IPC、UTS namespace，无网实例另有 network namespace。环境变量按配置白名单传入，托管凭据默认不自动注入，仅通过显式 `execute(..., secret_refs=[...])` 按需注入单条命令子进程。完整挂载与配置见 [sandbox.md](sandbox.md) 与 [secrets.md](secrets.md)。

无网实例阻断直接 IP 网络访问，不承诺阻断一切间接联网；共享工作区中的 Unix socket、FIFO 或普通文件可能成为通信通道。当前也没有资源硬配额。部署边界以 [sandbox.md](sandbox.md#网络) 为准，不能靠提示词补足。

## grep 搜索

`grep` 和 `glob` 不在模型工具表中。模型用 `execute` 运行 `rg -n` 和 `rg --files -g`；这条命令的审批、网络和持久沙箱与其他 `execute` 相同。没有单独的本地搜索实现。

`ripgrep-bin` 随 Python 依赖安装。`resolve_rg()` 先找当前 Python 环境里的 `rg`，再找系统 `PATH`。定位与安装见 [交互式命令执行与代码搜索](execution.md#内建代码搜索rg)。

沙箱启动时将宿主 `rg` 只读挂载到 `/run/deep-agent/rg`，持久 Worker 与一次性命令共用这套挂载。自定义或继承 PATH 后仍将 `/run/deep-agent` 放在最前。`ask` 的无网实例和 `allow` 的有网实例挂载同一份二进制，模型直接执行 `rg`。宿主找不到 `rg` 时不挂载该路径，并在启动日志和 `execute` 说明中写明 `rg` 不可用。

**常驻的是沙箱和 Worker，rg 每次搜索启动、结束后退出。** 搜索结束、取消或超时只清理本条命令；Worker 失效则沿用 Pool 的丢失与替换机制。

## 模型适配

`llm.build_chat_model()` 按配置的 `api` 选择协议，而非按模型厂商分支：

- `responses` → `ResponsesChatOpenAI`。将已知非标准 `response.reasoning_text.*` 事件规范化为 LangChain 支持的 `response.reasoning_summary_text.*`，标准事件继续由上游解析。
- `chat_completions` → `ChatCompletionsChatOpenAI`。兼容 `reasoning_content` / `reasoning`，统一保存思考正文，并保留来源字段名用于历史回传。

两者继承 `ProtocolChatOpenAI`，统一同步/异步 HTTP 客户端、超时、重试、请求序列化和附件解析。Responses 继续复用 LangChain 的完整解析循环、工具调用拼接与异常映射；SDK 的结构化 parse 与 create 路径共用 usage 规范化。模型客户端统一使用协议类名，不保留旧厂商别名。

图片在 checkpoint 中保存附件引用，仅模型请求时展开。`agent/models/messages.py` 将思考与正文分开，也处理正文中的 `<think>…</think>` 标签。

`UsageIdentityMiddleware` 标记模型来源，流式回调将 usage-only chunk 转成既有事件。界面以当前会话和模型最近一次有效的 API `input_tokens` 展示占用。取消或响应未上报用量时保留上次读数，恢复从有效 checkpoint 读取。模型来源和压缩边界限制恢复时可用的读数。配置 `context_window` 时写入模型 profile 的 `max_input_tokens`。

新增兼容 Responses / Chat Completions 的模型应优先只改配置。非标准端点兼容局限在适配层，Runner、工具、会话与沙箱继续消费统一消息和事件。

## 上下文管理、压缩与溢出恢复

上下文预算、裁剪、压缩、任务状态账本与溢出恢复统一收口于 `agent/context/`（由 `ContextManager` 作为自动、手动、工具与溢出恢复的单一入口，中间件层仅保留薄适配）：

- **请求级预算（`agent/context/budget.py`）**：`AgentRunner.context_budget()` 区分 `last_input_tokens`、`estimated_input_tokens`（锚定上次有效响应并累加新增工具输出/轮次增量）、`cached_input_tokens`、`effective_context_limit`、`reserved_output_tokens` 与 `available_input_tokens`。压缩后依据 `created_at_index` 自动失效旧 `last_input_tokens`，无需注入伪造消息；`/status` 保持单行进度条不变。
- **两阶段统一阈值与确定性裁剪（`agent/context/policies/`、`projection.py`）**：`derive_context_thresholds()` 保证 Stage 1 确定性裁剪阈值始终严格低于 Stage 2 自动摘要阈值（`agent.compaction.threshold`，默认 `0.85`）。Stage 1 非破坏性地对可见投影中保留窗口之前的旧内容执行去重与观察掩码：折叠已被后续修改或重读覆盖的 `read`、旧 Skill 文档、重复或冗长的 `execute` 日志（保留头尾与退出码，且保留活跃后台进程 `execution_id`）、大体积 `web_*`/外部 MCP/SubAgent 输出、历史 `write`/`edit` 大参数以及 2 MiB 工具媒体预算；若回收后已低于自动摘要阈值，则跳过昂贵的 LLM 摘要。原始 checkpoint 历史保持完整。
- **独立摘要模型与受控压缩（`agent/context/compactors/`、`archive.py`）**：通过 `agent.compaction` 配置 `threshold`、`model`（`null` 沿用当前主模型）、`reasoning_effort`（`null` 继承主模型强度）与 `max_summary_tokens`（默认 `6000`）。压缩前将完整历史归档到 `<工作区真实路径>/.deepagents/conversation_history/<id>.md`；摘要输入受显式 `summary_input_budget` 有界约束，且在摘要请求本身发生上下文溢出时不盲目重试，而是有界缩减并在仍超限时退回确定性任务状态摘要。
- **原生手动压缩（`AgentRunner.compact_context()`）**：`/compact [focus instructions]` 直接在 Runtime 层调用 `runner.compact_context(reason="manual", instructions=..., force=True)`，不再构造伪造 `AIMessage` 或受 42.5% 阈值限制；短会话也可主动触发，并将全部已完成轮次压缩为摘要 + 结构化任务状态后单次写入 `_summarization_event`。
- **Runtime 权威结构化任务状态（`agent/context/ledger.py`）**：压缩时随摘要原文附带只读 `<runtime_task_state authority="runtime_readonly">` 块（并在压缩后存在活跃进程/子任务时动态叠加 `<runtime_live_state>`），确定性记录原始需求、约束与纠正、Git 分支/HEAD/脏文件、新建/修改/删除/已读文件、已执行测试与结果、按错误分类归档的失败尝试、实时 SubAgent 状态、活跃 `execution_id` 以及审批计数。该状态仅作只读上下文投影，绝不作为权限审批或执行状态放行依据。
- **统一溢出恢复（`agent/context/recovery.py`）**：`is_context_overflow_error()` 同时识别 HTTP 413、HTTP 400/422 `context_length_exceeded` 等跨供应商溢出错误，并在模型客户端与压缩器中短路无效 API 重试；恢复阶梯按「零模型激进缩减 → 有界摘要压缩 → 压缩后预算校验与支持 `read` 路径切片/大结果卸载的尾部缩减」单调收敛，自动覆盖大窗口模型切小窗口模型场景；若系统提示与工具定义本身已不可缩减地超限，则抛出明确的终态 `ContextOverflowError`。

## 会话存储

默认每个工作区对应 `~/.deep-agent/sessions/` 中的一份 SQLite 数据库；作为库使用且未传入持久 checkpointer 时，工厂使用 `InMemorySaver`。持久会话包含：

- LangGraph `SqliteSaver` checkpoint：消息、图状态、中断；禁用 pickle fallback。
- `session_catalog`：标题、时间、模型、推理强度、权限、待切换配置和上轮结束原因。数据库使用 WAL、权限 `0600` 并拒绝符号链接数据库路径，仅接受当前表结构，不自动迁移旧数据库。
- `<db>.locks/`：权限 `0700`（拒绝符号链接目录），每 thread 一个以 `O_NOFOLLOW` 打开的 `flock` 独占租约，退出时由内核释放；锁文件保留，描述符 close-on-exec。
- `<db>.attachments/`：按内容哈希保存的图片附件。

`SessionRuntime` 负责租约、新会话延迟持久化、会话切换和恢复计划。切换先读取和准备目标，再提交绑定；读取失败保留原会话。尚在写 checkpoint 的运行不能提前失去租约。

上一轮 `pending` 且已有 checkpoint，或以 `aborted` / `error` 结束时，下一次用户输入会附加一次性恢复说明。明确的审批、人工输入、暂停中断按各自 checkpoint 恢复，不重新生成或自动重放未知结果的工具。持久化图状态不等于恢复沙箱进程；同一 Runner 内恢复会话复用其现有沙箱，CLI 重启后按需启动新沙箱。

## 终端界面

TUI 使用 Runner 的公开操作和结构化事件，负责终端输入、展示、审批、提问及选择器。操作与显示见 [tui.md](tui.md)。

宽终端下右侧挂载 Companion：订阅同一套 RunEvent 做本地统计与热力图，对话走独立 Worker 与 Companion 模型，经宿主 RPC 只读访问工作区与当前 Session（含 `session_evidence`、`inspect_current_session`）。聊天气泡复用主转录区的 Rich Markdown 渲染；不执行写入、Shell 或主 Agent 工具。配置与统计口径见 [configuration.md](configuration.md#companion-侧栏)、[companion.md](companion.md)。

## 观察与验证

主 Runner 的诊断以结构化运行事实为依据：Run 状态和终态、模型来源及实际 usage、tool call ID/参数/结果/artifact、审批快照与决定、命令退出原因、沙箱网络模式与 Worker 状态。超限 execute 输出另存 `<工作区真实路径>/.deep-agent/logs/exec/`，工具结果提供日志路径。工具输出是外部内容，不能改写审批或沙箱策略。Lain 侧栏保留原始工具事件、失败分类、资源采样、Git 记录和统计图表；不在本地生成诊断结论。只有用户提问时才调用 Companion 模型，由模型通过只读工具读取这些原始记录后自行分析。

| 行为契约 | 相关测试 |
|---|---|
| 工具注册、审批、拒绝与权限切换 | `test_runner.py`、`test_permission.py`、`test_web_search.py` |
| `rg` 定位，以及 grep、glob 不注册为模型工具 | `test_grep.py` |
| 双沙箱复用、argv/Shell、网络模式、超时及 Worker 失效 | `test_sandbox.py`、`test_persistent_sandbox.py` |
| 运行中消息与模型流取消 | `test_steering.py`、`test_model_stream_cancel.py`、`test_streaming_cancel.py` |
| 会话持久化、租约与切换 | `test_session.py`、`test_session_lock.py`、`test_session_switch.py` |
| 会话标题生成与提问截断回退 | `test_session_summaries.py` |
| Companion 侧栏、诊断与会话探针 | `test_companion.py`、`test_companion_timeline.py`、`test_companion_avatar.py` |
| 模型协议、usage 与附件 | `test_llm.py`、`test_protocol_api.py`、`test_attachments.py` |
| 上下文管理、两阶段裁剪、独立压缩与溢出恢复 | `test_context_management.py`、`test_payload_recovery.py` |
| 宿主 MCP、全局开关、OAuth 与 TUI | `test_mcp_*.py`、`test_tui_pty.py` |

运行方式见 [development.md](development.md)。报告测试时区分 Mock、本地模拟模型端点、真实 Bubblewrap、浏览器及真实模型调用；本架构文档不作为某次测试已通过的证明。工具注册测试需显式控制 DeepSeek 网页工具配置，终端渲染测试需明确 TERM，避免把环境差异当作运行时回归。

## 扩展边界

新增工具应明确 Schema、副作用、审批、路径权限、超时/取消、输出上限与失败行为，并复用现有注册和运行控制。实现调用进程并不意味着应合并为 `execute`。MCP 工具由 `MCPMiddleware` 注入，不写入 `AgentSpec.tools`。根级 `enabled: false` 时不注册该中间件，也不连接、不启动 stdio、不触发 OAuth。连接、stdio 子进程和 OAuth 都发生在宿主，不能声称它们受到 Bubblewrap 保护。

增加并行执行前需规定 checkpoint 写入所有权、副作用一致性、取消竞态和终态；提高隔离级别前需定义部署威胁模型、间接通信与资源配额要求。终端和库调用方以既有 RunResult 和 RunEvent 为契约，不自行推断审批已生效或取消已完成。这些是扩展时的设计要求，并非当前已有功能。

## 依赖

DeepAgents 升级前须重新核对 graph 模块导入的解析函数、调用签名、主图与子图的调用点及 HarnessProfile 默认值，运行 bootstrap 隔离测试后同步更新版本锁定和运行时检查。

主要依赖范围见 [pyproject.toml](../pyproject.toml)。`deepagents==0.7.35`、`langchain-openai>=1.7.4,<1.8.0` 的部分内部接口用于协议适配、文件系统能力和压缩；升级需针对这些契约回归验证，不以修改上游源码或建立平行执行引擎替代。

## 源码入口

- 基础内核与脱敏：[core/](../agent/core/)、[redaction.py](../agent/redaction.py)。
- 上下文管理与压缩：[context/](../agent/context/)、[context_management.py](../agent/middleware/context_management.py)、[payload_recovery.py](../agent/middleware/payload_recovery.py)。
- 图与运行控制：[factory.py](../agent/bootstrap/factory.py)、[model_hooks.py](../agent/middleware/model_hooks.py)、[runner.py](../agent/runtime/runner.py)、[reconciler.py](../agent/runtime/reconciler.py)、[events.py](../agent/runtime/events.py)、[control.py](../agent/runtime/control.py)、[permissions.py](../agent/runtime/permissions.py)、[tools/catalog.py](../agent/tools/catalog.py)。
- 文件、进程与远程 SSH：[backend.py](../agent/execution/backend.py)、[pool.py](../agent/execution/pool.py)、[worker.py](../agent/execution/worker.py)、[ripgrep.py](../agent/execution/ripgrep.py)、[ssh/](../agent/ssh/)、[execute.py](../agent/tools/execute.py)。
- 终端控制与弹窗：[cli/modal_host.py](../agent/cli/modal_host.py)、[cli/ui_context.py](../agent/cli/ui_context.py)、[cli/input_actions.py](../agent/cli/input_actions.py)、[cli/lifecycle.py](../agent/cli/lifecycle.py)、[cli/session_controller.py](../agent/cli/session_controller.py)。
- Companion 侧栏：[companion/](../agent/companion/)、[cli 挂载与 RunEvent 转发](../agent/cli/app.py)。
- 宿主 MCP：[mcp/](../agent/mcp/)、[cli/mcp_ui.py](../agent/cli/mcp_ui.py)。
- 会话与模型：[store.py](../agent/sessions/store.py)、[reader.py](../agent/sessions/reader.py)、[lifecycle.py](../agent/sessions/lifecycle.py)、[locks.py](../agent/sessions/locks.py)、[summary.py](../agent/sessions/summary.py)、[client.py](../agent/models/client.py)。
