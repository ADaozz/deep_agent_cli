# TUI 展示规范

本文是 `deep_agent_cli` 全部工具卡片、状态语义、颜色、树形连接、对齐、聚合、折叠与输入区布局的**唯一权威规范**。

- [tui.md](tui.md) 仅保留面向用户的操作、命令、快捷键与功能说明，引用本文。
- [architecture.md](architecture.md) 仅保留系统分层与模块职责边界，引用本文。
- 未经用户明确要求，不得修改本文锁定的任何视觉样式、标题文案、状态标记、颜色、树形前缀、间距、分组或折叠规则；任何经授权的展示变更必须同步更新本文与 `tests/test_tui_golden_snapshots.py`。

---

## 1. 模块职责边界

| 模块 | 唯一职责 |
|---|---|
| `agent/tools/catalog.py` | 工具名称常量与基础分类（探索、文件变更、命令、网页、副作用等） |
| `agent/cli/previews.py` | 展示语义、标题文案、Diff 行号/槽宽、聚合与折叠数据（`ToolPreview` / `FileMutationPreview` / `FileSection` / `DiffPreview`） |
| `agent/cli/rendering.py` | Rich 渲染、状态点/Spinner、颜色、缩进、树形连接（`├` / `│` / `└`）、折行与渲染缓存 |
| `agent/cli/theme.py` | 统一主题模板（`palette` / `tokens` / `syntax` / `companion`）、4 套内置预设、自定义模板加载/校验/导出与 `ui_state.json` 持久化 |
| `agent/cli/theme_selection.py` | `/theme` 交互选择器、实时预览（Live Preview）、`Esc` 回滚、`reload` / `export` 工作流 |
| `agent/cli/highlighting.py` | `CodeRenderer` 语法词法与 Diff 叠色高亮 |
| `agent/cli/display.py` | `UiDisplayLimits` 展示预算 |
| `agent/cli/state.py` | 实时运行事件投影到 `CliState` / `ToolBlock` |
| `agent/sessions/transcript.py` | Checkpoint 历史消息恢复与统一执行状态投影 |
| `agent/cli/app.py` | TUI 窗口布局、滚动、按键与交互编排 |

约束：渲染层不得重复判断工具业务语义；预览层不得硬编码树形连接符（`├` / `│` / `└`）；单个工具不得另建独立样式常量或状态颜色。

---

## 2. 全局视觉规范

| 元素 | 固定样式（默认 `lain-violet`，`classic` 保留原暗灰青配色） | 实现位置 |
|---|---|---|
| 运行中 | 绿色 Braille Spinner（`⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏`，默认 `#7ee2b8`；`classic` 为 `green`） | `_tool_status_marker` / `spinner_frame` |
| 成功 | 绿色 `•`（默认 `#7ee2b8`；`classic` 为 `green`） | `_tool_status_marker` |
| 等待审批或输入 | 黄色 `•`（默认 `#f6c177`；`classic` 为 `yellow`） | `_tool_status_marker` |
| 失败、取消、中断、未确认 | 弱灰 `•`（默认 `#96829b`；`classic` 为 `#888888`） | `_tool_status_marker` |
| 折叠三角 | 顶层工具卡片与分组卡片标题前缀带可点击三角：展开态为弱灰 `▾ `（`muted_text`，默认 `#96829b`），收起态为强调色 `▸ `（`palette.accent`，默认粉色 `#f18ab6`）；仅点击标题行切换单卡正文显隐，不干扰左键拖动选区复制，嵌套子任务行不加三角 | `_disclosure_span` / `hit_target_at` / `TranscriptNavigation` |
| 工具标题 | 动作动词按 7 类语义主题色粗体（`action_command` / `action_mutation` / `action_delete` / `action_explore` / `action_web_mcp` / `action_agent` / `action_error`），后接高对比粗体目标操作数（`title_operand`）；Explore 子行动作词复用同一着色器且路径保持常规文本 | `_styled_action_heading` / `render_tool_preview` / `_command_card` / `_failure_card` / `_explore_group` / `_subagent_title` |
| 状态后缀 | 弱灰（默认 `#96829b`；`classic` 为 `dim`） | `_tool_status_suffix` |
| 树形连接线 | 弱灰 `├`、`│`、`└`（默认 `#786382`；`classic` 为 `dim`） | `_tree_branch` / `_tree_frame` / `_frame_text` |
| 普通输出与提示 | 弱灰（默认 `#96829b`；`classic` 为 `dim`）；错误正文为错误色（默认 `#ff5585`；`classic` 为 `red`） | `_output_tail` / `_subagent_result` |
| Diff 新增背景 | 默认 `#064724`（`classic` 为 `#005f00`），`+` 标记 `#5ce1a8`（`classic` 为 `#00af00`）；8-bit / 4-bit 终端量化保留绿色背景 | `_diff_row` |
| Diff 删除背景 | 默认 `#4e1422`（`classic` 为 `#5f0000`），`-` 标记 `#ff5585`（`classic` 为 `#af0000`）；8-bit / 4-bit 终端量化保留红色背景 | `_diff_row` |
| 新增统计 | 默认 `#7ee2b8`（`classic` 为 `#13a10e`） | `render_tool_preview` / `_mutation_tree` |
| 删除统计 | 默认 `#ff6b9d`（`classic` 为 `#c50f1f`） | `render_tool_preview` / `_mutation_tree` |
| 卡片之间 | 一个空行（紧接用户消息气泡时复用气泡底部空行，仍恰好一行） | `Padding(..., (0 if after_user else 1, 0, 0, 0))` |
| 卡片标题与正文之间 | 无空行 | `Group(*body)` |
| 文件路径 | 完整显示，宽度不足时按终端单元格折行并保持续行缩进/树干 | `_wrap_card_line` |

---

## 3. 全部工具标题

| 工具 | 运行中 | 成功 |
|---|---|---|
| `ls` | `Listing <path>` | `Listed <path>` |
| `read` | `Reading <path>` | `Read <path>` |
| `write` | `Writing <path>` | `Created <path>`（新建） / `Wrote <path>`（覆盖）；缺少 `artifact.operation` 时保留中性 `write <path>` |
| `edit` | `Editing <path>` | `Edited <path>` |
| `delete` | `Deleting <path>` | `Deleted <path>` |
| `execute` | `Running <cmd>`（运行/等待/中断带 `· <execution_id>`，交互模式追加 `· interactive`） | `Ran <cmd>` |
| `write_stdin` | 不独立显示（更新所属 `execute` 卡片） | 不独立显示（更新所属 `execute` 卡片） |
| `web_search` | `Searching Web "<query>"` | `Searched Web "<query>"` |
| `web_fetch` | `Fetching <url>` | `Fetched <url>` |
| `request_human_input` | `Asking <question>` | `Asked <question>` |
| `compact_conversation` | `Compacting conversation` | `Compacted conversation` |
| `start_task` | `Running SubAgent · <desc>` | `SubAgent · <desc>` |
| `read_task` | `Reading Task <run_id>` | `Read Task <run_id>` |
| `cancel_task` | `Cancelling Task <run_id>` | `Requested Task Cancellation <run_id>` |
| `mcp_list` | `Listing MCP Servers` | `Listed MCP Servers` |
| `mcp_add` | `Adding MCP Server <name>` | `Added MCP Server <name>` |
| `mcp_remove` | `Removing MCP Server <name>` | `Removed MCP Server <name>` |
| 外部 MCP | `MCP · <serverInfo.name> · <tool_name>` | `MCP · <serverInfo.name> · <tool_name>` |
| 其他自定义工具 | 通用卡片（`<tool_name> <operand>`） | 通用卡片（`<tool_name> <operand>`） |

---

## 4. 状态语义

固定状态表达：

```text
⠼ Running npm run build
• Ran npm run build
• Editing /workspace/app.py — waiting for input
• Failed Editing /workspace/app.py
• Failed (exit 1) npm run build
• Timed out npm run build
• Cancelled npm run build
• Failed to start npm run build
• Running npm run build — interrupted (completion unconfirmed)
```

规则：

1. 标题由真实结构化工具状态决定，不根据普通输出文本猜测成功状态。
2. `Failed` 只出现一次；非 `execute` 工具失败时附带进行式短语（如 `Failed Editing /workspace/app.py`）。
3. 等待、失败、取消、中断、未确认一律不使用成功过去式。
4. `request_human_input` 等待输入时标题已为 `Asking ...`，不重复追加 `— waiting for input`。
5. `cancel_task` 成功标题 `Requested Task Cancellation` 只表示取消请求已返回，不代表子任务已停止。

---

## 5. 各类工具卡片布局

### 5.1 Explore

- 仅 `ls`、`read` 参与连续 Explore 聚合；`grep`、`glob`、`execute`、Web、MCP 不进入 Explore。
- 聚合标题动词：有运行中成员用 `Exploring`；全部成功用 `Explored`；无运行成员但存在等待、失败或中断用 `Explore`（并附 `· N failed` / `· N interrupted` / `— waiting for input`）。单数用 `item`，复数用 `items`。
- 成员行与展开后的单卡共用标题；折叠保留末尾 `explore_preview_items` 项（超出顶部显示 `├ … N more`）；失败摘要保留末尾 `explore_failure_items` 项（超出显示 `├ … N more failed`）；底部显示 `Ctrl+O to expand`。
- `Ctrl+O` 展开后拆分为独立工具卡片并显示完整输出。

```text
⠼ Exploring 3 items
  ├ Listed /workspace
  ├ Read /workspace/config.py
  └ Reading /workspace/app.py
  Ctrl+O to expand

• Explored 8 items
  ├ … 3 more
  ├ Read /workspace/config.py
  ├ Listed /workspace/tests
  ├ Read /workspace/app.py
  ├ Read /workspace/main.py
  └ Read /workspace/README.md
  Ctrl+O to expand
```

### 5.2 Create / Edit / Overwrite / Delete

- `Create`、`Edit`、`Overwrite` 共用同一套 `FileSection`、`_changed_rows()`、`_hidden_footer()` 与 `_mutation_tree()` 渲染机制。
- 单文件卡片路径仅在标题出现，正文首行从 `└` 开始，且 `└` 后不叠加额外重复空格；多文件卡片将各路径作为 `├` / `└` 子节点展示（非最后文件正文及折行延续 `│`，最后文件正文仅缩进、无 `│`）。
- 行号槽宽由整张卡片所有实际变更行统一计算：默认宽度 `NUMBER_GUTTER = 4`，当最大行号达到 4 位及以上时扩展为 `max(4, max_digits + 1)`，保证与 `└` / `│` 之间始终保留至少 1 个无背景空格；单文件、多文件、折叠、展开与省略符 `⋮` 共用同一槽宽，渲染层不重新推算。
- 行号右对齐，增删符号（`+` / `-`）与代码正文对齐；`⋮` 右对齐在行号槽内，且仅在该文件存在隐藏变更行时显示；整张卡片底部汇总 `… N changed lines hidden · Ctrl+R to review`。
- Diff 背景色（默认 `lain-violet` 为 `#064724` / `#4e1422`；`classic` 为 `#005f00` / `#5f0000`）仅覆盖实际行号、增删符号及代码正文，不覆盖树干、空白缩进或整行终端宽度。
- 同文件连续 `Edit` 合并为一个按真实行号升序、同号新增（`+`）在删除（`-`）之前的 Diff 区域，不显示 `Edit N`，不重新计算文件级净 Diff。
- `Edit` 仅使用当前格式的结构化位置元数据 `artifact.edit_start_lines` 与 `artifact.edit_occurrences`；缺少有效位置元数据（含等待审批或尚未执行的 `Edit`）时仅显示 `Edit` 摘要标题，不推测行号、不显示 `?`。
- 每个文件独立按 `head_lines` 预算折叠；当预算 `>= 2` 且同时存在新增与删除时，至少保留一行 `+` 与一行 `-`。
- 连续同语义操作按 `Create` / `Edit` / `Overwrite` 分别聚合，不跨其他工具或消息。
- `Overwrite` 对同一路径只保留**最后一次**写入结果（先取最后一次 mutation 再检查是否存在 Diff；最后一次写入空文件时不展示前一次写入的旧内容）。
- 运行中与等待审批的 `write` 尚未由 `WriteOperationMiddleware` 写入 `artifact.operation`，因此**不提前推断**新建（`Created`）或覆盖（`Wrote`），而是通过 `_mutation_body()` 的扁平分支展示带行号、语法叠色与折叠的待写内容预览（复用同一套 Diff 数据、排序、折叠与高亮逻辑）；执行完成并获得 `artifact.operation` 后切换为已固化的 `Created` / `Wrote` 树形卡片；失败时走统一失败卡片 `Failed Writing <path>`。
- `Ctrl+R` 与 `Ctrl+O` 共用同一原位展开路径，不拆散聚合卡片；展开后移除 `⋮` 与隐藏提示，不显示 unified diff 头（`---` / `+++` / `@@`）。
- `Delete` 显示 `• Deleted <path>`（运行中 `Deleting <path>`），不参与多文件 Diff 聚合。

```text
⠼ Writing workspace/app.py (+8 -0)
     1+ import os
     2+ import sys
     3+
     4+ def main():
     ⋮
  … 4 changed lines hidden · Ctrl+R to review

• Created /workspace/app.py (+12 -0)
  └   1+ import os
      2+ import sys
      3+
      4+ def main():
      ⋮
  … 8 changed lines hidden · Ctrl+R to review

• Edited 2 files (+6 -2)
  ├ /workspace/config.py (+4 -1)
  │  24+ _model_headers,
  │ 475+ "headers",
  │ 475- "timeout",
  │ 502+ config.get(...)
  │   ⋮
  └ /workspace/client.py (+2 -1)
     32+ session_id,
     56+ default_headers=headers
     56- default_headers=None
  … 1 changed lines hidden · Ctrl+R to review
```

### 5.3 Execute / Write stdin

- 命令正文按终端折行后的 `head_lines` 折叠；实时输出在 `└ output` 下按终端折行后的 `tail_lines` 保留末尾，超出显示 `… N earlier output lines hidden · Ctrl+O to expand`。
- 输出截断与日志路径只显示一次（剥离模型输出尾部重复的 `[Output truncated...]` 提示后统一渲染 `Output truncated · full output: <path>`）。
- 进程未结束时，即使 `execute` 已因 `yield_time` 返回，卡片仍保持 `Running <cmd> · <execution_id>`（交互/PTY 追加 `· interactive`）。
- `write_stdin` 不创建独立卡片，仅将增量输出与终态投影到所属 `execute` 卡片。
- 用户 `/stdin` 直输不伪造工具调用、不产生额外工具卡片；进程真正终止后才更新原 `execute` 卡片终态。

### 5.4 Web 工具

- `web_search` 与 `web_fetch` 保持独立普通工具卡片，折叠时摘要行格式为 `  … <detail> · Ctrl+O to expand`，`Ctrl+O` 展开输出；不进入 Explore，不按搜索提供方分叉样式。

### 5.5 MCP 工具与 Tool Health

- 外部 MCP 工具展示身份由 `resolve_mcp_identity()` / `format_mcp_display_name()` 统一解析（仅读取真实 `serverInfo.name` 与远端原始工具名，不使用配置别名，禁止从 `mcp__` 注册名拆分或猜测）：
  - **工具卡片**：`MCP · {serverInfo.name} · {tool_name}`（缺少服务名时为 `MCP · {tool_name}`，缺少原始工具名时保留完整注册名）；不使用 `Calling MCP` / `Called MCP`。
  - **审批面板**：`MCP tool: {serverInfo.name} · {tool_name}`（缺少服务名时为 `MCP tool: {tool_name}`，缺少原始工具名时保留完整注册名）。
  - **Companion Tool Health**：简化展示 `MCP · {tool_name}`（不含服务名；缺少原始工具名时保留完整注册名）；Tool Health 统计、排序与分组仍按完整注册名隔离，不合并不同服务的同名工具计数。
- Tool Health 面板结构：
  - 标题栏右侧合并展示 `{total} {call|calls} · {rate}% success`（窄宽度复用 `_fit_footer_parts()` 裁剪且不溢出）。
  - 仅在存在未展示调用（`shown < total`）时显示范围提示行 `Last {total} {call|calls} · {shown} shown`；全部调用可完整展示时省略该行。
  - 删除底部重复的总次数/成功/失败汇总行，底部仅保留热力图图例（`Less ■ ■ ■ ■ More   × Failed`）。
  - 无工具调用时保持 `Tool Health` 与 `No tool calls yet`，不展示虚构的 `100% success`。
- 折叠显示单行参数摘要与按 `tail_lines` 折叠的末尾输出；`Ctrl+O` 展开显示 `Host (outside sandbox)`、完整结构化参数与完整输出。
- `mcp_list` / `mcp_add` / `mcp_remove` 使用普通工具卡片。

### 5.6 SubAgent

- 每次 `start_task` 渲染为独立卡片，全部深度共用 `_subagent_title()` 与 `_subagent_result()`；嵌套子任务仅增加 `├` / `│` / `└` 树干，非最后一个兄弟任务的结果与换行延续 `│`。
- 每个任务的结果直接位于自己的标题下方，由 `Ctrl+A` 独立控制展开/折叠（提示 `… N output lines hidden · Ctrl+A to expand`）。
- 父任务与子任务各自独立更新真实状态；父任务未完成自身汇总时保持 `Running SubAgent`。
- 后台任务追加 `· background`。
- 不在主界面卡片中展示子 Agent 的思考、内部工具调用、Token、TPS、TTFT 或上下文压缩。
- `read_task`、`cancel_task` 使用普通工具卡片。

### 5.7 人工交互与上下文压缩

- `request_human_input`：`• Asking <question>` → `• Asked <question>`，回答正文位于下方；`secret` 字段仅显示凭据引用名，不显示明文。
- `compact_conversation`：`⠼ Compacting conversation` → `• Compacted conversation`。

### 5.8 Queue 与输入区域布局

固定自上而下相对顺序：

1. `Transcript`（转录区）
2. `Queue messages`（排队消息区）
3. `Working status / Subagent count`（状态栏）
4. `Input editor`（主输入框 / 掩码输入框）
5. `Slash command completion menu`（条件渲染的无边框内联双列补全列表）
6. `Footer`（双行底栏）

- Queue 的出现、增长、撤回与提交不得改变正常 Working 状态栏与输入框的相对位置。
- 斜杠命令补全列表紧贴主输入框底边下方内联渲染，位于 `Input editor` 与 `Footer` 之间，不以浮层遮盖转录区或状态栏。
- 审批交互面板、`/stdin` 进程输入提示条及 `↓ Back to bottom · esc` 保持既有条件显示与位置语义。
- 短终端下 Queue 优先让出行高，并按实际视口高度计算最大滚动偏移，确保压缩后仍可滚动至最底行。

### 5.9 斜杠命令补全菜单（Borderless Inline Slash Command Completion Menu）

- **定位与无边框风格**：全部斜杠命令及其子命令共用唯一的内联双列补全样式（`format_completion_menu()` + `_InlineCompletionControl`），紧贴主输入框下方渲染，无外框、无滚动条、无整行背景填充（透明继承终端背景，不使用 `bg:`）。
- **双列对齐与单行截断**：
  - 左列显示命令或子命令名，列宽按当前完整候选集的最大显示宽度统一对齐（窄终端下封顶不超过 `max(12, width // 2)`，并与右列保留 2 列间距），上下滚动时右列起始列不抖动。
  - 右列对齐显示单行命令描述，超出可用宽度时按显示宽度截断并追加 `…`。
- **选中标记与配色**：
  - 当前选中项前缀为 `> `，前缀与命令名使用主题强调色加粗（默认 `lain-violet` 为 `#f18ab6 bold`；`classic` 为 `#00d7e6 bold`），描述使用常规文本色（默认 `#ede2ec`；`classic` 为 `#d0d0d0`）。
  - 未选中项前缀为两个空格 `  `，命令名使用常规文本色（默认 `#ede2ec`；`classic` 为 `#d0d0d0`），描述使用弱灰（默认 `#96829b`；`classic` 为 `#777777`）。
- **固定可见高度与底部剩余计数**：
  - 最大可见候选条数由 `ui.completion_menu_lines` 控制（默认 `8`），短终端下按剩余视口安全收缩（至少保留 1 行）。
  - 候选总数超过最大可见条数时，固定在列表底部渲染 1 行弱灰（默认 `#96829b`；`classic` 为 `#777777`）计数提示以保持菜单高度恒定：下方仍有未显示项时显示 `  ↓ N more`（`N = total - (scroll_top + visible_count)`）；滚动至底部（`N == 0`）时切换为 `  ↑ A more`（`A = scroll_top`）。
  - 候选总数不超过最大可见条数时省略底部计数行，仅占用实际候选行数。
- **两段式补全与键盘交互**：
  - 输入 `/` 后立即展开第一层（根命令）列表并默认选中首项（`> `）；此时可直接使用 `↑` / `↓` 在候选间移动（首尾止步，不循环），移动选中项不改写输入框草稿，继续输入或退格保持实时连续子串过滤。
  - 按 `Tab` 或 `Enter` 接受第一层命令后填入输入框并收起第一层菜单，不自动追加空格，也不自动弹出子命令菜单。
  - 手动输入空格或自由参数（如 `/mcp `、`/lain 提问`）不自动弹出子命令菜单；仅在已接受完整命令上再次按 `Tab`（或已有空格后按 `Tab`）时才显式展开第二层子命令补全（复用相同无边框双列样式），展开后同样支持实时过滤、`↑` / `↓` 止步选择及 `Tab` / `Enter` 确认。
  - 按 `Esc` 关闭补全列表并保留输入框草稿与光标位置；`/stdin` 进程直输模式下不激活命令补全。

---

## 6. 折叠配置（`UiDisplayLimits`）

| 参数 | 默认值 | 职责 |
|---|---|---|
| `head_lines` | `4` | Diff、命令正文、普通工具失败摘要 |
| `tail_lines` | `3` | 工具输出、思考、SubAgent 结果、命令失败输出 |
| `explore_preview_items` | `5` | Explore 卡片保留的末尾成员数 |
| `explore_failure_items` | `3` | Explore 卡片保留的末尾失败摘要数 |
| `editor_max_lines` | `5` | 主输入框最大显示行数（受终端高度 1/3 约束） |
| `completion_menu_lines` | `8` | 内联命令补全列表最大可见候选条数（不含底部剩余计数行） |

不为单个工具新增专属折叠参数。

---

虚拟转录区在绘制过程中细化行数估计。当前帧请求到已消失的估计行时按空行绘制，下一帧使用更新后的行数。

## 7. 交互面板（Interaction Panels）

全部人工交互、工具审批与安全凭据输入共用唯一的 `InteractionController`、交互容器、输入区、焦点管理、滚动（`render_interaction_viewport`）与快捷键路由，仅区分三类展示模式（`panel_mode`），不建立独立控制器或重复状态管理器。命令选择器（`/model`、`/resume`、`/permission`、`/sandbox`、`/skill`、`/stdin`、`/mcp`、`/secrets` 辅助选择菜单）继续保持既有 `picker` 样式不变。

### 7.1 三类交互面板与主题色

| 交互类型 | 触发条件 | 标题与选中主题色（默认 `lain-violet` / `classic`） | 主要控件 |
|---|---|---|---|
| 普通人工输入（`human`） | `kind == "human"` 且当前字段非 `secret` | 主强调色（默认标题与选中 `bold #f18ab6`；`classic` 标题 `bold bright_cyan`、选中 `bold cyan`） | 文本、单选、多选（附 `Other:`） |
| 工具审批（`approval`） | `kind == "approval"` | 警示色（默认标题与选中 `bold #f6c177`；`classic` 为 `bold yellow`） | `Reject`（默认） / `Run` |
| 安全凭据输入（`secret`） | 当前字段为 `type == "secret"`，或独立的存储选择/确认、覆盖确认步骤 | 警示色（默认标题与选中 `bold #f6c177`，掩码输入区边界 `class:secret-editor-border` 与提示符 `class:secret-editor-prompt` 为 `#f6c177`；`classic` 为 `bold yellow` / `ansiyellow`） | 独立单行掩码输入（`PasswordProcessor(char="•")`），或独立简短选择步骤 |

- **错误与风险色（默认 `#ff5585`；`classic` 为 `red`）** 仅用于实际校验错误、覆盖已有凭据警告（`Warning: ... already exists and will be replaced.`）及宿主沙箱外执行风险（`Execution: Host (outside sandbox)`、`Host command (runs outside the sandbox): ...`）。
- 多字段交互从普通字段切换至 `secret` 字段（或 `Shift+Tab` 返回普通字段）时，视觉模式、输入区与焦点同步切换，并擦除 `secret_buffer` 及回退字段的已输入密钥，不向普通输入框回填明文。

### 7.2 普通人工输入面板

- 标题、问题正文、`reason`、`label` 之间自动去重；单字段不展示通用字段名（如 `Reply` / `回复`）；多字段展示当前进度（`1/2  <字段名>`）。
- 仅在有实际背景时展示简短 `reason`，仅在有实际决策影响时展示简短 `impact`。
- 推荐项直接在对应选项后内联标注 `(recommended)`；仅当推荐理由有额外信息时展示在该选项下方缩进灰字中；不再在选项上方单独渲染重复的 `Recommended:` 区块（仅纯文本无选项字段在存在建议值时显示单行 `Suggested:`）。
- 单选 / 多选只显示选项（模型最多提供 3 项，系统自动附 `Other:`）；选择 `Other:` 后才进入自定义文本输入（显示 `Other: enter your answer`）；多选保留 `[x]` / `[ ]` 与 `Space` 切换语义；纯文本问题直接使用输入框，不附带选项。
- 标题/正文与选项之间、选项与底栏快捷键之间各空一行；单选选项使用 `→ ` / `  ` 前缀，多选使用 `→ [x] ` / `  [ ] ` 前缀。

```text
Choose a database
Which database should the project use?

→ PostgreSQL (recommended)
  SQLite
  MySQL
  Other:

↑↓ select · Enter confirm · Esc close
```

### 7.3 工具审批面板

- 标题固定为 `Approval required`（批量审批为 `Approval required (N actions)`），黄色粗体；默认选中 `Reject`，选项仅保留 `Reject` 与 `Run`，不展示冗余的 `Decision`、`Deny this tool call`、`Approve and execute` 或 `Reject makes no change.` 文案，也不将批准描述为已经执行。
- 审批正文保留真实完整信息，**不做** 180 字符硬截断或空白压缩（保留命令换行、连续空格、引号与参数结构，完整路径/URL/转义 stdin 内容及已知凭据脱敏后的结构化 MCP 参数，同时清理危险终端控制字符，不对未知字段猜测脱敏）：
  - **Execute**：`Command:`、完整网络权限（`Network access: internet, localhost and LAN` 或 `off`）、真实执行范围（`Execution scope: Sandbox (restricted|full-access)` / `Custom backend`，交互模式附 `· interactive (PTY|pipe)`）。
  - **Write / Edit / Delete**：操作类型（`Write file:` / `Edit file:` / `Delete file:`）、完整目标路径与必要变更规模信息。
  - **Web**：查询词或完整目标 URL 与 `Network access: DeepSeek API (host)`。
  - **外部 MCP**：`MCP tool: <server> · <tool>`（统一走 `format_mcp_display_name()`，无远端工具名时保留完整注册名）、红色风险提示 `Execution: Host (outside sandbox)` 与结构化 `Arguments:`（已知凭据脱敏）。
  - **MCP 管理**：添加/删除的服务名、传输类型、URL 或红色风险提示 `Host command (runs outside the sandbox): <cmd argv>`、鉴权/环境变量与 `Target: Host MCP configuration`。
  - **Write stdin**：目标进程 `execution_id` 与完整转义写入内容、关闭 EOF 或取消操作。
- 批量审批按 `1. ...`、`2. ...` 分段列出全部真实操作，各调用参数严格隔离；当同批次存在指向同一规范路径的多条纯 `edit` 调用（且同路径无 `write` / `delete` 冲突）时，按首次出现位置合并为单条审批动作（标题仅计为 1 次操作，展示 `Edit file: <path>`、`Changes: N merged edits (...)` 及逐条变更行数明细），避免将同一文件的原子合并修改拆成多条重复审批项。

```text
Approval required

Command:
npm install

Network access: internet, localhost and LAN
Execution scope: Sandbox (restricted)

→ Reject
  Run

↑↓ select · Enter confirm · Esc close · F2 reopen
```

### 7.4 安全凭据输入面板

- 当前字段为 `type == "secret"` 时进入安全凭据输入模式：黄色警示标题（`Credential required`；可信 `runtime_auth` 为 `Authentication required`），清晰列出凭据名称与用途，下方紧接黄色边框的独立单行掩码输入区（`•` 掩码，无历史、无粘贴块、无撤销栈残留）。
- 掩码输入界面**不展示**普通问题选项列表、`Other:`、`Recommendation`、额外输入框或内部概念标签（`Secure Input`、`Reference:`、`Scope:`、`Storage: [Session] / Persistent`），也**不再提供**密码输入时的方向键存储切换。
- 字段与安全状态严格隔离：模型声明字段禁止使用系统保留前缀 `__`（如 `__confirm_overwrite__`、`__secret_storage__:*`，在 Schema 与运行时规范化统一校验）；`values` 仅保存普通业务答案，系统创建的存储与覆盖确认步骤使用私有不可序列化标记，绝不返回给模型，且仅对当前实际待保存目标生效（修改目标、存储方式、回退或关闭时立即失效并清空原始凭据）。
- 存储策略由唯一入口 `resolve_secret_storage_policy()` 结合可信宿主运行时信息及消费者约束决定，**不**仅凭 `host` 作用域一律推断持久化，也**不**根据模型生成的文本决定安全策略；未经用户明确确认的 `choose` / `persistent_confirm` 拒绝静默降级提交：
  - **`sandbox` 作用域**：默认仅当前会话使用，告知 `Available only for this session (<NAME> · sandbox).` 与 `The agent receives only the credential name.`（当字段标签已等于凭据引用名时不重复拼接 `<NAME>`）。
  - **`host` 作用域且匹配已配置全局 MCP 服务**：输入前告知 `Confirm encrypted storage on this device in the next step (<NAME> · MCP: <servers>).`，输入后进入独立确认步骤 `Confirm encrypted storage`（默认 `Cancel` / `Store encrypted on this device`），不误称全局 MCP 支持 Session 凭据。
  - **`host` 作用域且未绑定特定已配置 MCP 服务**：掩码输入后进入独立存储选择步骤 `Credential storage`（默认 `This session only` / `Store encrypted on this device`，并明确说明全局 MCP 需要本机加密存储）。
  - **可信 `runtime_auth`**：告知 `Used for this authentication only. Not stored.`，不写入 `SecretStore`。
- 覆盖已有凭据保持独立确认步骤 `Overwrite existing credential?`（`/secrets` 与 Agent 凭据请求共用同一确认流程），红色警告 `Warning: ... already exists and will be replaced.`，默认 `Cancel`。
- 校验错误（如必填为空）以红色显示在底栏提示上方。原始凭据绝不进入普通输入区、`values`、`repr`、ToolMessage、Checkpoint 或日志。

### 7.5 快捷键、状态栏去重与文案规则

- 快捷键提示必须与当前控件及 `Esc` 实际语义一致：
  - 普通人工输入：`↑↓ select · Enter confirm · Esc close`（多选加 `Space toggle`；文本输入为 `Enter submit · Ctrl+J newline · Esc close`；`Other:` 自定义输入为 `Enter submit · Ctrl+J newline · Esc back`；多字段后续步附 `Shift+Tab back`）。
  - 工具审批：`↑↓ select · Enter confirm · Esc close · F2 reopen`。
  - 安全凭据输入：`Enter submit · Esc close · F2 reopen`（`runtime_auth` 与 `/secrets` 为 `Enter submit · Esc cancel`；独立存储/覆盖确认步为 `↑↓ select · Enter confirm · Shift+Tab back · ...`）。
- 状态栏去重由真实交互面板状态（`dialogs.current` 模式/类型与显式 `panel_hint`）驱动，不依赖匹配英文文案关键词；交互面板打开时，状态栏仅显示面板无法替代的运行态、瞬态通知或待处理提示；关闭待处理交互后，状态栏恢复 `<Approval|Input|Pause> still pending · F2 to decide`，原输入草稿、光标位置、附件与主输入框焦点完整恢复。
- 短终端或窄终端下，`render_interaction_viewport` 优先裁减装饰空行并固定标题、选项/错误提示与底栏快捷键；当审批正文、批量操作、风险提示、MCP 参数、凭据说明或覆盖警告超出视口时，展示明确的滚动提示（`↓ N more lines · PgDn` / `↑ A above · ↓ B below · PgUp/PgDn` / `↑ A more lines above · PgUp`），支持 `PgUp`/`PgDn` 与鼠标滚轮完整浏览正文，不以不可展开的 `…` 隐藏关键信息。
- **人称与语言规则**（由 `agent/tools/human_input.py` 工具与字段描述从源头约束，不做正则改写或额外模型改写）：模型生成文案简洁自然并跟随当前对话语言；系统固定文案保持一致术语；不在 `question` 中复述 `fields` 选项；选项使用客观的操作名、方案名或结果描述，**禁止**依赖说话者视角的第一、第二人称（如“我来…”、“你去…”、“I will…”、“You…”）。

---

## 8. 统一配色模板与实时热切换（Theme Templates）

全部 4 套渲染管线（`prompt_toolkit` Chrome、Rich Transcript / Interaction、Pygments 代码高亮与 Companion 侧栏）由唯一的不可变 `TuiTheme` 实例驱动（`agent/cli/theme.py`），通过 `DynamicStyle`、按 `theme.key` 失效的虚拟视口懒渲染与按 `theme` 键控的 `CodeRenderer` 缓存实现无卡顿实时切换。

### 8.1 四层模板结构与 4 套内置预设

- **四层结构**：`palette`（基础调色板，可自动推导缺省语义 Token 与 Companion 配色）→ `tokens`（细粒度语义 Token，含 7 类执行动作动词色、Diff、编辑器、无背景内联补全菜单与交互面板）→ `syntax`（动态合成并缓存 `PygmentsStyle`）→ `companion`（Lain 侧栏底色、边框、强调色、气泡与 4 阶热力图）。
- **4 套内置预设**（默认启用 `lain-violet`）：
  - `lain-violet`（默认）：粉紫暗夜主题（`#0d0a12` 深紫黑画布、`#f18ab6` 樱花粉主强调、`#c084fc` 薰衣草紫次强调，配套粉紫语法高亮、Diff 与 Lain 侧栏一体化配色）。
  - `classic`：经典暗黑青色调（原默认方案：`#08090b` 画布、`#00d7e6` 主强调、`VSCodeDarkPlusStyle`、Lain 经典紫粉 `#F18AB6`）。
  - `tokyo-night`：现代蓝紫冷调暗色主题（`#1a1b26` 画布、`#7dcfff`/`#7aa2f7`/`#bb9af7`）。
  - `terminal`：终端原生透明主题（`canvas_bg` 与表面底色为空，透明继承宿主终端背景，语义色与动作动词映射为标准 ANSI 16 色）。
- **无边框补全菜单不变量**：无论切换至何种内置或自定义主题，`completion-*` 样式规则严禁注入 `bg:`，所有补全行始终继承画布背景。

### 8.2 执行动作动词语义着色

`ToolPreview` 在预览层声明结构化 `action_label` 与 `action_category`，渲染层通过 `_styled_action_heading()` 统一渲染，纯文本快照保持不变：

| 语义分类 | 覆盖动作动词 | `lain-violet`（默认） | `classic` | `tokyo-night` | `terminal` |
|---|---|---|---|---|---|
| `action_command` | `Running`、`Ran` | `bold #f6c177` | `bold #e5c07b` | `bold #e0af68` | `bold yellow` |
| `action_mutation` | `Editing`、`Edited`、`Writing`、`Wrote`、`Created`、`write` | `bold #f18ab6` | `bold #00d7e6` | `bold #7dcfff` | `bold cyan` |
| `action_delete` | `Deleting`、`Deleted`、`Removing MCP Server`、`Removed MCP Server` | `bold #ff5585` | `bold #f47067` | `bold #f7768e` | `bold red` |
| `action_explore` | `Exploring`、`Explored`、`Explore`、`Reading`、`Read`、`Listing`、`Listed`、`Reading Task`、`Read Task`、`Listing MCP Servers`、`Listed MCP Servers` | `bold #c084fc` | `bold #79b8ff` | `bold #7aa2f7` | `bold blue` |
| `action_web_mcp` | `Searching Web`、`Searched Web`、`Fetching`、`Fetched`、`MCP`、`Adding MCP Server`、`Added MCP Server` | `bold #e0aaff` | `bold #c792ea` | `bold #bb9af7` | `bold magenta` |
| `action_agent` | `Running SubAgent`、`SubAgent`、`Asking`、`Asked`、`Compacting`、`Compacted`、`Cancelling Task`、`Requested Task Cancellation`、自定义工具 | `bold #7ee2b8` | `bold #4ec9b0` | `bold #73daca` | `bold green` |
| `action_error` | `Failed`、`Failed (exit N)`、`Failed to start`、`Timed out`、`Cancelled` 及失败卡片前置短语 | `bold #ff5585` | `bold #f47067` | `bold #f7768e` | `bold red` |

### 8.3 实时切换、Live Preview、持久化与自定义模板

- `/theme` 打开交互式主题选择器（提示 `↑↓ preview · Enter apply · Esc revert`），按 `↑` / `↓` 实时预览全屏变色，`Esc` 无损回滚原主题，`Enter` 确认生效并原子持久化至 `~/.deep-agent/ui_state.json`（仅保存非默认项，绝不改写用户手写的 `config.yaml`）。
- 支持 `/theme <name>`（含两段式 `Tab` 补全）直接切换、`/theme reload` 热重载自定义模板目录并刷新当前主题、`/theme export <name>` 导出可编辑 YAML 模板至 `~/.deep-agent/themes/<name>.yaml`。
- 自定义模板支持 `~/.deep-agent/themes/*.yaml|yml|json` 与 `extends` 继承链（带环检测与色值校验）；损坏或非法模板文件安全跳过并输出告警，未知主题名安全回退至 `lain-violet`（`default` 别名自动解析至 `lain-violet`）。
- Companion 默认随主题联动；配置 `companion.follow_theme: false` 时锁定经典 Lain 紫粉配色。

### Companion 侧栏

宽版标题使用 `Companion [ 角色全名 ]`。头像旁保留角色状态、短句、运行模式和连接状态。横向空间不足时先省略 NAVI 或 AOI 前缀，保留行为状态。服务数和操作提示只在服务区出现。

资源条下的摘要按以下顺序排布，标签左对齐，状态右对齐。空闲时共四行，不在相邻状态之间画独立分隔线。

```text
Git                              No repository
Services                         Idle · /watch
Tool Health                            0 calls
✦ Talk To Companion ───────────────────── Lain
```

- Git 有仓库时显示分支和状态。长分支按终端列宽缩略，保留变更数量。无仓库和 clean 用弱色，变更用强调色，错误用失败色。
- Services 有服务时显示运行数，固定服务时追加固定数。行内保留端口映射、点击展开和滚轮滚动。等待监测时显示目标，SSH 断连时仅显示断连状态。高度受限时收缩服务列表，为聊天记录保留至少两行，输入框位置保持不变。
- Tool Health 无调用时不绘制图表或成功率。有调用时展示调用数、成功率和原有热力图。空间不足时标题缩短为 Tools，再省略 success。仅有失败时在图例右侧显示 `× N failed`，统计覆盖当前工具窗口，包括超出图表可见范围的调用。
- 聊天标题用单行星标、细线和角色短名（本机 Lain，SSH Aoi），空记录不显示旁白。沿用侧栏主题色，不依赖图标字体。

#### 头像与协议回退

宽版头像容器占 24 列 × 12 行，窄版使用两行 Kaomoji。仅在直连交互终端且容器完整可见时启用原生图片。

- Kitty Graphics 与 Sixel 根据终端回复和单元格像素尺寸等比居中，Kitty 优先。输出过慢时回退到原生静态首帧。窗口缩放或隐藏后恢复时重新读取像素尺寸。
- 直连 iTerm2（`TERM_PROGRAM=iTerm.app`）用 OSC 1337 按容器列数和行数等比显示静态首帧，无需像素尺寸。静止时不重复发送。
- tmux、GNU Screen、Zellij、缺少图像能力或缺少必要尺寸时使用 24×24 Unicode 半块头像。单色终端用块字符和阴影保留轮廓。隐藏时停止刷新、取消待处理编码并清理图像，退出时恢复输入解析器。

| 角色 | 每帧 | 进入 | 工作循环 | 退出 |
|---|---|---|---|---|
| 玲音 | 180 ms | 0–6 | 7–12 | 13–15 |
| 向日葵 | 170 ms | 0–7 | 8–12 | 13–15 |

帧号从 0 起算。Companion 的 focused 和 observing 共用工作循环，循环区间按相邻帧往返。以首、中、尾记为 1、2、3，转向节奏为 1232321212321，首尾衔接时共用同一帧。待机和等待确认时，两个角色都在第 0 帧停留 4 秒，再以每帧 85 ms 播放 2 → 3 → 2，回到第 0 帧后重复。离开工作状态时先播放退出段，再开始待机循环。进入工作状态时从第 0 帧开始播放进入段。隐藏头像时停止帧刷新。
