<div align="center">

# Deep Agent CLI

**面向 Linux 与 WSL2 的沙箱化终端 Coding Agent**

<p>
  <img src="https://img.shields.io/badge/version-v0.4.1-f18ab6?style=flat-square&labelColor=18131e" alt="v0.4.1" />
  <img src="https://img.shields.io/badge/python-3.12%2B-b7a8c6?style=flat-square&labelColor=18131e" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20WSL2-6fb3bf?style=flat-square&labelColor=18131e" alt="Linux / WSL2" />
  <img src="https://img.shields.io/badge/license-MIT-a08e9b?style=flat-square&labelColor=18131e" alt="MIT License" />
</p>

<p>
  <a href="#功能概览">功能概览</a> ·
  <a href="#companion">Companion</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#模型与扩展">模型与扩展</a> ·
  <a href="#权限沙箱与凭据">权限、沙箱与凭据</a> ·
  <a href="#架构概览">架构概览</a> ·
  <a href="docs/README.md">完整文档</a>
</p>

</div>

<br />

**Deep Agent CLI**（`deep-agent`）运行在 Linux 与 WSL2 终端中，用于在当前项目目录下阅读代码、编辑文件、执行沙箱命令并管理多步骤开发任务。

所有工具调用与命令输出都会实时显示在终端转录区，默认在文件改动、命令执行、网页工具和外部 MCP 调用前请求确认，命令通过 Bubblewrap 在隔离环境中运行。如需在其他 Python 程序中复用运行核心，可使用 [Python API](docs/library.md)。

> 当前版本为 **v0.4.1**。升级前请将旧配置 `agent.compaction_threshold` 迁移到 [`agent.compaction.threshold`](docs/configuration.md#agent-说明agent)。在稳定版发布前，配置格式、会话存储结构与 Python API 仍可能出现不兼容变更。

---

## 功能概览

### 终端交互与会话

在项目目录运行 `deep-agent` 进入交互式界面，每轮对话的思考内容、工具调用、文件改动与命令输出按顺序展示在主转录区：

- **工具卡片与 Diff 审阅**：每次文件修改和命令执行显示状态、耗时与摘要；`Ctrl+R` 在原卡片展开完整 Diff，`Ctrl+O` 折叠或展开工具输出，`Ctrl+T` 折叠或展开思考内容。
- **运行中介入与排队**：Agent 运行期间，按 `Enter` 发送 steering 指令介入当前轮次，按 `Alt+Enter` 排队后续任务（`Alt+↑` 可撤回输入框），按 `Esc` 取消当前轮次，`/pause` 在下一个模型安全点暂停。
- **交互面板与会话恢复**：审批、补充提问和敏感信息录入通过独立交互面板完成，按 `F2` 可重新打开挂起的面板；会话保存在 SQLite 中，可通过 `deep-agent resume` 按摘要或 ID 前缀恢复。
- **长会话**：系统先精简重复的工具输出，仍超出阈值时再生成摘要。可用 `/compact 保留测试失败原因和待办事项` 主动指定摘要重点。详见[上下文压缩](docs/tui.md#上下文压缩)。

### 交互式命令执行

命令在 Bubblewrap 持久 Worker 中执行，支持前后台切换与标准输入交互：

- **实时输出与后台运行**：命令支持设置 `yield_time`；到期时若进程仍在运行，工具先返回当前输出与 `execution_id`，进程继续在后台执行。支持 Pipe 与 PTY 两种模式。
- **标准输入控制**：Agent 可通过 `write_stdin` 向运行中的进程写入输入、轮询输出或终止进程；用户也可以在终端输入 `/stdin` 接管交互输入（PTY 下 `Ctrl+C` / `Ctrl+D` 发送信号，Pipe 下取消或关闭输入，`Esc` 脱离而不终止进程）。
- **代码搜索**：沙箱内置只读挂载的 `rg`（ripgrep），用于代码搜索与文件查找。
- **远程 SSH 操作（`/ssh`）**：通过系统 OpenSSH `ControlMaster` 连接远程主机，在远端常驻零依赖标准库 Worker，将命令执行、文件工具与 SubAgent 整体切到远端主机，支持 `SecretStore` 凭据复用、TOFU 主机密钥确认、受审批的文件传输（`ssh_upload` / `ssh_download`）与动态本地端口转发（`/ssh forward`）；右侧角色切换为 Muko Aoi，同步展示远端资源、Git 与服务监控。

### SubAgent 委派

对于可以拆分为独立子问题的任务，主 Agent 可通过 `start_task` 启动独立上下文的 SubAgent：

- **同步与后台执行**：同步子任务可在深度上限内继续向下委派；根 Agent 还可启动后台叶子子任务，终态结果由 Runtime 自动回送至下一个模型边界。
- **界面与配额限制**：TUI 为每个子任务显示独立卡片与状态（`Ctrl+A` 展开或折叠最终结果），内部思考与工具输出不写入主上下文。默认配额为每父节点 4 个并发、全树 10 个、最大嵌套 2 层，且在 `ask` 权限模式下不提供 `start_task`。

### Companion

终端达到 **120 列 × 32 行** 时，右侧显示 Companion。本机由玲音（Lain Iwakura）显示项目状态，连接 `/ssh` 后切换为向日葵（Muko Aoi），跟踪远端工作区。

| 本机 · 前端与 API 服务 | SSH · 推理服务与端口转发 |
|:---:|:---:|
| ![玲音侧栏，查看 Vite 和 Uvicorn 的端口与工具成功率](https://raw.githubusercontent.com/ADaozz/deep_agent_cli/v0.4.1/docs/companion-local.png) | ![向日葵侧栏，展开 vLLM 资源卡片并显示一次工具失败](https://raw.githubusercontent.com/ADaozz/deep_agent_cli/v0.4.1/docs/companion-ssh.png) |

截图使用演示数据。右图的 `:8000→18000` 表示远端 8000 端口转发到本机 18000。

- **查状态**。Git 变更、服务端口和最近 60 次已完成工具调用的成功率集中显示。监控与 `/lain stats` 不调用模型。
- **看进程**。单击服务或输入 `/watch <PID 或进程名>`，展开 CPU、GPU、内存与磁盘 I/O。最多同时展开两个进程树。
- **问当前会话**。按 `Ctrl+→` 进入侧栏，或输入 `/lain 最近失败的是哪个工具？`。独立模型只读查询会话和源码，不能执行命令或改写文件。

[查看窄栏截图、头像协议与故障排查](docs/companion.md#头像与终端兼容性)

---

## 快速开始

### 环境要求

- **操作系统**：Linux 或 Windows WSL2（需要交互式终端；原生 Windows、macOS 与 WSL1 不支持 Bubblewrap 沙箱）
- **运行依赖**：Python `3.12+`、`bubblewrap`（`bwrap`）
- **模型接口**：任意兼容 OpenAI Chat Completions 或 Responses 接口的模型服务
- **可选**：运行 Node.js 编写的 stdio MCP 服务或 Node 工具时，推荐使用 Node.js 24 最新补丁版；`ripgrep` 随 Python 依赖自动安装

Ubuntu / WSL2 若遇到 user namespace 限制，请参考 [沙箱排查](docs/sandbox.md#排查ubuntu--wsl2)。

### 1. 安装

```bash
# Debian / Ubuntu
sudo apt install pipx bubblewrap
pipx ensurepath

# 重新打开终端后安装
pipx install deep-agent-cli
deep-agent --version
```

系统默认 Python 低于 3.12 时，可使用 `pipx install --python /path/to/python3.12 deep-agent-cli`。

### 2. 初始化与配置

进入目标项目目录首次运行 `deep-agent`，程序会生成 `~/.deep-agent/config.yaml`、全局 `AGENTS.md`、Skills 目录和 Companion 提示词后退出（不会覆盖已有配置）：

```bash
cd ~/projects/my-app
deep-agent
```

> 配置、Skills 与按键配置目录必须位于工作区之外，**不要将家目录或其上层目录作为工作区**。

默认模板使用 `deepseek/deepseek-flash`，在当前 Bash 会话中设置 API Key：

```bash
read -rsp 'DeepSeek API key: ' DEEPSEEK_API_KEY
export DEEPSEEK_API_KEY
printf '\n'
```

使用其他模型服务时，编辑 `~/.deep-agent/config.yaml`：

<details>
<summary>查看最小模型配置示例</summary>

```yaml
llm:
  default: deepseek/deepseek-flash
  timeout: 60
  models:
    deepseek:
      base_url: https://api.deepseek.com/v1
      api_key: ${DEEPSEEK_API_KEY}
      api: chat_completions
      reasoning_efforts: [none, low, high, max]
      models:
        deepseek-flash: {}
```

`api` 必须与服务端点一致（省略时默认为 `responses`，不会自动判断）。完整配置说明见 [配置参考](docs/configuration.md)。

</details>

### 3. 启动任务

再次运行 `deep-agent`，先尝试一个只读任务：

```text
阅读当前项目，列出程序入口、关键模块和测试命令，并注明对应文件。
暂不修改文件或执行命令。
```

在默认 `ask` 模式下，涉及文件修改或命令执行的操作会暂停等待确认：按 `Ctrl+R` 展开完整 Diff，按 `F2` 打开或返回审批面板。

<details>
<summary>恢复会话与升级</summary>

```bash
# 按会话摘要交互式选择
deep-agent resume

# 按会话 ID 或前缀恢复
deep-agent resume 01a08aae

# 升级
pipx upgrade deep-agent-cli
```

</details>

---

## 模型与扩展

- **模型配置与切换**：`config.yaml` 支持按来源（provider）配置多个 OpenAI 兼容端点，支持 `chat_completions` 与 `responses`、自定义 `headers`（含 `{session_id}` 占位）、模型上下文窗口、图片输入能力和 `reasoning_efforts`。空闲时通过 `/model` 选择模型；运行中按 `Ctrl+P` / `Alt+P` 排队切换，在下一次模型调用前生效。
- **MCP 服务**：通过 `~/.deep-agent/mcp.json` 与 `/mcp` 管理 stdio 和 Streamable HTTP MCP 服务，支持 Bearer Token 与 OAuth 认证。所有 MCP 连接运行在宿主进程中，详见 [MCP 集成](docs/mcp.md)。
- **Skills 与项目指令**：优先加载工作区根目录的 `AGENTS.md`，缺失或为空时使用全局指令，`/status` 可查看文件来源；通过 `~/.deep-agent/skills/` 与项目内 Skills 复用操作流程，终端内通过 `/skill` 选择插入。

---

## 权限、沙箱与凭据

| 控制层 | 机制 | 行为说明 |
|---|---|---|
| **权限模式** | `ask` / `auto` / `allow` | `ask` 对副作用工具逐次审批；`auto` 结合规则、Flash 审查与人工兜底；`allow` 免审批，可在已验证的本地沙箱或显式连接的 SSH 后端启用。运行中可通过 `/permission` 切换。 |
| **沙箱隔离** | Bubblewrap（`restricted` / `full-access`） | 命令默认在无网、隔离 HOME 与显式挂载的持久沙箱中运行；启动自检失败时拒绝回落到宿主执行。运行中可通过 `/sandbox` 切换。 |
| **凭据管理** | `SecretStore` + `StreamingSecretRedactor` | 通过 `request_human_input` 或 `/secrets` 以掩码输入录入凭据；Agent 只接收引用名，明文保存在宿主会话内存或 Fernet 加密存储（`0700`/`0600`）中。普通命令默认零注入，需通过 `execute(..., secret_refs=[...])` 按需注入 `sandbox` 凭据；SSH `AskPass` / `ControlMaster` 端点隔离在受保护私有运行时目录并绑定有效配置、单公钥指纹与提示类型。 |

已知边界：本机文件工具经本地 Backend 访问授权路径；`full-access` 模式按当前系统用户权限读写宿主文件系统（仍遮罩配置目录与私有运行时目录、只读保护安装路径）；远程 SSH 执行无本地 Bubblewrap 沙箱隔离且不转发本地 `sandbox` 凭据；Web 与 MCP 在 CLI 宿主侧运行；输出脱敏仅针对已知凭据明文做精确匹配替换，不是完整的防泄露系统（DLP）；沙箱内 `sudo` 提权保持禁用。详情见 [沙箱与权限](docs/sandbox.md) 与 [安全凭据管理](docs/secrets.md)。

---

## 架构概览

```mermaid
flowchart TD
    L4["组装根 Composition Root (agent/bootstrap)"]
    L3["交互呈现 Presentation (agent/cli · ModalHost, agent/companion)"]
    L2["应用编排 Application (agent/runtime · AgentRunner · reconciler)"]
    L1["领域契约与适配器 (models, sessions, execution, ssh, mcp, tools, subagents, middleware, secrets)"]
    L0["纯标准库内核 Layer 0 (agent/core/*, agent/redaction.py)"]

    L4 --> L2
    L4 --> L1
    L3 --> L4
    L3 --> L2
    L3 --> L1
    L2 --> L1
    L1 --> L0
    L2 --> L0
    L3 --> L0
```

项目采用五层整洁架构（Clean Architecture + DIP），单向向内依赖，并由 AST 门禁确保零循环依赖与毫秒级冷启动（`agent` / `agent.cli.main` 冷导入不预加载重型第三方库）。Terminal UI（所有弹窗统一托管于可编程 `ModalHost`）与 Python API 共同调用 `AgentRunner` 及其类型化端口（`runner.secrets` / `runner.executions` / `runner.tasks`），运行状态通过 `RunEvent` 事件流回传界面与 Companion；图装配、工具执行、SubAgent 委派、SSH 远端执行与 Bubblewrap 沙箱分别由独立子域负责。详细设计见 [系统架构](docs/architecture.md) 与 [领域设计](docs/domain-design.md)。

---

## 文档导航

完整目录与阅读索引见 **[文档总览](docs/README.md)**。

| 类别 | 文档 | 内容 |
|---|---|---|
| **使用与配置** | [配置参考](docs/configuration.md) | 模型来源、接口类型、沙箱挂载、UI、快捷键与环境变量 |
| | [终端交互指南](docs/tui.md) | 斜杠命令、快捷键、队列介入、交互面板、图片与会话管理 |
| | [Companion](docs/companion.md) | 角色头像、终端兼容性、进程树资源监控（`/watch`）、Tool Health 热力图与只读对话 |
| **机制与安全** | [沙箱与权限](docs/sandbox.md) | Bubblewrap 隔离、网络边界、Ask/Auto/Allow 与 WSL2 排查 |
| | [交互式命令执行](docs/execution.md) | 持久 Worker、Pipe/PTY、前后台 `write_stdin` / `/stdin` 与代码搜索 |
| | [安全凭据管理](docs/secrets.md) | 掩码录入、作用域隔离、Fernet 持久化、MCP 消费绑定与流式脱敏 |
| | [SubAgent 委派](docs/subagents.md) | 同步与后台委派、并发配额、深度限制与隔离摘要日志 |
| | [MCP 集成](docs/mcp.md) | `mcp.json` 配置、stdio/HTTP/OAuth、身份展示与运行边界 |
| **架构与开发** | [系统架构](docs/architecture.md) | 运行时分层、图装配、工具注册表、中间件与事件流 |
| | [Python API](docs/library.md) | `AgentRunner`、`create_agent`、中断处理与自定义工具 |
| | [开发与测试](docs/development.md) | 本地开发环境、pytest 标记、沙箱测试与贡献规范 |

---

## License

基于 [MIT License](LICENSE) 开源。
