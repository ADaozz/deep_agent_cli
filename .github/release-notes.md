## v0.4.1 更新内容

### 升级前请检查配置

若使用旧字段 `agent.compaction_threshold`，请将原值迁移到 `agent.compaction.threshold` 并删除旧键，否则启动时会报告配置错误。已有配置和自定义文案不会自动覆盖。

```yaml
agent:
  compaction:
    threshold: 0.60
```

### Companion 与终端体验

- 本机玲音和 SSH 向日葵的空闲摘要精简至四行。长分支保留变更数，服务列表只绘制可见行，工具热力图突出失败次数。SSH 断连时隐藏旧服务。
- Kitty Graphics 和 Sixel 支持动画，直连 iTerm2 使用静态首帧。复用器、单色终端与窄窗口分别使用像素、单色和颜文字回退。
- 手动输入完整斜杠命令时保留补全菜单。运行状态文案支持 `quotes`，兼容旧的 `fgo`。

[本机截图](https://raw.githubusercontent.com/ADaozz/deep_agent_cli/v0.4.1/docs/companion-local.png) · [SSH 截图](https://raw.githubusercontent.com/ADaozz/deep_agent_cli/v0.4.1/docs/companion-ssh.png) · [窄栏截图](https://raw.githubusercontent.com/ADaozz/deep_agent_cli/v0.4.1/docs/companion-compact.png) · [Companion 使用指南](https://github.com/ADaozz/deep_agent_cli/blob/v0.4.1/docs/companion.md)

### 长会话和项目指令

- 自动压缩先精简重复工具输出，仍达到阈值时再生成摘要。支持独立摘要模型和超出上下文窗口后的恢复。
- 使用 `/compact [摘要重点]` 主动压缩已完成的对话。Python API 新增 `runner.context_budget()` 和 `runner.compact_context()`。
- 默认工程规范移至全局 `AGENTS.md`。工作区同名文件优先，两者不合并。使用 `/status` 查看指令来源。

### 交互式命令、SSH 与凭据

- 长命令支持增量输出、后台运行和交互式输入。用 `/stdin` 接管进程输入，按 `Esc` 脱离。
- `/ssh` 支持远端执行、文件传输和端口转发。远程命令使用 SSH 用户的实际权限，不受本地 Bubblewrap 隔离。
- 用 `/secrets` 管理凭据。命令通过 `secret_refs` 按需引用。查看[执行指南](https://github.com/ADaozz/deep_agent_cli/blob/v0.4.1/docs/execution.md)和[安全凭据管理](https://github.com/ADaozz/deep_agent_cli/blob/v0.4.1/docs/secrets.md)。

### 安全加固与凭据边界

- **宿主 SSH 认证端点隔离**：将 `AskPass` 与 `ControlMaster` Unix Socket 移入受保护的私有运行时目录（在 `restricted` 与 `full-access` 下均对沙箱与文件工具不可见），并叠加 256-bit 内存令牌、`SO_PEERCRED`、同 PID/mount namespace 与宿主进程血缘校验。
- **SSH 有效配置、协议层认证绑定与 `known_hosts` 语义**：通过 `ssh -G` 绑定安全相关有效配置并按单公钥固定临时 `known_hosts`；自动提交已保存凭据时在 OpenSSH 协议层锁定对应认证方法（避免 `keyboard-interactive` 提示混淆），同时保留手动 `keyboard-interactive`/OTP/MFA 交互；严格执行 `@revoked` 与文本/二进制 KRL `RevokedHostKeys`，对 `@cert-authority` 与 `KnownHostsCommand` 采用 fail-closed；SFTP 与远端 Worker 强制 `ControlMaster=no` + `ProxyCommand=/bin/false` 杜绝静默直连回退。
- **最小权限按需凭据注入与轮换隔离**：移除旧版泛注入 API `sandbox_env_for_session()`；普通命令默认零托管凭据注入，仅通过显式 `execute(..., secret_refs=[...])` 按需注入并走统一审批门禁；覆盖凭据默认不继承历史消费者授权，仅显式轮换保留既有授权；批量写入回滚失败显式抛出 `SecretRollbackError`。

### 执行生命周期与代码整理

- **执行资源所有权与确认终止**：`SandboxPool` 与 `ExecutionRegistry` 在进程与启动中 Worker 真正确认退出前保留所有权与脱敏凭据 hold，消除未确认清理被重复 `shutdown()`/`reconfigure()` 绕过及启动期 `shutdown()` 过早返回 `True` 的时序缺口。
- **SSH 模块职责拆分**：将 `ssh -G` 有效配置解析、`known_hosts`/KRL 查验与 TOFU 逻辑从 `agent/ssh/askpass.py` 拆出为独立模块 `agent/ssh/known_hosts.py`，保持零循环依赖与架构门禁全绿。

要求 Python 3.12+，运行环境为 Linux 或 WSL2，并具备可用的 Bubblewrap。已安装的用户可运行 `pipx upgrade deep-agent-cli`。

[配置参考](https://github.com/ADaozz/deep_agent_cli/blob/v0.4.1/docs/configuration.md) · [安全凭据管理](https://github.com/ADaozz/deep_agent_cli/blob/v0.4.1/docs/secrets.md) · [沙箱与权限](https://github.com/ADaozz/deep_agent_cli/blob/v0.4.1/docs/sandbox.md) · [终端界面](https://github.com/ADaozz/deep_agent_cli/blob/v0.4.1/docs/tui.md)
