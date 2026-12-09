## v0.4.1 更新内容

### 安全加固与凭据边界

- **宿主 SSH 认证端点隔离**：将 `AskPass` 与 `ControlMaster` Unix Socket 移入受保护的私有运行时目录（在 `restricted` 与 `full-access` 下均对沙箱与文件工具不可见），并叠加 256-bit 内存令牌、`SO_PEERCRED`、同 PID/mount namespace 与宿主进程血缘校验。
- **SSH 有效配置、协议层认证绑定与 `known_hosts` 语义**：通过 `ssh -G` 绑定安全相关有效配置并按单公钥固定临时 `known_hosts`；自动提交已保存凭据时在 OpenSSH 协议层锁定对应认证方法（避免 `keyboard-interactive` 提示混淆），同时保留手动 `keyboard-interactive`/OTP/MFA 交互；严格执行 `@revoked` 与文本/二进制 KRL `RevokedHostKeys`，对 `@cert-authority` 与 `KnownHostsCommand` 采用 fail-closed；SFTP 与远端 Worker 强制 `ControlMaster=no` + `ProxyCommand=/bin/false` 杜绝静默直连回退。
- **最小权限按需凭据注入与轮换隔离**：移除旧版泛注入 API `sandbox_env_for_session()`；普通命令默认零托管凭据注入，仅通过显式 `execute(..., secret_refs=[...])` 按需注入并走统一审批门禁；覆盖凭据默认不继承历史消费者授权，仅显式轮换保留既有授权；批量写入回滚失败显式抛出 `SecretRollbackError`。

### 执行生命周期与代码整理

- **执行资源所有权与确认终止**：`SandboxPool` 与 `ExecutionRegistry` 在进程与启动中 Worker 真正确认退出前保留所有权与脱敏凭据 hold，消除未确认清理被重复 `shutdown()`/`reconfigure()` 绕过及启动期 `shutdown()` 过早返回 `True` 的时序缺口。
- **SSH 模块职责拆分**：将 `ssh -G` 有效配置解析、`known_hosts`/KRL 查验与 TOFU 逻辑从 `agent/ssh/askpass.py` 拆出为独立模块 `agent/ssh/known_hosts.py`，保持零循环依赖与架构门禁全绿。

要求 Python 3.12+，运行环境为 Linux 或 WSL2，并具备可用的 Bubblewrap。已安装的用户可运行 `pipx upgrade deep-agent-cli`。

[配置参考](https://github.com/ADaozz/deep_agent_cli/blob/v0.4.1/docs/configuration.md) · [安全凭据管理](https://github.com/ADaozz/deep_agent_cli/blob/v0.4.1/docs/secrets.md) · [沙箱与权限](https://github.com/ADaozz/deep_agent_cli/blob/v0.4.1/docs/sandbox.md) · [终端界面](https://github.com/ADaozz/deep_agent_cli/blob/v0.4.1/docs/tui.md)
