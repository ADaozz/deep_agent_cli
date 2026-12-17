# 安全凭据管理

Deep Agent CLI 提供独立的凭据录入、存储、注入与脱敏链路，目标是在 Agent 需要使用 API Key、Token 或服务密码时，**让模型只接触凭据引用名，不接触明文值**。

---

如从旧版 Python 集成升级，请移除对 `sandbox_env_for_session()` 的调用。只有需要凭据的命令才声明 `secret_refs`，不要把凭据明文写进命令、项目指令或提交到仓库的配置。详见[命令执行参数](execution.md#execute-参数与模式)。

## 核心原则

1. **明文不出宿主凭据边界**：用户通过掩码输入框提交凭据，输入缓冲独立于普通对话历史，不会写入会话记录或返回给模型。
2. **模型只见引用名**：提交完成后，模型收到的工具结果中仅包含凭据引用名（例如 `GITHUB_TOKEN`），不包含明文值。
3. **显式作用域隔离**：凭据严格区分 `sandbox` 与 `host` 两种作用域——`host` 凭据永远不会注入沙箱命令；会话级凭据永远不会被全局 MCP 服务消费。
4. **系统独占确认授权**：存储方式选择与覆盖已有凭据的确认步骤只能由系统创建与提交，模型无法伪造字段 ID 绕过确认。

---

## 凭据录入方式

### 1. Agent 主动请求（`request_human_input`）

当任务需要凭据时，模型可调用 `request_human_input` 并在表单中声明 `type: "secret"` 的字段，同时注明用途与目标作用域（`host` 或 `sandbox`）。

- 终端弹出专用的安全输入面板，用户输入以掩码形式显示，不写入 prompt 历史；粘贴时自动去除换行符。
- 涉及覆盖已有同名凭据或选择存储方式（仅本次会话 / 加密持久化）时，由系统自动追加确认步骤，并在提交前明确展示风险说明与目标位置。
- 系统保留字段命名空间（如 `__confirm_overwrite__`、`__secret_storage__:`）在字段规范化与工具 Schema 入口统一拒绝模型传入，普通业务字段 `values` 与安全授权状态（`_secret_values`、`_secret_confirmed_storages`、`overwrite_confirmed`）严格分离。

### 2. 用户手动管理（`/secrets`）

在 TUI 中输入 `/secrets` 可随时查看、新增、更新（轮换）、覆盖或删除托管凭据：

- 查看当前已管理的凭据清单（名称、作用域、存储位置与授权消费者），界面始终不显示明文。
- 新增或覆盖凭据（`set_secret(..., overwrite=True)`）默认**不**继承历史消费者授权（`preserve_consumers=False`），防止替换凭据时静默扩大授权范围；仅对既有消费者进行显式凭据轮换（`/secrets update` / `rotate_secret()`）时才保留已有消费者授权。
- 删除或撤销凭据后立即从对应存储中移除，并更新脱敏集合状态（已运行进程通过引用计数 hold 保留旧值脱敏，进程退出后自动回收）。

---

## 命名与存储模型

### 引用名规则

凭据引用名必须匹配合法环境变量格式 `[A-Za-z_][A-Za-z0-9_]*`，且禁止使用可能劫持加载器或沙箱运行环境的保留变量名（`RESERVED_SECRET_NAMES`）以及 `LC_*` 前缀，包括：

`PATH`、`HOME`、`PWD`、`TMPDIR`、`USER`、`LOGNAME`、`SHELL`、`TERM`、`LANG`、`LC_ALL`、`LD_PRELOAD`、`LD_LIBRARY_PATH`、`LD_AUDIT`、`PYTHONPATH`、`PYTHONHOME`、`PYTHONSTARTUP`、`NODE_OPTIONS`、`BASH_ENV`、`ENV`、`IFS`、`DEEP_AGENT_CONFIG`、`DEEP_AGENT_EXECUTION_OWNER`。

### 存储方式（`SecretStore`）与持久化一致性

| 存储类型 | 标识 | 生命周期与落盘方式 |
|---|---|---|
| **会话内存** | `session` | 仅存于当前进程内存，进程或会话结束后自动消失，不落盘。 |
| **加密持久化** | `persistent` | 使用 Fernet 对称加密存储在 `~/.deep-agent/secrets/` 下；目录权限强制 `0700` 且拒绝符号链接，密钥与凭据条目权限 `0600`，写入加文件锁（`fcntl`），单条记录采用临时文件 `fsync` + `os.replace` + 父目录 `fsync` 原子替换。 |
| **环境变量** | `environment` | 读取宿主环境已有变量（只读引用，不由凭据面板直接覆写宿主进程环境）。 |

多条记录批量写入（`set_secrets_atomic`）的诚实语义边界：

- 写入前先完成全部记录的校验与加密，尽量避免写到中途因校验失败产生部分提交；
- 若单条落盘失败，会执行尽力回滚并强制刷新磁盘缓存；若回滚本身失败，绝不吞掉异常，而是抛出显式 `SecretRollbackError`；
- **非跨文件数据库事务**：单文件 `os.replace` 仅保证单条记录崩溃原子性，若在多条记录顺序替换期间发生进程硬崩溃（`SIGKILL` / 断电），跨文件并不具备 ACID 事务一致性。

---

## 作用域与注入边界

### `sandbox` 作用域（最小权限按需注入）

- 仅用于本地沙箱内的 `execute` 命令。
- **默认零注入**：普通 `execute` 命令默认不注入任何托管凭据，避免无关命令接触当前会话全部凭据。
- **显式声明 `secret_refs`**：模型仅在命令确实需要时通过 `execute(..., secret_refs=["NAME"])` 声明引用名；系统在命令启动时通过 `resolve_sandbox_secrets()` 严格校验（fail-closed：拒绝 `host` 作用域、缺失、已撤销或损坏条目），仅注入该命令子进程环境，绝不污染持久 Worker 全局环境。
- **统一审批门禁**：`ask` 模式下审批卡片展示 `Credentials: NAME`（不含明文）；`auto` 模式下携带 `secret_refs` 的 `execute` 以及对含凭据交互进程的有副作用 `write_stdin` 一律路由至 Flash 审查，不走离线受限沙箱静默放行。
- **禁止跨边界传递**：`host` 作用域凭据永远不会注入沙箱；本地 `sandbox` 凭据永远不会转发到远程 SSH 主机（`SSHExecutionBackend` 显式拒绝 `secret_refs`）。

### `host` 作用域（MCP、SSH 与宿主服务）

- 用于宿主消费者（全局 MCP 服务与 `/ssh` 远程认证）。全局 MCP 仅消费加密持久化（`persistent`）凭据；`/ssh` 密码或私钥 passphrase 支持按用户选择存为 `session`（本次会话内存）或 `persistent`（Fernet 加密落盘供下次 `/ssh <alias>` 免输复用）。
- **消费者绑定、实际连接身份与配置指纹**：
  - MCP 凭据绑定服务器名称、传输方式与完整配置/命令参数指纹；配置变更或移除服务自动吊销旧授权。
  - SSH 凭据绑定经 `ssh -G` 解析后的安全相关有效配置（`HostName`、`Port`、`User`、`HostKeyAlias`、`ProxyJump`、`ProxyCommand`、规范化 `IdentityFile`、`IdentityAgent`、`IdentitiesOnly`、`PreferredAuthentications`、`PasswordAuthentication`、`KbdInteractiveAuthentication`、`PubkeyAuthentication`、`KnownHostsCommand`、`RevokedHostKeys`）、精确的远端主机公钥 SHA256 指纹以及认证方式（`password` 与特定规范化私钥路径的 `passphrase` 严格区分）。自动提交已保存凭据时在 OpenSSH 协议层显式锁定对应认证方法（保存密码锁定 `PreferredAuthentications=password` + `KbdInteractiveAuthentication=no` + `PubkeyAuthentication=no`；保存 passphrase 锁定 `PreferredAuthentications=publickey` + `IdentitiesOnly=yes` + 精确 `IdentityFile` + `PasswordAuthentication=no` + `KbdInteractiveAuthentication=no`），不单独依赖提示文本判断；手动交互认证（含 `keyboard-interactive` / OTP / MFA）继续可用且绝不自动保存。连接时生成临时单公钥 `UserKnownHostsFile`（并保留匹配的 `@revoked` 条目）且启用 `GlobalKnownHostsFile=/dev/null`、`UpdateHostKeys=no`、`KnownHostsCommand=none` 与固化单值选项，拒绝 `@revoked` / `RevokedHostKeys` 吊销公钥，对暂不支持的 `@cert-authority` 与 `KnownHostsCommand` 采用 fail-closed。诚实边界：为兼容 `~/.ssh/config` 中的 `ProxyJump` 别名与常规传输选项，连接仍保留 `-F` 配置文件解析，因此单值安全选项由 CLI `-o` 优先固化，但多值/非固化指令（如 `Include` 或动态追加的 `IdentityFile`）在极端并发篡改窗口下无法完全消除 TOCTOU，需结合 `AskPass` 精确路径校验共同防御。首次连接、手动重连与静默自动重连共用同一安全契约。
- **宿主认证端点隔离**：SSH `AskPass` 与 `ControlMaster` Unix Socket 统一置于受保护的私有运行时目录（优先 `<config_dir>/run`，超过 Unix Socket 路径长度限制时回退至 `$XDG_RUNTIME_DIR/da-<digest>` 或 `/tmp/.da-rt-<uid>-<digest>`，权限 `0700`）；该目录在 `restricted` 与 `full-access` 下均对沙箱不可访问（`full-access` 下以 `--perms 000 --tmpfs` 遮罩且禁止额外挂载揭开），文件工具同样拒绝访问。`AskPass` 同时校验仅存内存的 256-bit `DEEP_AGENT_ASKPASS_TOKEN`、Linux `SO_PEERCRED` 同 UID、同 PID/mount namespace 以及宿主进程父子血缘关系；凭据绝不出现在命令行参数、磁盘文件或模型上下文中。

---

## 流式输出脱敏与已知边界

所有可能暴露给模型或写入界面的文本通道均经过 `StreamingSecretRedactor` 脱敏处理，包括：

- `execute` 实时流式输出与最终返回内容
- 审批面板摘要与完整命令预览
- 工具卡片标题、工具输出与 SubAgent 摘要日志

脱敏规则与诚实边界：

1. **精确替换与退役引用保护**：脱敏基于已知凭据明文的精确匹配替换为 `$名称`（例如 `$GITHUB_TOKEN`），并在命令启动时固定本次注入的引用集合（含命令运行期间被更新、轮换或移除的已退役引用，确保该命令剩余输出仍可脱敏；当相关命令退出且无存活孤儿进程占用 hold 后自动回收内存）。
2. **不是完整的数据防泄露系统（DLP）**：`SecretStore`、精确字符串脱敏与工具审批无法阻止已获得某凭据的任意命令对其进行编码、切分、反转、加密变形（如 Base64、Hex、逐字符打印）或经授权网络外发。只有确实信任该命令操作时才应批准其 `secret_refs` 与网络能力。
3. **沙箱内 `sudo` 提权保持禁用**：Bubblewrap 沙箱启用 `NoNewPrivs` 语义，不会为运行时密码提权放开特权边界。

更多沙箱隔离与审批边界说明，请参见 [沙箱与权限](sandbox.md)。
