# Deep Agent CLI — 0.4.0 Release Hardening & Security Audit Report

## 1. 审阅基线及最终 Commit

- **Repository**: `https://github.com/ADaozz/deep_agent_cli`
- **Target Base Branch**: `origin/feat/exec-and-secrets`
- **Review Baseline SHA**: `e203f742575d6dea74d45298b9fa5c97814ff0b6`
- **Hardening Working Branch**: `fix/release-hardening-0.4.0`（未合并至 `main`，未推送远程或发布外部包）
- **Final Code Commit (Verified by Release Gate)**: `5546215`（加上本报告提交）

### 分阶段提交记录

| Commit | 阶段 | 摘要 |
|---|---|---|
| `fc62b07` | Phase 1 (P0) | `security(ssh): isolate AskPass and ControlMaster sockets in protected runtime dir` |
| `1d94b87` | Phase 2 (P1) | `security(ssh): bind credentials to pinned host keys, effective config, and prompt kind` |
| `906419c` | Phase 3 (P1) | `security(secrets): prevent silent consumer inheritance and enforce explicit secret_refs` |
| `a212f22` | Phase 4 (P1/P2) | `fix(execution): harden termination confirmation, lock ordering, and worker lifecycle` |
| `b0405c1` | Phase 5 (P2) | `fix(persistence): surface secret rollback errors, fix fd leak, and harden symlink guards` |
| `d3e12b1` | Phase 6 | `test(approval): add Phase 6 approval authority and harness regression suite` |
| `3f129dc` | Phase 7 | `test(integration): add Phase 7 real local bwrap and OpenSSH integration matrix` |
| `ca7a928` | Phase 8 | `perf(stability): add 9-category E2E benchmark, soak leak tests, and bounded env cache` |
| `1258967` | Phase 9 | `docs: align security boundaries, explicit secret_refs, and runtime semantics across docs and prompts` |
| `5546215` | Phase 10 Gate Fix | `fix(execution): preserve legacy InteractiveExecutionBackend compat when secret_refs is omitted` |

---

## 2. 原始审阅问题逐项复核结论

| 编号 | 原始审阅项 | 优先级 | 复核结论 | 修复 Commit | 回归测试 | 验收结果 |
|---|---|---|---|---|---|---|
| **SEC-1** | SSH AskPass Unix Socket 暴露给本地沙箱 | P0 | **已确认成立**（基线实测复现窃密） | `fc62b07` | `tests/test_ssh_real_sshd_integration.py`, `tests/test_phase1_regressions.py` | **PASSED** |
| **SEC-2** | SSH ControlMaster Socket 暴露及异常清理缺口 | P0 | **已确认成立**（基线实测复现劫持） | `fc62b07` | `tests/test_ssh_real_sshd_integration.py` | **PASSED** |
| **SEC-3** | SSH 主机公钥指纹与应用层凭据授权未严格绑定实际连接 | P1 | **已确认成立**（多公钥、配置漂移与 TOCTOU） | `1d94b87` | `tests/test_ssh_identity_and_askpass_binding.py`, `tests/test_phase7_real_ssh_integration.py` | **PASSED** |
| **SEC-4** | AskPass 盲目将已保存凭据提交给任意认证提示 | P1 | **已确认成立**（无提示语义分类与绑定） | `1d94b87` | `tests/test_ssh_identity_and_askpass_binding.py`, `tests/test_phase7_real_ssh_integration.py` | **PASSED** |
| **SEC-5** | SecretStore 覆盖同名同作用域凭据静默继承历史消费者 | P1 | **已确认成立**（无覆盖与轮换语义区分） | `906419c` | `tests/test_secret_hardening.py` | **PASSED** |
| **SEC-6** | `sandbox_env_for_session()` 向每条普通命令泛注入全部会话凭据 | P1 | **已确认成立**（违反最小权限原则） | `906419c`, `5546215` | `tests/test_secret_hardening.py`, `tests/test_credential_injection_and_redaction.py`, `tests/test_phase6_approval_harness_regression.py` | **PASSED** |
| **LIFE-1** | 执行生命周期语义混杂、未确认清理静默上报成功、锁竞态 | P1/P2 | **部分成立且发现 5 处具体缺陷** | `a212f22` | `tests/test_lifecycle_concurrency_hardening.py` | **PASSED** |
| **PERS-1** | `set_secrets_atomic()` 事务承诺、回滚异常吞没与 FD 泄漏 | P2 | **已确认成立**（存在 FD 泄漏、回滚吞错与文档过度承诺） | `b0405c1` | `tests/test_persistence_fault_injection.py` | **PASSED** |
| **APPR-1** | 权限审批、工具门禁与自有 Harness 回归审计 | P1 | **既有设计整体稳固，无审批绕过**（补齐端到端回归） | `d3e12b1` | `tests/test_phase6_approval_harness_regression.py` | **PASSED** |
| **DOCS-1** | 文档与提示词对安全边界、脱敏及持久化承诺一致性 | P2 | **部分文档滞后于加固后实现**（已同步更新） | `1258967` | `tests/test_domain_boundaries.py`, `tests/test_human_input.py`, `tests/test_system_prompt.py` | **PASSED** |

---

## 3. 已确认缺陷与触发条件

### 3.1 SEC-1 & SEC-2 (P0)：SSH AskPass / ControlMaster 暴露给 `full-access` 沙箱

- **源码调用链**：`agent/ssh/askpass.py` (`AskPassSession.start`) 与 `agent/ssh/transport.py` (`SSHConnection.start`) 原先在宿主 `/tmp/da-ap-*` 与 `/tmp/da-ssh-*` 创建 Unix Socket；`agent/execution/layout.py` 在 `full-access` 模式下映射宿主真实 `/tmp`，且未对这两类 Socket 目录施加强制遮罩；同时 `AskPassSession` 仅校验 `SO_PEERCRED` 同 UID（沙箱内进程与宿主同 UID）。
- **基线运行时实测证据（`e203f74`）**：
  - 在真实无网（`--unshare-net`）`full-access` Bubblewrap 沙箱内：
    - 实测直接连接 `/tmp/da-ap-*/s` 读取 AskPass 凭据返回：`EXPLOIT_A_ASKPASS: 0 b'1STOLEN_TEST_PASSPHRASE_12345'`。
    - 实测经 `/tmp/da-ssh-*/*.sock` 复用宿主 `ControlMaster` 在远端执行任意命令返回：`EXPLOIT_B_CONTROLMASTER: 0 HIJACKED_VIA_CONTROLMASTER`。
- **修复与验证**：
  - 在 Layer 0 `agent/core/io_atomic.py` 新增 `private_runtime_dir` / `ensure_private_runtime_dir` / `make_private_runtime_subdir`（优先 `<config_dir>/run` 满足 108 字节 `AF_UNIX` 路径上限；超长时依次回退校验过属主与 `0700` 权限的 `$XDG_RUNTIME_DIR/da-<digest10>` 或 `/tmp/.da-rt-<uid>-<digest10>`）。
  - 在 `layout.py` / `filesystem.py` / `runner.py` 将私有运行时目录纳入受保护路径：`full-access` 下以 `--perms 000 --tmpfs` 强制遮罩、阻止 `extra_mounts` 暴露或揭开、文件工具与 `SSHManager.protected_local_paths` 一致拒绝访问。
  - `AskPassSession` 增加纵深防御：256-bit 仅存内存的 `DEEP_AGENT_ASKPASS_TOKEN`（常量时间 `hmac.compare_digest`，不落盘/不入 argv）、Linux `SO_PEERCRED` UID + PID/mount namespace 核验（`/proc/<pid>/ns/{pid,mnt}`，fail-closed）+ 宿主进程父子血缘校验（`/proc/<pid>/stat`）。
  - 复验结果：`restricted` × `full-access` × 有网/无网 × 3 种路径落点 × 预运行后台探测 × 并发抢占线程全部 `PermissionError`/`FileNotFoundError`，SFTP、动态端口转发、重连与异常清理全部通过。

### 3.2 SEC-3 & SEC-4 (P1)：SSH 凭据未绑定实际连接身份、配置与提示类型

- **源码调用链**：`agent/ssh/manager.py` -> `agent/ssh/askpass.py` (`check_known_host`) -> `agent/ssh/transport.py` (`SSHConnection.start`) -> `agent/ssh/config.py` (`SSHHostProfile.secret_consumer`)。
- **触发条件**：
  1. 目标主机拥有多把受信任公钥（如 `ed25519` + `rsa`）均在 `known_hosts` 中，但凭据仅授权给其中一把指纹；原 OpenSSH 进程读取用户完整 `known_hosts`，可接受另一把公钥并在 AskPass 阶段提交凭据。
  2. `~/.ssh/config` 中 alias 的 `HostName`、`Port`、`User`、`HostKeyAlias`、`ProxyJump`、`ProxyCommand` 发生变化或在预检与连接间发生 TOCTOU 修改，原指纹未覆盖解析后有效配置。
  3. AskPass 回调不区分远程密码提示、特定私钥 passphrase 提示、keyboard-interactive 质询（OTP/2FA）、主机确认提示及未知提示，可能将本地私钥 passphrase 误发给远端密码提示或另一把密钥。
- **修复与验证**：
  - `resolve_ssh_effective_config` 通过 `ssh -G` 完整解析实际有效连接参数；`SSHHostProfile.secret_consumer_for` 绑定有效配置哈希、精确主机公钥指纹与 `(auth_kind, key_path)`。
  - `SSHConnection` 在私有 `sock_dir` 下写入 `0600` 临时单公钥 `UserKnownHostsFile`，同时传 `GlobalKnownHostsFile=/dev/null`、`StrictHostKeyChecking=yes`、`UpdateHostKeys=no`、`-F` 及固化 CLI `-o` 选项，使 OpenSSH 在调用 `SSH_ASKPASS` 之前强制校验精确公钥与配置。
  - `classify_askpass_prompt` 严格区分 `password`、`passphrase`（含 `key_path`）、`keyboard_interactive`、`host_confirm`、`unknown`；`host_confirm`/`keyboard_interactive`/`unknown` 永不自动提交已保存凭据且不持久化质询应答。
  - 首次连接、手动 `prepare_reconnect` 与 `_silent_reconnect` 复用统一 `_resolve_connection_binding` + `_connect_transport` 契约。

### 3.3 SEC-5 & SEC-6 (P1)：凭据覆盖静默继承授权 & 沙箱全量环境注入

- **源码调用链**：`agent/secrets/store.py` (`set_secret`, `set_secrets_atomic`, `sandbox_env_for_session`) -> `agent/runtime/runner.py` -> `agent/execution/{filesystem,backend,process,pool}.py` -> `agent/tools/execute.py`。
- **触发条件**：
  1. `set_secret(..., overwrite=True)` 原先在同名同作用域下无条件合并旧 `consumers`，替换凭据时静默向旧消费者授予新凭据访问权。
  2. `sandbox_env_for_session()` 原先将当前会话所有 `sandbox` 凭据注入每一条普通 `execute` 命令。
- **修复与验证**：
  - `set_secret` / `set_secrets_atomic` 默认 `preserve_consumers=False`；新增显式 `rotate_secret()` / `SecretsPort.rotate()` 与 `revoke_consumer()`；`/secrets update` 使用显式轮换，而 `/secrets set` 覆盖不再静默继承消费者。
  - 新增 `execute(..., secret_refs=[...])` 与 fail-closed `SecretStore.resolve_sandbox_secrets()`：普通命令默认零注入；`host` 作用域凭据、缺失/已撤销/损坏条目一律拒绝；`SSHExecutionBackend` 显式拒绝本地 `secret_refs`；`ask` 审批卡仅在 `secret_refs` 非空时展示 `Credentials:`（保持原有 TUI 黄金快照 100% 不变）；`auto` 模式下携带 `secret_refs` 的 `execute` 及含凭据进程上的副作用 `write_stdin` 一律送 Flash 审查。

### 3.4 LIFE-1 (P1/P2)：终态确认、锁顺序与 Worker 生命周期

- **确认缺陷**：
  1. `CommandSession` 在 `pool.discard()` / `PersistentSandbox.stop()` 未确认退出时仍设置 `_terminal_confirmed = True`，静默报告清理成功。
  2. `BubblewrapBackend.reconfigure()` 未校验 `pool.shutdown()` 返回确认即发布新模式。
  3. `ExecutionRegistry._cancel_and_join()` / `shutdown()` 无共享截止时间与未确认清理告警。
  4. 详见第 5 节并发与死锁新发现问题。
- **修复与验证**：`PersistentSandbox.stop()` 与 `SandboxPool.{discard,stop,shutdown}()` 返回确认布尔值并在终杀后短时回收等待；`CommandSession.terminal_confirmed` 准确反映终止是否确认，未确认时返回显式错误；保留合法后台服务（`nohup ... &` / `setsid`）在持久 Worker 内的既有存活语义；通过 `tests/test_lifecycle_concurrency_hardening.py` 验证。

### 3.5 PERS-1 (P2)：`set_secrets_atomic()` 一致性、FD 泄漏与回滚吞错

- **确认缺陷**：
  1. `agent/secrets/store.py` 备份旧条目时 `os.fdopen(os.open(...)).read()` 未用上下文管理器关闭，泄漏文件描述符。
  2. 写入中途失败回滚时 `except OSError: pass` 静默吞掉回滚失败错误，且未强制清理 `_persistent_cache` / `_persistent_loaded`。
  3. 混合批量写入未区分单文件原子替换与跨文件非 ACID 语义，文档未诚实说明崩溃一致性边界。
- **修复与验证**：
  - 复用 `read_private_bytes` 消除 FD 泄漏；引入 `SecretRollbackError(OSError)` 显式上报回滚故障；写入前预加密全部条目；持久化写盘优先于内存变更并延迟退役旧值；回滚后强制 `fsync` 目录并失效缓存。
  - 通过故障注入测试 `tests/test_persistence_fault_injection.py`（写盘中途失败、`os.replace` 失败、`fsync` 失败、权限拒绝、回滚失败、损坏密文、跨进程缓存失效）全部验证。

---

## 4. 未成立问题及反证

1. **自定义 `extra_tools` 在 `ASK` 模式下是否构成审批绕过**：
   - **判定**：**不成立（符合既定库 API 契约，且已有明确防护边界）**。
   - **反证与证据**：`tests/test_runner.py:131-145`（`test_allow_tool_runs_locally`）与 `tests/test_permission.py:193-223`（`test_custom_interrupt_mapping_is_applied`）明确锁定库模式约定：调用方通过 `create_agent(extra_tools=...)` 注入只读工具默认免审批，有副作用工具显式通过 `interrupt_on=...` 加入审批，且 `agent/bootstrap/factory.py:368-370` 强制禁止覆盖或削弱任何内置 `ask_interrupt_on()` 规则；在 `AUTO` 模式下 `agent/runtime/approval_policy.py:94-95` 对全部 `custom` 工具强制返回 `MANUAL`（转人工审批）；SubAgent 构建时强制 `tools=()` 且 `mcp=None`，绝不继承自定义工具或宿主 MCP。
2. **权限体系是否出现平行审批状态机或绕过 LangChain HITL**：
   - **判定**：**不成立（已有单一权威来源）**。
   - **反证与证据**：`ask` 与 `auto` 全部共用 `agent/tools/catalog.py`（`SIDE_EFFECT_TOOLS` / `write_stdin_is_side_effect`）与 `agent/runtime/permissions.py`（`ask_interrupt_on` / `write_stdin_requires_approval`），由 `HumanInTheLoopMiddleware` / `AutoApprovalMiddleware` 统一执行；Phase 6 端到端测试（542 项既有测试 + 6 项新增端到端测试）证实 `write_stdin` 空轮询不误拦、写/关/取消必拦（含 `AUTO -> ASK` 后的 `approval_guard`）、SSH 接入自动将 `ALLOW` 降级为 `ASK`、HTTP 413 恢复不重放已提交工具副作用。

---

## 5. 新发现问题（审阅中主动发现并已修复）

1. **`SSHConnection.close()` 在 `BaseException` / `KeyboardInterrupt` 下泄漏主进程与 Socket 目录**（`fc62b07` 修复）：原 `close()` 缺少 `try/finally`，二次中断时跳过进程组强杀、stderr 线程回收与 `sock_dir` 清理。
2. **`SSHManager` 在 `ssh -G` 与 `SSHConnection` 中忽略 `self.ssh_config_path`**（`1d94b87` 修复）：导致自定义 SSH 配置文件路径未生效。
3. **OpenSSH 9.6 `HostKeyAlias` 非 22 端口 `known_hosts` 查找键格式差异**（`1d94b87` 修复）：实测 OpenSSH 9.6 对配置了 `HostKeyAlias` 的主机即便使用非 22 端口，查找的也是原样 `alias` 而非 `[alias]:port`。
4. **锁内回调重入死锁风险**（`a212f22` 修复）：`ToolCancelContext.register_callback` 持有非可重入 `_lock` 时直接调用 `callback()`；`RunController.register_child` 持有父 `_lock` 时直接调用 `child.cancel()`。均改为释放锁后再调用。
5. **`RemoteCommand._send_with_ack()` 与 `release()` 竞争导致 15 秒挂起**（`a212f22` 修复）：`_require_open()` 与写入 `_pending_acks` 之间无锁窗口；已统一收归 `_ack_lock` 原子保护。
6. **`PersistentSandbox` `_stderr` 双端队列未加锁 & 延迟脱敏释放在 `_launch_lock` 内执行**（`a212f22` 修复）：已对 `_stderr` 加锁并将延迟释放回调移至锁外执行。
7. **`worker.py` `_killed_before_start` 集合在迟到 `kill` 时无界增长**（`a212f22` 修复）：已引入 `_max_seen_run_id` 边界判断。
8. **`atomic_write_bytes` 未防御零字节短写死循环**（`b0405c1` 修复）：在 `agent/core/io_atomic.py` 增加 `written <= 0` 失败保护。
9. **Session 锁目录、锁文件与 SQLite 数据库缺少符号链接防护**（`b0405c1` 修复）：`SessionLockManager` 使用 `open_private_dir` + `O_NOFOLLOW`，`SessionStore` 显式拒绝符号链接数据库路径。
10. **`EnvironmentCache._entries` 跨长会话切换无容量上限**（`ca7a928` 修复）：增加 64 条 LRU 上限，防止长生命周期多会话 Runner 内存缓增。
11. **自定义 `InteractiveExecutionBackend` 未声明 `secret_refs` 参数的向后兼容缺陷**（`5546215` 修复）：全量 Release Gate 在 `tests/test_execution_projection.py` 中捕获；改为仅在 `secret_refs is not None` 时向下传递，兼顾向后兼容与 fail-closed 安全。

---

## 6. 实际修改文件及核心设计决策

本次从基线 `e203f74` 至 `5546215` 共修改 **48 个文件**（`+5,334 / -443` 行，其中 `agent/` 源码净增约 1,241 行、仍保持 **155 个文件 / 41,835 LOC**，零新增源码文件与零架构层破坏；其余为真实系统级测试、基准与文档）：

- **Layer 0 内核 (`agent/core/io_atomic.py`)**：承载无第三方依赖的私有运行时目录解析、UID/`0700` 校验及零短写保护，避免 `ssh`/`execution`/`sessions` 跨层互引。
- **SSH 子域 (`agent/ssh/{askpass,config,transport,manager,backend}.py`, `agent/cli/ssh_ui.py`)**：不重写 SSH 协议，完全复用系统 OpenSSH，利用 `ssh -G` + 临时单公钥 `known_hosts` + 固化 CLI 参数 + 纵深 AskPass 校验实现连接身份与凭据严格绑定。
- **凭据子域 (`agent/secrets/store.py`, `agent/cli/secrets_ui.py`, `agent/runtime/reconciler.py`)**：严格区分“覆盖替换 (`preserve_consumers=False`)”与“显式轮换 (`rotate_secret`)”；通过 `resolve_sandbox_secrets` 实现按需最小权限注入；显式抛出 `SecretRollbackError` 拒绝吞错。
- **执行与生命周期 (`agent/execution/{layout,filesystem,backend,ports,process,pool,lifecycle,worker,environment}.py`, `agent/runtime/{cancellation,control,approval_policy,runner}.py`, `agent/tools/{execute,human_input}.py`, `agent/cli/interactions.py`)**：复用现有 `CommandSession` / `ExecutionRegistry` / `SandboxPool` / `AutoApprovalMiddleware`，不引入第二套状态机或审批体系。
- **会话持久化 (`agent/sessions/{locks,store}.py`)**：补齐目录 `0700`、`O_NOFOLLOW` 与数据库符号链接拒绝。
- **文档同步 (`README.md`, `docs/{architecture,domain-design,execution,sandbox,secrets}.md`)**：全面对齐真实安全边界与已知限制。

---

## 7. 安全边界变更

| 安全维度 | 基线 (`e203f74`) | 加固后 (`5546215`) |
|---|---|---|
| SSH AskPass Socket | 位于 `/tmp/da-ap-*`，`full-access` 沙箱同 UID 可直连窃取明文凭据 | 位于受保护私有运行时目录，`full-access` 下 `--perms 000 --tmpfs` 遮罩 + 内存 256-bit Token + `SO_PEERCRED` UID + PID/mnt NS + 进程血缘校验 |
| SSH ControlMaster Socket | 位于 `/tmp/da-ssh-*`，`full-access` 沙箱可 `ssh -S` 劫持远端执行 | 位于受保护私有运行时目录，沙箱（`restricted`/`full-access`、有网/无网）与文件工具均不可见/不可连 |
| SSH 身份与凭据绑定 | 仅静态 Profile 字段，未锁定实际协商公钥、有效配置或提示类型 | 绑定 `ssh -G` 有效配置 + 临时单公钥 `known_hosts`（`GlobalKnownHostsFile=/dev/null`、`UpdateHostKeys=no`）+ 提示语义分类（`password` / `passphrase+key_path`），拒绝 `host_confirm`/`keyboard_interactive`/`unknown` 自动提交 |
| 凭据覆盖授权语义 | 同名同作用域覆盖默认合并历史消费者 | 默认 `preserve_consumers=False`；仅显式 `rotate_secret` / `/secrets update` 保留既有消费者 |
| 沙箱命令凭据注入 | 每条命令注入当前会话全部 `sandbox` 凭据 | 默认零注入；必须显式 `execute(..., secret_refs=[...])`，`ask` 展示 `Credentials:`，`auto` 强制经 Flash 审查，`REMOTE_SSH` 显式拒绝 |
| 进程清理与模式切换 | 清理未确认仍标记 `terminal_confirmed=True`；`reconfigure` 不验停机确认 | 显式传播确认布尔值，`terminal_confirmed=False` 明确报错，`reconfigure` 停机失败不发布新模式 |
| 持久化故障与符号链接 | 回滚 `OSError` 被吞、存在 FD 泄漏、锁文件/DB 无 `O_NOFOLLOW`/symlink 检查 | 消除 FD 泄漏、抛出 `SecretRollbackError`、回滚强刷缓存、锁与会话库拒绝符号链接 |

---

## 8. 测试结果与真实运行环境

### 真实运行环境

- **OS / Kernel**: Ubuntu 24.04.4 LTS on WSL2 (`Linux 6.18.33.2-microsoft-standard-WSL2 x86_64`)
- **Python**: `3.12.3` (`.venv/bin/python`, `deepagents==0.7.35`, `pip check` clean)
- **Bubblewrap**: `0.9.0` (`user.max_user_namespaces=63459`, `sandbox_probe.py --require-sandbox` → `SUPPORTED`)
- **OpenSSH**: `OpenSSH_9.6p1 Ubuntu-3ubuntu13.14`, `OpenSSL 3.0.13` (`/usr/bin/ssh`, `/usr/sbin/sshd`)

### Release Gate 实测结果（Commit `5546215`）

| 检查项 | 命令 | 结果 |
|---|---|---|
| 字节码编译 | `.venv/bin/python -m compileall -q agent` | **PASS** |
| 架构 DAG & 冷启动门禁 | `.venv/bin/python -m pytest tests/test_domain_boundaries.py -v` | **50 passed** |
| TUI 黄金快照门禁 | `.venv/bin/python -m pytest tests/test_tui_golden_snapshots.py -v` | **26 passed**（100% 零变更） |
| 全量测试 + 真实 Bubblewrap + 真实 OpenSSH | `REQUIRE_BWRAP_TEST=1 .venv/bin/python -m pytest -q -rs` | **2,419 passed, 5 skipped, 0 failed** (481.48s) |
| 发行包构建 & 校验 | `python -m build --no-isolation --skip-dependency-check` + `twine check` | **PASSED** (`deep_agent_cli-0.4.0.tar.gz` & `.whl`) |
| 隔离虚拟环境安装验证（从 `/tmp`） | `venv` + `pip install --no-deps --no-index *.whl` + `deep-agent --version/--help` + 导入路径与打包资源核验 | **PASSED**（确认从隔离 `site-packages` 加载，含 `worker.py`、`system.md`、`config.example.yaml` 等） |

> 注：全量测试中的 5 项 `skipped` 与基线完全一致，均属环境前置条件，未新增任何 `skip` 或 `xfail`：1 项为非 WSL 剪贴板测试（`tests/test_image_paste_real.py:170`），4 项为未安装 `playwright-cli`（`tests/test_playwright_sandbox.py:39`）。因当前 WSL2 环境无法直连 PyPI HTTPS，打包使用 `--no-isolation --skip-dependency-check`。

### 平台兼容性矩阵（诚实标注）

| 平台 / 终端 | 验证状态 | 说明 |
|---|---|---|
| Python 3.12 (`3.12.3`) | **VERIFIED** | 全部 2,419 项测试与隔离装包实测通过 |
| Ubuntu 24.04 + WSL2 | **VERIFIED** | 真实 Bubblewrap 0.9.0 与真实 OpenSSH 9.6p1 实测通过 |
| Python 3.13 | **UNVERIFIED** | 本机未安装 Python 3.13 解释器 |
| WezTerm | **UNVERIFIED** | 本机无 WezTerm 终端实例 |
| Kitty | **UNVERIFIED** | 本机无 Kitty 终端实例 |
| GitHub Actions 远程状态 | **UNVERIFIED** | 当前网络环境无法访问 GitHub API HTTPS |

---

## 9. 性能前后对比

### 9.1 微基准前后对比（`tests/bench_perf.py --compare /tmp/baseline-perf-0.4.0.json`）

| 基准项 | 基线 `e203f74` (ms) | 加固后 `5546215` (ms) | 对比 |
|---|---:|---:|---:|
| `cold_import_cli_main_ms` | 19.464 | 19.910 | 1.0x |
| `cold_import_catalog_ms` | 17.654 | 16.298 | 1.1x |
| `streaming_redaction_124kb_ms` | 9.008 | 9.203 | 1.0x |
| `output_truncation_2mb_ms` | 26.552 | 27.557 | 1.0x |
| `tui_collapse_1500_write_ms` | 0.735 | 0.819 | 0.9x |
| `tui_collapsed_3000_py_tail_ms` | 0.944 | 1.310 | 0.7x |
| `tui_early_running_500_tick_ms` | 0.173 | 0.103 | 1.7x |
| `companion_sixel_repeat_ms` | 0.001 | 0.001 | 1.0x |
| `companion_pixel_icon_ms` | 0.003 | 0.003 | 0.9x |
| `stream_delta_2500_tokens_ms` | 35.808 | 37.291 | 1.0x |
| `secret_store_sandbox_env_ms` | 0.270 | 0.273 | 1.0x |
| `session_store_startup_30_ms` | 2.682 | 2.737 | 1.0x |
| `mcp_bridge_10_acalls_ms` | 2.278 | 1.726 | 1.3x |

### 9.2 端到端 9 类运行性能实测（`tests/bench_e2e.py`，严格区分冷/热路径）

| 类别 | 指标 | 实测值 | 路径类型 |
|---|---|---:|---|
| **CLI Startup** | `deep-agent --version` 完整子进程启动 | **50.19 ms** | 冷路径 |
| **CLI Startup** | `CliApplication` 首次交互就绪 | **58.70 ms** | 热进程初始化 |
| **Execution** | 首次冷 Worker 启动 + 首条 bwrap 命令 | **26.13 ms** | 冷路径 |
| **Execution** | 热 Worker 命令启动与执行中位数（10 次） | **1.12 ms** | 热路径 |
| **Streaming** | 首输出延迟（TTFO） | **11.17 ms** | 热 Worker |
| **Streaming** | 4 MiB 流式输出背压截断耗时 / 吞吐 | **45.31 ms / 85.03 MB/s** | 热 Worker |
| **TUI** | 1,200 块长转录首次懒渲染 | **16.91 ms** | 冷路径 |
| **TUI** | 1,200 块 20 步视口滚动总耗时 | **196.68 ms** (~9.8 ms/步) | 热路径 |
| **TUI** | 卡片折叠 / 展开平均耗时 | **0.42 ms** | 热路径 |
| **TUI** | 窗口 Resize（120→80→160→100）平均耗时 | **4.72 ms** | 热路径 |
| **SubAgents** | 4 并发 SubAgent 真实 bwrap 执行总耗时 | **56.00 ms** | 并发吞吐 |
| **SubAgents** | 后台 SubAgent 取消排空延迟 | **0.08 ms** | 热取消 |
| **MCP** | 本地 HTTP MCP 冷连接 / 复测连接 | **84.15 ms / 64.70 ms** | 冷 / 热连接 |
| **MCP** | 本地 HTTP MCP 真实工具调用中位数（10 次） | **48.09 ms** | 热调用 |
| **SSH** | 临时 `sshd` 初次连接（含 `ssh -G`、公钥固定与 Worker 初始化） | **471.15 ms** | 冷路径 |
| **SSH** | 手动重连（含重新校验指纹与配置） | **468.74 ms** | 重连路径 |
| **SSH** | 远端热命令执行中位数（10 次） | **4.84 ms** | 热路径 |
| **Secrets** | 按需解析 2/25 条持久化凭据（冷磁盘解密 / 热缓存） | **0.353 ms / 0.108 ms** | 冷 / 热路径 |
| **Secrets** | 256 KB 跨块边界流式精确脱敏 | **6.42 ms** | 流式热路径 |

> 安全与性能权衡说明：SSH 初次连接与重连增加约数十毫秒用于执行 `ssh -G` 配置解析与单公钥 `known_hosts` 固化，换取彻底消除多公钥混淆、配置漂移与 TOCTOU 风险；热路径远端命令（`4.84 ms`）与本地热命令（`1.12 ms`）均无额外开销。

---

## 10. 长时间稳定性结果（`tests/test_phase8_stability_soak.py`）

连续执行 **30 轮真实 Bubblewrap 同步与动态凭据轮换 + 10 轮交互式 `cat` 挂起/写入/取消/删除 + 6 轮真实 OpenSSH `ControlMaster` 连接/执行/断开** 压力循环后实测：

| 稳定性监测指标 | 压测前（预热后） | 压测后 | 净变化 / 结论 |
|---|---:|---:|---|
| 进程 RSS 内存 | 102.5 MiB | 102.9 MiB | **+0.42 MiB**（无持续增长） |
| 打开文件描述符 (`/proc/self/fd`) | 12 | 12 | **0**（无 FD 泄漏） |
| 活动后台线程 (`threading.active_count`) | 4 | 4 | **0**（无线程泄漏） |
| 未回收 / 僵尸子进程 (`/proc/*/stat` `Z`) | 0 | 0 | **0**（无僵尸进程） |
| 私有运行时目录残留 Socket (`cm-*` / `ap-*`) | 0 | 0 | **0**（无失效 Socket 与临时文件残留） |
| `ExecutionRegistry._items` 活跃残留 | 0 | 0 | **0**（有界回收） |
| `SecretStore.retired_count` 退役脱敏引用 | 0 | 0 | **0**（全部回收） |
| `EnvironmentCache._entries` 上限验证（120 会话） | — | 64 | 严格锁定在 `_MAX_ENTRIES = 64` |

---

## 11. 剩余风险与未验证事项

1. **非 root `sshd` 密码认证成功接受路径**：受限于 Linux 非特权进程无法读取 `/etc/shadow`，本机无 root 临时 `sshd` 无法在服务端完成 `/etc/shadow` 密码校验成功；实测已完整验证真实 `/usr/bin/ssh` ↔ `/usr/sbin/sshd` 密码认证握手、隔离 AskPass Socket 传递、`auth_kind="password"` 分类绑定及失败清理不泄密，但真实 PAM/shadow 密码成功登录需在受控 root/容器测试环境进一步确认。
2. **未验证平台与终端**：Python 3.13、WezTerm、Kitty 与远程 GitHub Actions CI 状态因本机环境/离线限制未实测，均明确标记为 **UNVERIFIED**。
3. **既有架构已知边界（非本次缺陷，已在文档诚实声明）**：
   - 精确字符串脱敏与 `SecretStore` 不是完整的 DLP：获得某凭据的命令仍可通过编码/变形或授权网络外发。
   - `set_secrets_atomic` 仅保证单文件原子替换与多记录尽力回滚，不提供跨文件进程硬崩溃（`SIGKILL`/断电）ACID 事务。
   - 离线沙箱（`network=false`）仅隔离直接 IP 网络访问，共享工作区中的文件系统 Unix Socket / FIFO 间接通信属已知限制。
   - 远程 SSH 模式与本地 `full-access` 模式分别受远端用户权限或宿主用户权限约束；脱离进程组的合法后台服务默认在持久 Worker 内保留至显式停止或沙箱关闭。
   - `agent/cli/rendering.py`（1,511 LOC）、`agent/cli/app.py`（1,264 LOC）、`agent/runtime/runner.py`（1,180 LOC）仍为较大协调模块，遵循本次“不作无关目录重构”原则保留现状。

---

## 12. 发布验收结论

**Release Gate Verdict: PASSED（具备合并至目标分支的条件）**

全部 Mandatory Release Criteria 均已满足：
- 已确认的 P0 / P1 / P2 安全与稳定性缺陷全部修复，且均配有真实系统级（Bubblewrap / OpenSSH）或故障注入回归测试；
- 全量测试 **2,419 passed, 5 skipped（与基线完全一致，无新增 skip/xfail）, 0 failed**；
- 架构 DAG 门禁（50/50）与 TUI 黄金快照（26/26）100% 通过，零循环依赖、零 TUI 渲染退化；
- 无已知凭据明文泄露、无未经授权的宿主认证端点访问、无权限审批绕过、无未说明资源泄漏；
- Wheel / sdist 构建、`twine check` 与 `/tmp` 隔离虚拟环境安装验证全部通过；
- 全部文档与工具说明已同步至真实安全语义。

> 本次工作严格限定在独立分支 `fix/release-hardening-0.4.0` 上完成，未合并 `main`、未推送远程、未创建 Release 或发布 PyPI 包；待用户审阅确认后再行合并或发布。
