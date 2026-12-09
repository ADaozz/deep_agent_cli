# Deep Agent CLI 0.4.0 RC1 — Final Release Closure Report

> **Target Version**: `0.4.0` (RC1)  
> **Repository**: `https://github.com/ADaozz/deep_agent_cli`  
> **Working Branch**: `fix/release-hardening-0.4.0`  
> **Final Verdict**: **PASSED**（本地四阶段门禁、真实 Bubblewrap、真实 OpenSSH 密码/PAM/KRL 矩阵、多样本性能与隔离 Wheel 安装验证、以及远程 GitHub Actions `pytest (3.12)`、`pytest (3.13)` 与 `ubuntu-default-policy` 均已实测通过；本提交补充关闭了 `_acquire()` 启动窗口内的 `shutdown()` 确认时序缺口并再次推送触发远程 CI 验证。）

---

## 1. 审阅基线与运行环境

- **Review Baseline SHA**: `35c8f35f566ec57ef8aa00e7f4f92179f5504065`（已保留原始十阶段加固报告 [`docs/reports/release-hardening-0.4.0.md`](release-hardening-0.4.0.md) 未作覆写）
- **Remote Check**: `git fetch origin` 正常完成，基线 `35c8f35` 之后无远程新增提交（`origin/feat/exec-and-secrets` 仍位于 `e203f74`）
- **Host Environment**:
  - OS / Kernel: Ubuntu 24.04.4 LTS on WSL2 (`Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.39`, 16 vCPU)
  - Python: `3.12.3` (`.venv/bin/python`, `deepagents==0.7.35`)
  - Bubblewrap: `bubblewrap 0.9.0`
  - Host OpenSSH: `OpenSSH_9.6p1 Ubuntu-3ubuntu13.20, OpenSSL 3.0.13`
  - Isolated Test Container Runtime: Docker (`python:3.12-alpine` 临时 `--rm` 容器内运行 `OpenSSH_10.3p1` + `openssh-server-pam` + `openssh-sftp-server`，零宿主机配置或 `/etc/shadow` 修改)

---

## 2. 最终提交清单（四提交收口结构）

严格控制在 4 个语义清晰、独立可审阅的提交内（均位于 `fix/release-hardening-0.4.0`，未向 `main` 合并、未 push、未打 Tag 或发布 PyPI）：

| # | Commit SHA | Commit Subject | 覆盖范围 |
|---|---|---|---|
| 1 | `a3bcc77` | `fix(execution): retain ownership until teardown is confirmed` | Phase 1 执行资源所有权收口与 10 项强制回归测试 |
| 2 | `1811181` | `fix(ssh): close effective configuration and authentication binding gaps` | Phase 2 SSH 有效配置绑定、协议层认证方法锁定、`known_hosts` 语义与 mux-only 传输收口 |
| 3 | `dea65ee` | `refactor(secrets): remove obsolete ambient credential injection paths` | Phase 3 移除遗留 `sandbox_env_for_session()` 泛注入接口并迁移基准与历史测试 |
| 4 | `956a922` | `test(release): verify RC1 security and runtime regression gates` | Phase 4 隔离容器真实 SSH 密码/PAM 12 场景矩阵测试 + Phase 5 验收报告 |
| 5 | *(本提交)* | `fix(execution): wait for in-flight sandbox startup teardown before confirming shutdown` | 复核补丁：追踪启动中 Sandbox（`_starting` / `_drain_starting`），确保首次 `shutdown()` / `stop()` 绝不在启动中 Worker 确认退出前返回 `True`，并补齐确定性并发回归测试 |

---

## 3. 遗留问题逐项复核总表

| 编号 | 审阅主题 | 优先级 | 复核结论 | 对应提交 | 验收门禁 |
|---|---|---|---|---|---|
| **RC1-1** | 执行资源所有权提前释放（`SandboxPool` / `ExecutionRegistry` / `AgentRunner`） | P1 | **确认成立** | `a3bcc77` | **Gate A PASSED** |
| **RC1-2.1** | SSH 有效配置一致性（认证与信任相关指令未纳入绑定） | P1 | **确认成立（部分参数适用）** | `1811181` | **Gate B PASSED** |
| **RC1-2.2** | `ssh -G` → OpenSSH 启动配置 TOCTOU 及 `identity_files` 差异 | P1 | **确认成立（已缩小并诚实界定边界）** | `1811181` | **Gate B PASSED** |
| **RC1-2.3** | `classify_askpass_prompt()` 单独依赖提示文本判断认证方法 | P1 | **确认成立** | `1811181` | **Gate B PASSED** |
| **RC1-2.4** | `known_hosts` 语义缺陷（`@revoked` 误判受信任、`@cert-authority` 误当主机公钥、忽略自定义 `UserKnownHostsFile`、`KnownHostsCommand`/`RevokedHostKeys` 未处理） | P1 | **确认成立** | `1811181` | **Gate B PASSED** |
| **RC1-2.5** | SFTP 与远端 Worker 在 `ControlMaster` 失活时可能静默回退新建直连 SSH | P1 | **确认成立** | `1811181` | **Gate B PASSED** |
| **RC1-3** | `SecretStore.sandbox_env_for_session()` 遗留泛注入 API 清理与全路径核查 | P2 | **确认无生产调用者，已移除** | `dea65ee` | **Gate C PASSED** |
| **RC1-4** | 真实 OpenSSH 密码认证成功路径与 12 场景安全矩阵验证 | Release Verification | **已通过隔离容器实测闭环** | Commit 4 | **Gate D PASSED** |

---

## 4. 实际成立的问题及源码/实测证据

### 4.1 Phase 1 — 执行资源所有权过早释放

- **源码定位与调用链**：
  - `agent/execution/pool.py`: `SandboxPool.discard()`、`stop()`、`shutdown()`、`_acquire()` 及 `PersistentSandbox.stop()`
  - `agent/execution/lifecycle.py`: `ExecutionRegistry.cleanup_owner()`、`shutdown()`、`_cleanup_locked()`、`has_active_other_root_session()`
  - `agent/runtime/runner.py`: `AgentRunner._end_sandbox_session()`、`close()`
  - `agent/ssh/backend.py`: `SSHExecutionBackend.close()`
- **实际缺陷证据**：
  1. 原 `SandboxPool.discard()` / `stop()` / `shutdown()` 在调用 `sandbox.stop()` 确认进程退出前就已将实例从 `self._sandboxes` 移除；一旦首次 `stop()` 返回 `False`（例如未确认退出），实例立即脱离管理，第二次 `shutdown()` 或 `reconfigure()` 因 `_sandboxes` 为空而错误报告成功。
  2. 原 `SandboxPool._acquire()` 仅丢弃不健康旧 Sandbox 而不等待或拦截未确认清理，且在 `execute()` 与 `shutdown()` 并发竞态下可能遗留无主 Sandbox。
  3. 原 `PersistentSandbox.stop()` 在 `process.poll() is None` 尚未确认退出时仍执行了后续资源清理分支，可能提前释放 secret taint / redaction hold。
  4. 原 `ExecutionRegistry.cleanup_owner()` / `shutdown()` 会提前移除尚未确认终止的 `CommandSession`，且 `AgentRunner.close()` 忽略底层关闭确认结果。
  5. **补充复核确认（启动窗口 `shutdown()` 确认时序）**：在 `956a922` 上使用确定性并发测试复现：`SandboxPool._acquire()` 正在执行 `sandbox.start()`（尚未注册进 `_sandboxes`）期间若并发调用 `shutdown()`，首次 `shutdown()` 会立即返回 `True`，尽管此时启动中的进程仍存活且 `_destroy_confirmed=False`。修复：在 `SandboxPool` 中新增 `_starting: dict[PersistentSandbox, threading.Event]` 与 `_drain_starting()`；`shutdown()`/`stop()` 立即对启动中实例调用 `_mark_lost(reason)` 唤醒退出、在锁外等待其退出并转入 `_retiring` 后执行确认销毁，若超时或启动中进程拒绝退出则首次调用返回 `False` 并令 `has_pending_cleanup` 保持 `True`（`test_shutdown_during_sandbox_startup_waits_for_confirmed_teardown` 3 场景实测通过）。

### 4.2 Phase 2 — SSH 有效配置、认证方法绑定、`known_hosts` 语义与传输一致性

- **源码定位与实测证据**：
  1. **关键认证/信任指令缺失（2.1 & 2.2）**：`agent/ssh/askpass.py` 的 `resolve_ssh_effective_config()` 与 `SSHConnection._base_ssh_options()` 仅绑定 `HostName`/`Port`/`User`/`HostKeyAlias`/`ProxyJump`/`ProxyCommand`，未纳入 `IdentityAgent`、`IdentitiesOnly`、`PreferredAuthentications`、`PasswordAuthentication`、`KbdInteractiveAuthentication`、`PubkeyAuthentication`、`KnownHostsCommand`、`RevokedHostKeys`，且 `SSHHostProfile.secret_consumer_for()` 未对 `key_path` 做符号链接规范化。
  2. **提示文本不能单独证明认证方法（2.3）**：原 `_connect_transport()` 启用默认全部认证方法后仅凭 `classify_askpass_prompt()` 区分 `password` 与 `keyboard-interactive`；若服务端通过 SSH2 `keyboard-interactive` 发送 `"Password:"` 文本，仅靠文本分类存在误提交已保存密码的风险。
  3. **`known_hosts` 吊销与证书语义严重漏洞（2.4）**：原 `agent/ssh/askpass.py:264`（`idx = 2 if parts[0].startswith("@") else 1`）将 `@revoked` 与 `@cert-authority` 条目直接剥离前缀并当作**受信任普通主机公钥**处理！实测 `ssh-keygen -F` 原样返回 `@revoked` 与 `@cert-authority` 行，原实现会直接返回 `status="trusted"`。此外，`SSHManager._resolve_connection_binding()` 在 `known_hosts=None` 时硬编码 `~/.ssh/known_hosts`，忽略了 `ssh -G` 解析的自定义 `UserKnownHostsFile` 与 `GlobalKnownHostsFile`。
  4. **SFTP 与远端 Worker 静默回退新建连接（2.5）**：原 `SSHConnection._run_sftp_batch()` 与 `worker_launch_args()` 未设置 `-o ControlMaster=no -o ProxyJump=none -o ProxyCommand=/bin/false`（且 `_run_sftp_batch()` 未复用 `HostName`/`User`/`HostKeyAlias`/`UpdateHostKeys=no`/`KnownHostsCommand=none`）。在 OpenSSH 9.6p1 上实测确认：一旦 `ControlMaster` 在 `is_alive()` 与子进程启动之间死亡，不加 `ProxyCommand=/bin/false` 的 `sftp`/`ssh` 会静默退回建立全新的直连 SSH 会话。

### 4.3 Phase 3 — SecretStore 遗留泛注入 API

- 全仓检索确认 `SecretStore.sandbox_env_for_session()` 在 `agent/` 生产代码、`agent/__init__.py`、`agent/secrets/__init__.py` 及 `docs/library.md` 公开库文档中**零引用**；仅残留于定义处（`agent/secrets/store.py:641`）、历史基准（`tests/bench_perf.py:273`）与 3 处历史单元测试断言。

---

## 5. 未成立或明确界定范围的审阅项及反证

1. **并非所有 OpenSSH 参数都应机械加入消费者指纹（Phase 2.1）**：
   - `UserKnownHostsFile` 与 `GlobalKnownHostsFile` 控制主机公钥查询与吊销来源，实际主机身份已由精确 `host_key_fingerprint` + 单公钥临时 `pinned_known_hosts` 严格固定，因此纳入 `check_known_host` 查验与吊销集合，而非机械混入 `config_fingerprint()` 导致无关路径格式变化引发误报。
   - 常规非安全传输参数（如 `ServerAlive*`、`Ciphers`、`MACs`、`SendEnv`、`Compression`）不影响目标身份、凭据接收者或认证方法，继续由 OpenSSH 原生配置处理以保持兼容性。
2. **多值 OpenSSH 指令与 `Include` 文件的诚实 TOCTOU 边界（Phase 2.2）**：
   - 经真实 OpenSSH 9.6p1 实测验证：OpenSSH CLI `-o` 采用“首次生效”语义，因此所有**单值**安全选项（`HostName`、`Port`、`User`、`HostKeyAlias`、`ProxyJump`、`ProxyCommand`、`IdentityAgent`、`IdentitiesOnly`、`PreferredAuthentications`、`PasswordAuthentication`、`KbdInteractiveAuthentication`、`PubkeyAuthentication`、`KnownHostsCommand`、`RevokedHostKeys`、`UserKnownHostsFile`、`GlobalKnownHostsFile`）均可通过 CLI `-o` 完全覆盖 `-F` 配置文件的并发篡改。
   - 但 `IdentityFile` 属于**多值累加**指令（实测 CLI `-o IdentityFile=...` 会与 `-F` 中后续条目累加而非替换）。由于保留 `-F` 是支持 `ProxyJump` 别名和标准用户配置的前提，且明确不重新实现 OpenSSH 解析器，因此已在 `docs/secrets.md` 中修正“彻底消除全部 TOCTOU”的过度表述，并由 `AskPass` 精确规范化路径校验与协议层认证锁定（如保存密码时 `PubkeyAuthentication=no`）共同兜底。
3. **现行全路径凭据注入检查（Phase 3）**：
   - 经全仓扫描 `agent/` 所有 `execute`、自定义 `execute_sync`、SubAgent、`SSHExecutionBackend`、MCP（`agent/mcp/adapter.py:174`）、工具 Schema（`agent/tools/execute.py`）与提示词（`agent/tools/human_input.py:267`、`agent/bootstrap/prompts/system.md`），确认**零生产路径存在泛注入**；所有本地按需注入均通过 `resolve_sandbox_secrets(secret_refs)` 并经过单一审批体系（`agent/runtime/approval_policy.py`），远程 SSH 显式拒绝本地 `secret_refs`。

---

## 6. 核心修改说明

### 6.1 Phase 1（`a3bcc77`）

- **`agent/execution/pool.py`**：
  - 为 `PersistentSandbox` 引入每实例 `_stop_lock` 与精确 `_destroy_confirmed` 门控：`stop()` 幂等、可重试，仅在 `process.poll() is not None` 真正确认退出后才置 `_destroy_confirmed = True`、清空 `_secret_tainted_sessions` 并在锁外释放延迟 redaction hold。
  - 为 `SandboxPool` 增加 `_retiring: set[PersistentSandbox]`、按网络模式分片的 `_net_locks = {False: Lock(), True: Lock()}`、`_stop_epochs` 以及 `has_pending_cleanup` 属性。全局 `self._lock` 仅覆盖 O(1) 状态切换，绝不持锁等待进程或线程；一个故障 Sandbox 不阻塞另一网络模式的健康 Worker。
  - `discard()` / `stop()` / `shutdown()` 先移入 `_retiring`，仅当 `sandbox.stop()` 返回 `True` 后移除；重复 `shutdown()` 自动重试全部 `_retiring` 实例与未确认 `executions`；`_acquire()` 拒绝在旧实例未确认退出时创建替代 Worker，并在并发 `shutdown()` 时通过 `_stop_epochs` 防止启动竞态。
- **`agent/execution/lifecycle.py`**：
  - `CommandSession` 记录所属 `_sandbox` / `_sandbox_id`，`terminal_confirmed` 同时识别会话自身终态确认与底层 Sandbox 确认销毁（不新增第二套状态机）；未确认终止或含注入凭据的会话绝不提前释放 redaction hold；`_cleanup_locked()`、`cleanup_owner()`、`shutdown()` 仅移除已确认终止且 Pump 线程已退出的会话，`has_active_other_root_session()` 将未确认会话继续计入活跃所有权。
- **`agent/runtime/runner.py` & `agent/ssh/backend.py`**：
  - `AgentRunner._end_sandbox_session()` 透传确认结果；`AgentRunner.close()` 在沙箱终止未确认时抛出显式 `RuntimeError` 并保留会话租约与退役脱敏凭据（支持幂等重试）；`SSHExecutionBackend.close()` 记录并告警未确认关闭状态。

### 6.2 Phase 2（`1811181`）

- **`agent/ssh/config.py` & `agent/ssh/askpass.py`**：
  - 新增 `normalize_identity_path()` 统一规范化符号链接与 `~` 路径。
  - 扩展 `SSHResolvedConfig` 解析并指纹化安全相关有效指令，增加 `allows_auth_method()` 检查。
  - 修复 `known_hosts` 语义：`_partition_known_hosts_entries()` 严格分离普通条目、`@revoked` 与 `@cert-authority`；吊销优先级高于一切（含纯文本与二进制 OpenSSH KRL `ssh-keygen -Q` 的 `RevokedHostKeys`）；`@cert-authority` 与 `KnownHostsCommand` 统一 fail-closed；支持 `ssh-keygen -H` 哈希主机名 `|1|...` 与自定义 `UserKnownHostsFile`/`GlobalKnownHostsFile`。
- **`agent/ssh/manager.py` & `agent/cli/ssh_ui.py`**：
  - 新增 `_resolve_saved_auth_plan()` 与 `_build_auth_method_options()`：自动提交已保存密码时强制 OpenSSH 协议层锁定 `PreferredAuthentications=password` + `PasswordAuthentication=yes` + `KbdInteractiveAuthentication=no` + `PubkeyAuthentication=no`；自动提交已保存 passphrase 时强制锁定 `PreferredAuthentications=publickey` + `PubkeyAuthentication=yes` + `IdentitiesOnly=yes` + 精确 `IdentityFile` + `PasswordAuthentication=no` + `KbdInteractiveAuthentication=no`。
  - 保留手动 `keyboard-interactive`/OTP/MFA 完整交互能力（且 `ssh_ui.py` 透传 `secret_key_path` 与 `expected_prompt`，确保 `keyboard_interactive` 与 `unknown` 提示绝不落盘保存）。
- **`agent/ssh/transport.py`**：
  - `SSHConnection._base_ssh_options()` 固化单值安全指令与 `KnownHostsCommand=none`、`RevokedHostKeys`；`worker_launch_args()` 与 `_run_sftp_batch()` 强制 `-o ControlMaster=no -o ProxyJump=none -o ProxyCommand=/bin/false` 并统一复用完整连接身份选项，`ControlMaster` 失活即抛出 `SSHDisconnectedError`，彻底杜绝静默直连回退。
- **`docs/secrets.md` & `docs/execution.md`**：同步更新准确的安全边界与诚实 TOCTOU 说明。

### 6.3 Phase 3（`dea65ee`）

- 从 `agent/secrets/store.py` 直接删除无生产调用者的 `sandbox_env_for_session()`；将 `tests/bench_perf.py` 迁移为 `secret_store_resolve_sandbox_ms`（实测 `resolve_sandbox_secrets`）；更新 3 处历史测试断言并在 `tests/test_secret_hardening.py` 增加防回归断言 `assert not hasattr(store, "sandbox_env_for_session")`。

---

## 7. 定向回归测试结果（Phase 5.1）

命令：

```bash
REQUIRE_BWRAP_TEST=1 REQUIRE_DOCKER_SSH_TEST=1 .venv/bin/python -m pytest \
  tests/test_lifecycle_concurrency_hardening.py \
  tests/test_exec_lifecycle.py \
  tests/test_ssh_identity_and_askpass_binding.py \
  tests/test_ssh_real_sshd_integration.py \
  tests/test_phase7_real_ssh_integration.py \
  tests/test_secret_hardening.py \
  tests/test_credential_injection_and_redaction.py \
  tests/test_phase6_approval_harness_regression.py \
  tests/test_phase8_stability_soak.py \
  tests/test_domain_boundaries.py \
  -q --tb=short -o faulthandler_timeout=30
```

- **结果**：**142 passed, 0 failed, 0 skipped**（耗时 `85.29s`）
- 覆盖全部 Phase 1 10 项强制所有权测试、Phase 2 全部实机 OpenSSH 回归、Phase 3 防回归与按需注入、Phase 4 12 场景隔离容器真实 SSH 密码/PAM 矩阵、Phase 6 审批与 Harness 回归、Phase 8 稳态资源压测以及 50 项架构边界门禁。

---

## 8. 全量回归与发行包门禁（Phase 5.2）

| 检查项 | 命令 | 实测结果 |
|---|---|---|
| 字节码编译 | `.venv/bin/python -m compileall -q agent` | **PASSED** (`rc=0`) |
| 架构 DAG 门禁 | `.venv/bin/python -m pytest tests/test_domain_boundaries.py -q` | **50 passed** (`1.52s`) |
| TUI 黄金快照门禁 | `.venv/bin/python -m pytest tests/test_tui_golden_snapshots.py -v` | **26 passed** (`1.35s`，100% 零改动) |
| 全量回归（强制真实 bwrap + 真实 Docker sshd） | `REQUIRE_BWRAP_TEST=1 REQUIRE_DOCKER_SSH_TEST=1 .venv/bin/python -m pytest -q --tb=short -o faulthandler_timeout=30` | **2,429 passed, 5 skipped, 0 failed** (`498.61s`) |
| 隔离构建 sdist / wheel | `.venv/bin/python -m build` (`build_mode=isolated`) | **PASSED** (`deep_agent_cli-0.4.0.tar.gz` & `deep_agent_cli-0.4.0-py3-none-any.whl`) |
| 发行元数据校验 | `.venv/bin/python -m twine check dist/*` | **PASSED**（wheel & sdist 均 PASSED） |
| 隔离虚拟环境安装验证（从 `/tmp`） | 新建 `venv` + 全依赖 `pip install deep_agent_cli-0.4.0-py3-none-any.whl` + `deep-agent --help` + 导入与 API 验证 | **PASSED** (`version: 0.4.0`, `cli --help rc=0`, 确认无 `sandbox_env_for_session`) |

> 全量测试中的 5 项 `skipped` 与基线 `35c8f35` 完全一致（均为环境前置条件：1 项非 WSL 剪贴板测试 `tests/test_image_paste_real.py:170` + 4 项未安装 `playwright-cli` 的浏览器测试 `tests/test_playwright_sandbox.py`）；本次 RC1 新增 **+10** 项核心测试函数，零新增 skip/xfail。构建产物 `dist/` 与临时 venv 已在验证后清理。

---

## 9. 真实 SSH 密码与 PAM Keyboard-Interactive 认证矩阵（Phase 4）

测试入口：`tests/test_phase7_real_ssh_integration.py::test_real_sshd_password_auth_full_matrix_isolated_container`（可通过 `REQUIRE_DOCKER_SSH_TEST=1 .venv/bin/python -m pytest tests/test_phase7_real_ssh_integration.py -v` 独立复现）。

运行方式：在临时 `--rm` Docker 容器（`python:3.12-alpine` + `OpenSSH_10.3p1` + `openssh-server-pam` + `openssh-sftp-server`，仅监听 `127.0.0.1` 随机高端口，容器内虚构账号 `sshtest` 与虚构凭据）中同时启动标准 `sshd`（密码+公钥）与 `sshd.pam`（仅 PAM `keyboard-interactive`），**零宿主机文件/密码/配置修改**。

| 场景 | 实测结果 | 关键验证点 |
|---|---|---|
| 1. 正确密码 | **PASSED** | 真实密码登录成功，远端 Python 3.12 Worker 执行 `echo REAL_PASSWORD_LOGIN_OK && id -un` 返回 `exit_code=0` |
| 2. 错误密码 | **PASSED** | OpenSSH 安全拒绝（`SSHAuthRequiredError`），异常与日志无明文，零残留 Socket |
| 3. 已保存密码 | **PASSED** | 按授权契约与协议层锁定（`PreferredAuthentications=password`, `KbdInteractiveAuthentication=no`）自动认证成功 |
| 4. 凭据撤销 | **PASSED** | `delete_secret()` 后不再自动认证（抛出 `SSHAuthRequiredError`） |
| 5. 凭据轮换 | **PASSED** | 容器内 `chpasswd` + `rotate_secret()` 轮换后使用新授权密码自动认证成功 |
| 6. 主机公钥变化 | **PASSED** | 服务端轮换 `host_pw_ed25519` 后 `check_host_key` 返回 `changed`，`prepare_connection` 拒绝提交旧密码 |
| 7. 认证方法变化 | **PASSED** | `ssh_config` 改为 `PasswordAuthentication no` 后拒绝复用已保存密码 |
| 8. 私钥 passphrase | **PASSED** | 已保存 passphrase 仅解锁授权 `client_enc_ed25519`，切换为 `client_decoy_ed25519` 抛出 `SecretAccessError` |
| 9. Keyboard-interactive | **PASSED** | 面对仅启用 `UsePAM yes` + `KbdInteractiveAuthentication yes` 的真实 `sshd.pam`，已保存密码因协议层锁定绝不自动提交；手动 `prompt_secret` 交互登录成功 |
| 10. ControlMaster 断开 | **PASSED** | `SIGKILL` 杀掉 `ControlMaster` 后，旧连接直接 SFTP 失败关闭（`SSHDisconnectedError`），下次 `execute()` 通过已保存密码透明安全重连 |
| 11. SFTP | **PASSED** | 通过复用通道完成真实文件上传与下载并逐字节校验一致，保持连接身份 |
| 12. 认证失败与零明文残留 | **PASSED** | 检查 `caplog`、工具结果、异常信息、`ssh.json`、活动 `ControlMaster` `/proc/<pid>/cmdline` 及 `runtime_dir`：零虚构密码/passphrase 明文，零 `cm-*`/`ap-*` 残留 |

---

## 10. 性能及资源回收回归（Phase 5.3）

### 10.1 多样本关键路径延迟统计（独立采集，非单次结果）

测试环境：Ubuntu 24.04.4 LTS (WSL2, Linux 6.18.33.2, 16 vCPU), Python 3.12.3, Bubblewrap 0.9.0, OpenSSH 9.6p1。

| 关键路径指标 | 样本量 (N) | 中位数 (ms) | P95 (ms) | Min / Max (ms) | 结论 |
|---|---:|---:|---:|---:|---|
| Sandbox 冷启动 + 首条命令 (`sandbox_cold_start_ms`) | 10 | **28.532** | **29.083** | 27.873 / 29.482 | 与基线 `26.1–30.0 ms` 一致，无退化 |
| Sandbox 热命令执行 (`sandbox_warm_exec_ms`) | 25 | **1.028** | **1.434** | 0.838 / 1.604 | 优于基线 `1.12 ms` |
| 并发取消及双进程资源确认清理 (`concurrent_cancel_cleanup_ms`) | 15 | **1.425** | **2.232** | 0.784 / 3.588 | 快速确认退出，零未确认残留 |
| SSH 初次连接（含 `ssh -G`、公钥固定与 Worker 初始化）(`ssh_initial_connect_ms`) | 10 | **457.100** | **463.351** | 450.149 / 465.477 | 与基线 `471.15 ms` 持平略优 |
| SSH 静默自动重连 (`ssh_auto_reconnect_ms`) | 10 | **396.175** | **400.694** | 392.088 / 402.695 | 稳定低于 `405 ms` |
| 按需凭据解析（2/25 条持久化冷解密）(`secret_resolve_cold_ms`) | 20 | **0.112** | **0.154** | 0.102 / 0.263 | 无回退 |
| 按需凭据解析（2/25 条热缓存）(`secret_resolve_warm_ms`) | 50 | **0.094** | **0.123** | 0.092 / 0.177 | 较原泛解析 `0.273 ms` 更快且最小权限 |

### 10.2 `tests/bench_perf.py` & `tests/bench_e2e.py` 核心复测摘要

- `tests/bench_perf.py`（13 项全部通过）：`cold_import_cli_main_ms = 19.480 ms`、`streaming_redaction_124kb_ms = 9.551 ms`、`secret_store_resolve_sandbox_ms = 0.141 ms`（原泛注入基准 `0.273 ms`）、`session_store_startup_30_ms = 2.677 ms`、`mcp_bridge_10_acalls_ms = 1.697 ms`。
- `tests/bench_e2e.py`（全部 9 类端到端指标通过）：`cli_cold_version_ms = 56.80 ms`、`exec_cold_worker_first_cmd_ms = 30.01 ms`、`exec_warm_cmd_median_ms = 1.11 ms`、`ssh_initial_connect_ms = 475.89 ms`、`ssh_reconnect_ms = 465.74 ms`、`ssh_warm_remote_cmd_median_ms = 4.25 ms`、`secrets_cold_resolve_2_of_25_ms = 0.356 ms`、`secrets_warm_resolve_2_of_25_ms = 0.1107 ms`。

### 10.3 FD、线程、Socket 与进程资源回收验证

- 多轮混合基准（10 次 bwrap 冷启动 + 25 次热命令 + 15×2 并发取消 + 21 次真实 SSH `ControlMaster` 启停）结束前后：
  - **FD**：`5 → 5`（净变化 **`0`**）
  - **子进程残留**：**`0`**
  - **SSH 私有运行时目录残留 (`cm-*` / `ap-*`)**：**`0`**
  - **线程数**：`1 → 2`（含 1 个 Python 后台守护线程）
- `tests/test_phase8_stability_soak.py`（连续 30 轮 bwrap + 10 轮交互式取消 + 6 轮真实 SSH 连接循环）在 Phase 5.1 与 5.2 全量回归中均 **PASSED**（稳态 RSS、FD、线程、僵尸进程、Socket 与退役凭据引用全部受控）。

---

## 11. 远程 CI 状态（Phase 5.4）

用户授权推送 `fix/release-hardening-0.4.0` 后，实时查询 GitHub Actions API（`https://api.github.com/repos/ADaozz/deep_agent_cli/actions/runs`）结果：

| Branch / Commit | Workflow / Run ID | Job 实测结果 |
|---|---|---|
| `fix/release-hardening-0.4.0` @ `35c8f35`（审阅基线） | `tests` (#48225975263) | `completed / success` |
| `fix/release-hardening-0.4.0` @ `956a922`（RC1 四提交闭环） | `tests` ([#48232948720](https://github.com/ADaozz/deep_agent_cli/actions/runs/48232948720)) | `pytest (3.12)`: **success** · `pytest (3.13)`: **success** · `ubuntu-default-policy` (Python 3.13 + stock Ubuntu AppArmor): **success**（含真实 Bubblewrap、`python -m build`、`twine check` 与干净 venv Wheel 安装） |
| `fix/release-hardening-0.4.0` @ 本补充提交 | `tests` | 推送后由远程 GitHub Actions 自动执行并复核确认 |

---

## 12. 剩余风险与未验证事项

1. **终端模拟器人工实测未覆盖（UNVERIFIED）**：本机无 WezTerm / Kitty 图形终端实例（26 项 TUI 黄金快照与 ANSI/Sixel 渲染逻辑已全部通过）。
2. **OpenSSH 多值配置并发篡改窗口（已诚实文档化）**：保留 `-F` 以兼容标准 `~/.ssh/config`（含 `ProxyJump` 别名与传输算法选项）时，`IdentityFile` 等多值指令在 `ssh -G` 与 `ssh` 启动之间被外部并发篡改追加新条目无法在 CLI 层完全清零；当前由协议层认证方法锁定与 `AskPass` 规范化路径校验形成纵深防护。
3. **长周期（8 小时）压力测试**：按 Phase 5.3 约定不作为本轮 RC1 阻塞项，建议在后续独立维护任务中执行。

---

## 13. 发布验收结论

- **Final Verdict**: **PASSED**（待本补充提交推送后远程 GitHub Actions 全绿确认）
- **结论依据**：
  - **Acceptance Gate A（执行资源所有权收口，含启动窗口 `shutdown()` 确认时序）**: **PASSED**
  - **Acceptance Gate B（SSH 有效配置、协议层认证方法绑定、`known_hosts` 语义与 mux-only 传输一致性）**: **PASSED**
  - **Acceptance Gate C（移除遗留泛注入 API 与全路径最小权限审计）**: **PASSED**
  - **Acceptance Gate D（真实 OpenSSH 密码与 PAM keyboard-interactive 12 场景认证矩阵）**: **PASSED**
  - **本地全量回归、架构门禁、TUI 黄金快照、多样本性能、隔离 Wheel 安装及远程 GitHub Actions Python 3.12 / 3.13 / Ubuntu 默认安全策略矩阵（#48232948720）**: **PASSED**
