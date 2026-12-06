# 架构重构与性能优化验收报告（2026-12-06）

本次在 `feat/exec-and-secrets` 分支按 Phase 0 → Phase 6 分阶段完成整洁架构落地、核心热路径性能优化、代码体量收敛、安全/并发边界缺陷修复及发布验包。整个过程中严格保持 [TUI 展示规范](../tui-rendering-spec.md) 零修改与黄金快照 100% 一致。

## 提交范围

| Commit | 阶段 | 核心变更 |
|---|---|---|
| `6c8f081` | 清理 | 移除未使用的 `assets/` 静态资源 |
| `988d5c3` | Phase 0 | 建立 `tests/bench_perf.py` 微基准、抽离 Layer 0 纯标准库内核 `agent/core/`、重写流式脱敏引擎 `agent/redaction.py` |
| `91a21c8` | Phase 1 | 修复安全、沙箱隔离、死锁、并发、流式截断与 TUI 边界缺陷（新增 `tests/test_phase1_regressions.py`） |
| `98369df` | Phase 2 | 优化冷启动、流式脱敏、TUI 折叠高亮、输出截断、Companion Sixel/图标缓存、MCP 持久桥接、Secret/Session 热路径 |
| `03f246d` | Phase 3 | 抽离 `agent/runtime/reconciler.py` 与类型化端口（`runner.secrets` / `runner.executions` / `runner.tasks`），收敛 MCP（13→6 文件）与 Middleware（聚合为 `model_hooks.py`） |
| `6fbc97c` | Phase 4 | 统一 CLI 弹窗至可编程 `ModalHost`（`agent/cli/modal_host.py`）、抽离 `ui_context.py`、只读检查点读取下沉至 `agent/sessions/reader.py`、精简 `app.py`（2,100 → 1,264 LOC） |
| `cd0cb47` | Phase 5 | 精简 TUI 渲染、主题、高亮、视口、预览状态与 Companion（有界 `Timeline.pending`、`Avatar.static` 复位修复） |
| `8062f5c` | Phase 5B | 跨子域深度收敛（42 个文件，净减 6,185 LOC） |
| `49e9d0c` | Phase 6 | 强化 `tests/test_domain_boundaries.py` AST 架构门禁、修复 `pyproject.toml` 残留资源引用、同步架构文档与隔离验包 |
| `07235af` | 提示词 | 在 `agent/bootstrap/prompts/system.md` 中加入五段式工程规范 |

## 性能基准对比（`tests/bench_perf.py --compare`）

| 基准项 | 优化前 (ms) | 优化后 (ms) | 加速倍数 |
|---|---:|---:|---:|
| `companion_sixel_repeat_ms` | 16.779 | 0.001 | 18,642.8× |
| `tui_collapse_1500_write_ms` | 250.993 | 0.708 | 354.6× |
| `mcp_bridge_10_acalls_ms` | 502.705 | 2.087 | 240.8× |
| `cold_import_cli_main_ms` | 2,104.749 | 19.627 | 107.2× |
| `streaming_redaction_124kb_ms` | 827.664 | 10.538 | 78.5× |
| `companion_pixel_icon_ms` | 0.169 | 0.003 | 54.6× |
| `cold_import_catalog_ms` | 779.567 | 14.358 | 54.3× |
| `tui_collapsed_3000_py_tail_ms` | 79.502 | 1.603 | 49.6× |
| `tui_early_running_500_tick_ms` | 5.272 | 0.108 | 48.7× |
| `output_truncation_2mb_ms` | 413.794 | 21.010 | 19.7× |
| `session_store_startup_30_ms` | 9.490 | 0.590 | 16.1× |
| `secret_store_sandbox_env_ms` | 2.242 | 0.248 | 9.0× |
| `stream_delta_2500_tokens_ms` | 145.147 | 50.270 | 2.9× |

## 代码体量收敛

- **`agent/` 总计**：**51,217 LOC / 179 `.py` 文件** → **40,594 LOC / 155 `.py` 文件**（净减 **10,623 LOC / -20.7%**、**-24 个文件**）。
- 新增 Layer 0 纯标准库内核 `agent/core/`（8 文件、1,418 LOC）、可编程弹窗宿主 `agent/cli/modal_host.py`、`agent/cli/ui_context.py`、`agent/runtime/reconciler.py` 与 `agent/sessions/reader.py`。

## 验证结果

| 验证项 | 结果 |
|---|---|
| `python -m compileall -q agent` | 通过 |
| `pytest -v tests/test_domain_boundaries.py` | **50 passed**（Layer 0 纯标准库、包级单向依赖、Tarjan 零顶层/跨包循环、冷启动实测 8.65ms 且零加载重型依赖） |
| `pytest -q` 全量回归 | **2,365 passed, 5 skipped, 0 failed** |
| `python -m build --no-isolation --skip-dependency-check` + `twine check` | `deep_agent_cli-0.4.0.tar.gz` 与 `.whl` 均 **PASSED**（含全部 8 份提示词 `.md` 与 `agent/core/`） |
| 独立隔离 venv 验包（`/tmp` 目录外） | 确认从隔离 `site-packages` 加载，8 份提示词齐全，`deep-agent --version` / `--help` 正常 |
| 本机可编辑重装验证 | `.venv/bin/python -m pip install --no-build-isolation --no-deps --force-reinstall -e .` 通过，`/home/neo/.local/bin/deep-agent` 正常工作 |
