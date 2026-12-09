# 代码索引（Track A）

分支 `repro/track-a-4090`。相对官方树（`bef46fabe` = 上游 `2f2ec646a` + Track A trace 钩子）的 Python 改动共 5 个文件，+719 / −9 行。

## 1. Fixed TokenFlow 与本组机制

| 文件 | 内容 | 主要符号 |
|---|---|---|
| `python/sglang/srt/tokenflow_fix.py`（新，580 行） | Fixed TokenFlow 全部策略逻辑 | `Config`（参数与环境变量）、`Tracker`（墙钟缓冲与卡顿）、`FixPolicy.utility`（Eq. 1 + Eq. 3 修正符号）、`refresh`、`_working_set_full`（Eq. 4）、`select_victims`（安全条件、冷却、最短运行、滞回、代价感知、all-or-nothing）、`preempt`（I12 守卫、I11 前缀锁、`cache_preempted` 插入、Sync-Evict 调用）、`sync_pending_writes`（**Sync-Evict**）、`create`、`OVERHEAD`（§7.6 计时器） |
| `python/sglang/srt/managers/scheduler.py`（+61） | 调度钩子 | 创建策略（约第 955 行）；批满路径 `preempt(..., memory_path=False)`（约第 2734 行）；内存路径 `preempt(..., memory_path=True)`（约第 2768 行）；I10 victim 放回；开销计时包装 |
| `python/sglang/srt/managers/schedule_batch.py`（+17） | 按缓冲撤回（I7） | — |
| `python/sglang/srt/mem_cache/hiradix_cache.py`（+51） | I13 a/b/c 写回守卫 | `load_back` 保护主机节点；写回 `evict` 丢弃无空间节点；`evict_host` 跳过脱离父节点的叶节点 |
| `python/sglang/srt/managers/cache_controller.py`（+19） | I14 串行 KV I/O 开关 | `start_loading` / `start_writing` 事件等待 |

## 2. 测试

| 文件 | 测试数 |
|---|---:|
| `reproduction/tests/test_tokenflow_fix.py` | 23 |
| `reproduction/tests/test_hiradix_wb_safe.py` | 7 |
| `reproduction/tests/test_serial_kv_io.py` | 3 |

## 3. 关键提交

| 提交 | 内容 |
|---|---|
| `3a543df98` | 环境变量控制的抢占 / KV 迁移事件追踪 |
| `11e30ff4d` | Fixed TokenFlow 初版：两条路径的缓冲感知 victim 选择、墙钟缓冲、KV 插入、按缓冲撤回、I10、创新开关、开销计时；17 项测试 |
| `72f7d1800` | tf_fix 系统与创新 / 消融变体；24 GB 卡上的 Fig. 6 测试框架 |
| `1fbdfa727` | 开销计时器拆分忙 / 闲 |
| `329860d78` | QoS Eq. 1–2 与敏感性网格 |
| `ac892eaf5` | 修复 victim 恢复时的 trace 崩溃；`trace_safe` |
| `7112d0480` | **Sync-Evict**（`SGLANG_TF_FIX_SYNC_EVICT`） |
| `75c994771` | I11 前缀锁 |
| `a6891546a` | I12 重复准入修复 |
| `70176e29d` | I13 a/b 写回安全与 I14 串行 KV I/O 开关 |
| `c007c77db` | I13 c 防御性守卫 |

## 4. 实验与分析脚本（`reproduction/`）

| 路径 | 用途 |
|---|---|
| `configs/systems.env`、`workloads.env`、`common.env` | 系统与负载定义 |
| `scripts/run_experiment.sh`、`server_ctl.sh`、`trace_client.py`、`bench_paper.py` | 单次实验：启动服务端、回放负载、记录逐 token 时间 |
| `scripts/fig6_client.py`、`fig6_mechanism.sh`、`fig6_analyze.py`、`fig6_fix_check.py` | Fig. 6 定向测试与输出一致性检查 |
| `scripts/fig2_analyze.py`、`burstgpt_analyze.py`、`analyze_runs.py`、`r3_table.py` | 指标计算 |
| `scripts/overhead_analyze.py`、`nsys_overlap.py` | §7.6 开销与 nsys 重叠分析 |
| `scripts/qos_eq12.py` | QoS（Eq. 1–2）权重网格 |
| `scripts/r3_audit.py`、`compact_raw.py` | 数据审计与紧凑副本 |
| `env/hpc/track_a_r3.sh`、`job.sbatch`、`submit.sh`、`submit_snap.sh` | 集群作业提交 |
| `final_materials/track_a_4090/scripts/build_tables.py`、`make_figures.py`、`make_diagrams.py` | 本报告的表与图 |

## 5. 设计与结果笔记（`reproduction/notes/`）

`paper_mapping.md`（论文 ↔ 代码）、`p0_preemption_mechanism.md`（I1–I9 审计）、`tf_fix_design.md`（Fixed TokenFlow 设计、I10–I13）、`r3_results.md`（第三轮全部结果）、`stage4_results.md`、`stage4_hpc4090.md`、`stage5_mechanism.md`、`stage6_results.md`、`table2_8b.md`、`p1p2_8b.md`、`burstgpt_8b.md`、`os_concepts.md`、`environment.md`。
