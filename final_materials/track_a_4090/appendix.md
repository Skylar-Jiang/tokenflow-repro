# 附录（Track A：RTX 4090 + Llama-3-8B）

本附录配合 [report.md](report.md) 使用。所有路径相对仓库根目录 `TokenFlow/`，除非另行说明。

---

## A. 官方代码问题 I1–I10

审计对象：上游 SJTU-RTEAS/TokenFlow commit `2f2ec646a`（SGLang 基线 `505eb312e`）。审计过程见 `reproduction/notes/p0_preemption_mechanism.md` §4，修正方案见 `reproduction/notes/tf_fix_design.md` §2。

| 编号 | 问题 | 证据 | Fixed TokenFlow 中的处理 | 开关 |
|---|---|---|---|---|
| I1 | 目标函数符号与量纲：缓冲大的请求排名更高；缓冲项 ≤ 1.5，进度项 ±1000 量级 | 代码审计；Fig. 6 定向测试中 0 次缓冲驱动抢占（p0_fig6，63 次运行） | U = v(b_pred) + γ·e^{−b_pred}，b_pred = max(b − Δt, 0)，v 为 Eq. 1 权重；所有请求同一量纲。论文印刷的 φ 项符号与正文矛盾，按正文处理 | 核心 |
| I2 | KV 不足时不抢占：`preempt_to_schedule` 只在运行数上限路径调用 | memtight 下所有系统 0 次抢占（T08a） | NO_TOKEN → 按缓冲选择 victim → 释放 → 重试一次 | `SGLANG_TF_FIX_MEMPREEMPT`（默认 1） |
| I3 | 缓冲衰减按 1 tick = 1 s 计 | 负载下约 47 tick/s，服务端缓冲误差 −14,204 token | 按墙钟时间从第一个 token 起消耗，下限 0，同时记录卡顿 | 核心 |
| I4 | 策略门控以 tick 计（5000 tick，负载时约 106 s） | 短实验中策略基本不运行 | 每次调度都刷新优先级；抢占轮次按墙钟 Δt 限速，一次可取多个 victim | 核心 |
| I5 | 新请求优先级固定为 −maxsize | 新请求永远最先 | 每个等待请求每轮都算效用，新请求（b = 0）得 1 + γ（最大值） | 核心 |
| I6 | 被抢占请求 KV 丢弃（`is_insert=False`），恢复需重算 | 代码审计 | 把已提交 KV 插入（Hi）Radix 树（Track B 的 `cache_preempted` 思路），可被卸载，恢复时前缀命中 | `SGLANG_TF_FIX_INSERT_PREEMPTED`（1） |
| I7 | OOM 撤回按长度选择 | 代码审计 | 缓冲最大者先撤回 | `SGLANG_TF_FIX_RETRACT_BUFFER`（1） |
| I8 | SyncCache 隐式依赖 `SGLANG_ENABLE_SYNC_CACHE` | 默认配置未开启 | `system_tf_fix*` 设为 1，并记入配置 dump | — |
| I9 | 保守系数未使用（`extra_delay` = 调度间隔值） | 代码审计；保守系数扫描无影响 | 安全条件 b ≥ μ·(τ_evict + τ_load + Δt) | `SGLANG_TF_FIX_CONS` 或 `--kv-offload-buffer-conservativeness`（默认 2.0） |
| I10 | victim 释放后若新请求仍未准入，`get_new_batch_prefill` 提前返回，`preempt_list` 未放回：**victim 丢失**（上游 count 路径也潜在存在） | 本轮发现 | 提前返回前先放回 victim；计数 `requeue_without_admission`、`mem_retry_*` | 随 fix 启用 |

**诊断开关 `tf_diag`**（priority = −buffered_seconds）不是论文算法：没有安全条件、内存路径和效用函数，只用于证明"按缓冲抢占在原理上可行"。

---

## B. Fixed TokenFlow 工程事件 I11–I14 及其他

| 编号 | 时间 / 作业 | 现象 | 原因 | 处理 | 受影响数据 |
|---|---|---|---|---|---|
| 预先事件 | 2026-12-08，作业 1937312，树 `tffix_72f7d1800` | 首次 victim 恢复时调度器异常 `Boolean value of Tensor ... ambiguous` | trace 代码对张量做真值判断 | `ac892eaf5`：`_len()` 辅助函数，trace 包裹在 `trace_safe` 中 | 该作业所有 tf_fix 运行无效 |
| I11 | 作业 1937411、1937620 | `token_to_kv_pool_allocator memory leak detected` | 初步诊断为等待请求前缀未锁定 | `75c994771` 锁定前缀；**后证实不是崩溃原因**，锁保留（无害） | 之前的结果标为 pre-I11 |
| I12 | 作业 1937671/1937691/1937695/1937714，树 `tffix_75c994771` | 同上，以及 `Only MambaRadixCache allow freeing before alloc` | `add_one_req` 可能已准入请求又返回 NO_TOKEN，同一请求被重复准入 | `a6891546a`：只对尚未准入的请求抢占（计数 `preempt_skip_admitted`） | 崩溃的变体无效；未崩溃运行保留并标 pre-I12 |
| I13 a/b | 作业 1939793、1944409 | 写回模式下 `evict_host` 断言 `parent does not have child key` | `load_back` 只锁设备侧祖先，其自身 `evict()` 可能释放正在加载的主机节点；主机无空间时的"幽灵写回" | `70176e29d`：保护正在加载的主机节点；直接丢弃代替幽灵写回 | — |
| I13 c | 作业 1944409 后 | a/b 后仍偶发 | 另一来源未查明 | `c007c77db`：`evict_host` 跳过已脱离父节点的主机叶节点（防御性守卫） | 写回 6 次运行全部完成；3 次 burst_long 中触发 1 次 |
| I14 | — | （消融需要） | 需要"去掉 load–evict 重叠"开关 | `70176e29d`：`start_loading` 等上次写事件，`start_writing` 等上次加载事件 | — |

I13 只改 `hiradix_cache.py`，不涉及调度器；写穿行为不变，主结果系统均不使用写回。开关 `SGLANG_TF_FIX_WB_SAFE`（仅在 `SGLANG_TF_FIX=1` 时默认开启）。

---

## C. 参数与开关

### C.1 Fixed TokenFlow 默认参数（`python/sglang/srt/tokenflow_fix.py` Config）

| 参数 | 默认值 | 环境变量 | 含义 |
|---|---|---|---|
| interval_s | 1.0 | `SGLANG_TF_FIX_INTERVAL_S` | 调度周期 Δt，每个周期至多一轮抢占 |
| gamma | 4.0 | `SGLANG_TF_FIX_GAMMA` | 效用中缓冲紧迫项权重 γ |
| tau_s | 2.0 | `SGLANG_TF_FIX_TAU_S` | Eq. 1 阈值 τ（秒） |
| alpha | 0.25 | `SGLANG_TF_FIX_ALPHA` | Eq. 1 斜率 α |
| conservativeness μ | 2.0（服务端默认） | `SGLANG_TF_FIX_CONS` | 安全条件保守系数 |
| pcie | 20e9 B/s | `SGLANG_TF_FIX_PCIE_BPS` | 驱逐 / 加载时间估计用带宽 |
| prefill | 1e−4 s/token | `SGLANG_TF_FIX_PREFILL_S_PER_TOKEN` | 重算时间估计 |
| unsynced | 512 token | `SGLANG_TF_FIX_UNSYNCED_TOKENS` | SyncCache 未同步 token 上限，用于 t_evict |
| mem_preempt | 1 | `SGLANG_TF_FIX_MEMPREEMPT` | 内存路径抢占 |
| retract_by_buffer | 1 | `SGLANG_TF_FIX_RETRACT_BUFFER` | 按缓冲撤回 |
| insert_preempted | 1 | `SGLANG_TF_FIX_INSERT_PREEMPTED` | 被抢占 KV 插入前缀树 |
| lock_prefix | 1 | `SGLANG_TF_FIX_LOCK_PREFIX` | I11 前缀锁 |
| working_set | 1 | `SGLANG_TF_FIX_WORKING_SET` | W_static 上限 |
| schedulability | 0 | `SGLANG_TF_FIX_SCHEDULABILITY` | Eq. 6 检验（正式实验关闭） |
| sync_evict | 0 | `SGLANG_TF_FIX_SYNC_EVICT` | **Sync-Evict（本组创新）** |
| hysteresis | 0 | `SGLANG_TF_FIX_HYST` | 滞回阈值（效用单位） |
| min_run_s | 0 | `SGLANG_TF_FIX_MIN_RUN_S` | 最短运行时间 |
| aging_per_s / aging_cap | 0 | `SGLANG_TF_FIX_AGING_PER_S` / `_AGING_CAP` | 等待老化 |
| cooldown_s | 0 | `SGLANG_TF_FIX_COOLDOWN_S` | victim 冷却期 |
| cost_aware κ | 0 | `SGLANG_TF_FIX_COST_AWARE` | 代价感知 |

其他：`SGLANG_TF_FIX_TRACE=<file>`（JSONL 事件：preempt / resume / config / final 计数器），`SGLANG_TF_OVERHEAD_FILE=<file>`（§7.6 计时器），`SGLANG_TF_FIX_SERIAL_KV_IO`（I14），`SGLANG_TF_FIX_WB_SAFE`（I13）。

### C.2 实验中使用的系统名

| 系统名 | 含义 |
|---|---|
| `sglang` / `sglang_chunked` / `sglang_priority` | SGLang 基线 / chunked prefill 2048 / 仅优先级调度 |
| `tokenflow` | 官方 TokenFlow |
| `tf_diag` | 诊断：priority = −buffer |
| `andes` / `andes2` | 队友移植的 Andes v1 / v2 |
| `tokenflow_trackb` | 队友修正版 TokenFlow（Track B 树） |
| `tf_fix` | Fixed TokenFlow |
| `tf_fix_sync` | + Sync-Evict |
| `tf_fix_hs` | + 滞回 + Sync-Evict |
| `tf_fix_h05` | + 滞回 0.5 |
| `tf_fix_noinsert` / `tf_fix_nooff` / `tf_fix_wb` | 不插入 KV / 无卸载 / 写回 |
| `tf_fix_preI12` | I12 修正前的树 |

---

## D. 全部数据表

[tables/ALL_TABLES.md](tables/ALL_TABLES.md) 汇总 T01–T18 所有 CSV，由 [scripts/build_tables.py](scripts/build_tables.py) 生成。每张表的来源见 [data_sources.md](data_sources.md)。

| 表 | 内容 |
|---|---|
| T01 | Fig. 2 动机（突发扫描） |
| T02 / T03 | 官方 TokenFlow Table 1：48 GB 卡 / 24 GB 卡 |
| T04 | 官方结果 vs 论文 |
| T05 | Andes v1 矩阵 |
| T06 | BurstGPT 180 s 官方 |
| T07 | BurstGPT 20 分钟（官方组 + fix 组） |
| T08a / T08b | Fig. 6 定向测试：官方 / Fixed |
| T09a / b / c | 阅读速度（Fig. 20）/ 混合速度官方（Fig. 19）/ 混合速度 Fixed |
| T10a / b / c | Table 2：官方树 / Fixed / 论文 |
| T11a / b | 敏感性：Track B 树 / Fixed |
| T12 | 调度开销 |
| T13 | Table 1 Fixed（主结果，I12） |
| T14 | Fixed 计数器（43 个服务器） |
| T15 | Nsight 重叠 |
| T16 | BurstGPT 窗口 B 同机器 |
| T17 | 创新策略校准 |
| T18 | QoS 网格与最优比例 |

---

## E. 单元测试

| 文件 | 数量 | 覆盖 |
|---|---:|---|
| `reproduction/tests/test_tokenflow_fix.py` | 23 | 效用函数、缓冲跟踪、安全条件、victim 选择、I10 放回、I12 守卫、Sync-Evict、trace 安全 |
| `reproduction/tests/test_hiradix_wb_safe.py` | 7 | I13 a/b/c；每个用例在开关关闭时复现官方断言 |
| `reproduction/tests/test_serial_kv_io.py` | 3 | I14 串行 I/O 开关 |

均为 CPU 测试（用 `ast` 抽取真实方法，配合假树 / 假流），无需 GPU：

```powershell
python -m pytest reproduction/tests -q
```

---

## F. 复现命令

- 环境：`reproduction/env/install_env.sh`（48 GB 卡机器）；集群离线安装 `reproduction/env/hpc/offline_install.sh`。依赖清单 `reproduction/env/pip_freeze.txt`。
- 单次实验：`reproduction/scripts/run_experiment.sh`（服务端由 `server_ctl.sh` 启动，客户端 `trace_client.py` / `bench_paper.py`），系统与负载定义见 `reproduction/configs/systems.env`、`workloads.env`。
- 第三轮集群实验：`reproduction/env/hpc/track_a_r3.sh <模式>`，经 `submit.sh` / `submit_snap.sh` 提交（`job.sbatch`）。
- 分析：`analyze_runs.py`（Table 1 类）、`fig2_analyze.py`、`fig6_analyze.py`、`burstgpt_analyze.py`、`overhead_analyze.py`、`nsys_overlap.py`、`qos_eq12.py`、`r3_table.py`、`r3_audit.py`（均在 `reproduction/scripts/`）。
- 本报告的表与图：

```powershell
python final_materials/track_a_4090/scripts/build_tables.py
```

```powershell
python final_materials/track_a_4090/scripts/make_figures.py
```

```powershell
python final_materials/track_a_4090/scripts/make_diagrams.py
```

`build_tables.py` 读取仓库内 `reproduction/results/` 下的汇总文件；T14、T15 与 F19 额外读取仓库外的原始 trace（`D:\2026fall\os\paper\data_raw_track_a\unpacked\`），位置与校验和见 `reproduction/results/RAW_DATA_LOCATION.md`。

---

## G. 无效、被替代或仅作参考的数据

| 数据 | 状态 | 原因 |
|---|---|---|
| `results/stage4/runs_contaminated_gpu_shared_20261201/` | 排除 | 48 GB 卡被其他进程共享 |
| 48 GB 卡上 Table 2 / 保守系数中标记 *shared* 的运行 | 排除 | 同上 |
| `hpc_calib_INVALID_job1926086` | 排除 | 端口上残留的旧服务端响应了请求 |
| 作业 1937312 的 tf_fix 运行 | 无效 | trace 代码崩溃（预先事件） |
| 作业 1937714 的 tf_fix_sync / tf_fix_hs | 无效 | I12 崩溃 |
| I12 之前所有崩溃的变体 | 无效，已在 1939793（`r3_t2fix3`）、1939795（`r3_fig6_v4`）重跑 | I12 |
| pre-I11 / pre-I12 的未崩溃运行 | 保留，标注版本 | 结果与 I12 版本在 ±3% 内（burst_short 除外：637.5 vs 581.3） |
| README §2b 中的 Fixed 数字（+139/+153/+74/+69%） | 被替代 | pre-I12，主结果改用 T13 的 I12 数据 |
| 早期笔记"Sync-Evict 在四个负载上 +30%～47%" | 更正 | burst_long 仅 +2.9%（T13） |
| 早期笔记"正式运行 μ = 1" | 更正 | 实际为 2.0（服务端默认），sens2 中"cons2"与默认重复，用作噪声估计 |
| 20 分钟 BurstGPT 的失败请求（2/10,632 与 4、2/2,658） | 从指标中排除 | 客户端 `ServerDisconnectedError`，服务端无错误 |
| 第一次 nsys 剖析的计算占用 | 仅比例有效 | 图跟踪增加了启动开销，计算忙时只占窗口 25%～32%，绝对时间不可比 |
