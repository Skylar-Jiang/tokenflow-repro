# 数据来源与口径（Track A）

所有表由 [scripts/build_tables.py](scripts/build_tables.py) 从下列文件重新计算（百分比都在脚本中由均值重新算出，不从笔记中抄写）。路径相对 `reproduction/results/`，除非标为"原始数据"。

**原始数据**位于仓库外 `D:\2026fall\os\paper\data_raw_track_a\`（SHA256 见该目录 `SHA256SUMS.txt`），HPC 上另有副本；更早阶段的原始数据在私有归档仓库。详见 `reproduction/results/RAW_DATA_LOCATION.md`。仓库内的 `runs/*/requests.compact.jsonl.gz` 是去掉生成文本后的紧凑副本，足以重算所有指标。

## 1. 表与来源

| 表 | 来源文件 | 作业 / 节点 | 代码树 | 重复 | 类别 |
|---|---|---|---|---|---|
| T01 | `r3_fig2/fig2_summary.csv` | 1937248 | 官方 | 3 | 基线 |
| T02 | `stage4/processed/summary_stage4_all.csv` | 实验室 .34 GPU0 x16 | 官方 + 消融 | 3 | 官方 / 诊断 |
| T03 | `hpc4090/processed/summary_hpc4090.csv` | 1907914、1912173 | 官方 | 3 | 官方 |
| T04 | 由 T02、T03 计算 | — | — | — | 官方 |
| T05 | `hpc_p2/tables/andes_matrix.csv` | 1925389/1925390 | 官方 + 队友 Andes v1 | 3 | 对比 |
| T06 | `hpc_burst/analysis/summary.csv`、`analysis_samenode/summary.csv` | 1926263/1926279；同节点 1926602 | 官方 + Andes v2 | 3 | 官方 |
| T07 | `r3_burst20/summary.csv`、`r3_burst20fix/summary.csv` | 1937251（wqd10naf05g8）；1944399（wqd10nba07g5） | 官方；`tffix_70176e29d` | **1** | 官方 / Fixed / 创新 |
| T08a | `p0_fig6/fig6_summary.csv` | 实验室 GPU1 | 官方 + tf_diag | 3 | 官方 / 诊断 |
| T08b | `r3_fig6_v2/`、`r3_fig6_v4/fig6_summary.csv` | 1937411（pre-I11）；1939795（I12） | fix | 3 | Fixed / 创新 |
| T09a | `stage6/processed/summary_ext.csv`、`stage4/...`、`r3_rates/rates2_runs.csv`、`r3_table1/p1b2_runs.csv` | 实验室；r3_rates2（wqd10nba08g4）；r3_p1b2（wqd10naf05g7, pre-I12） | 官方；fix | 3 | 官方 / Fixed |
| T09b | `hpc_p2/tables/fig19_per_rate.csv` | 1925389/1925390 | 官方 | 3 | 官方 |
| T09c | `r3_innov_burst/innov2_mixed_summary.csv` | wqd10nba08g6 | fix | **2** | Fixed / 创新 |
| T10a | `hpc_t2/tables/table2.csv`、`table2_clean/tables/table2.csv` | 1925389；实验室 GPU1 x4 | Track B 树 + 消融开关 | 3（实验室基线 1） | 官方 |
| T10b | `r3_table1/t2fix3_runs.csv` 等 | t2fix3（wqd10nae09g4）、t2fix4、t2wb5（wqd10nba06g2） | fix（I12、I13） | 3 | Fixed |
| T10c | 论文 Table 2 | — | — | — | 论文 |
| T11a | `hpc_p2/tables_p1final/trackb_variants.csv`、`tables/trackb_variants.csv` | 1926088 等 | Track B 树 | 3 | 官方风格 |
| T11b | `r3_sens/sens2_runs.csv` | wqd10nba08g4 | fix（pre-I12） | **2** | Fixed |
| T12 | `r3_overhead/overhead_summary.csv` | 1937432（wqd10naf05g7） | `tffix_7112d0480`（三个系统同一树） | 1 次长运行 | 开销 |
| T13 | `r3_table1/p1c_runs.csv`、`p1_official_runs.csv`、`p1b2_runs.csv` | r3_p1c（wqd10naf05g7）；r3_p1（wqd10nba06g1） | fix I12；官方 | 3 | **主结果** |
| T14 | 原始数据 `unpacked/<job>/_servers/*/tf_fix_trace.jsonl` 的 `final` 计数器 | 13 个作业，43 个服务器 | fix | — | 机制 |
| T15 | 原始数据 `unpacked/r3_prof/*/prof_overlap.json`、`r3_prof/*/prof2_overlap.json` | 1937370、1944396 | fix | 1 | 剖析 |
| T16 | `r3_winb_same/winb_runs.csv` | 1944400（wqd10nba07g7） | fix I12 | 3 | Fixed / 创新 |
| T17 | 转录自 `notes/r3_results.md` §6（原始汇总不在 Git） | 1937429 | fix（pre-I11） | 3 | 校准 |
| T18 | `r3_qos/<set>/` | 同 T13 / T16 / T07 | — | — | QoS |

## 2. 口径说明

1. **有效吞吐 ≠ 原始吞吐。** 有效吞吐按论文 §7.1.3：token 生成时缓冲 ≤ 10% L 权重 1，10%～20% L 线性降到 0。表中原始吞吐单列为 `raw_tput`。
2. **百分比都是同作业同节点比较。** "vs chunked" 使用同一节点上的 SGLang-chunked。T13 中官方 TokenFlow 在另一节点（wqd10nba06g1），用 `sglang_chunked@official_node` 作参照。跨节点数字不直接相减。
3. **节点差异。** 同一 Fixed TokenFlow 配置在窗口 B 上跨节点得到 365 / 450 / 404 tok/s，而 chunked 稳定在 295.7～297.7。因此跨作业的绝对数只作参考。
4. **I12 版本为主。** Fixed TokenFlow 有 pre-I11、pre-I12、I12 三个代码版本。主结果（T13、T16、T08b memtight、T10b、T07 fix 组）均为 I12 及以后。pre-I12 数据（T09a r=20、T11b）在表中注明。README §2b 的 +139/+153/+74/+69% 是 pre-I12 数字，已被 T13 替代。
5. **保守系数 μ = 2.0。** Fixed TokenFlow 正式运行使用服务端默认 `kv_offload_buffer_conservativeness=2.0`（已从 trace 的 config 事件核实），不是 `r3_results.md` §11/§18 所写的 1。因此 sens2 中显式设 μ=2 的"cons2"与默认配置相同，其差异（burst_long +1.3%、burst_short +2.4%）可作为噪声估计。
6. **Sync-Evict 的口径。** "重试成功率" = 内存路径抢占后同一轮重试准入成功次数 / 内存路径抢占事件数，按服务器实例累计其全部运行。T13 主表的 Sync-Evict 相对 Fixed 增益为 burst_short +46.8%、burst_long +2.9%、poisson2 +31.2%、poisson4 +42.0%。旧说法"四个负载都 +30%～47%"不准确。
7. **计数器范围。** 无 Sync-Evict：0.2%～4.4%（混合速度负载约 10%）；有 Sync-Evict：57%～83%；写回：59%～62%（T14，≥ 50 次内存路径抢占的服务器）。
8. **20 分钟回放为单次测量。** T07 每系统 1 次；官方 TokenFlow 两次 20 分钟回放分别为 +5.1%（wqd10naf05g8）和 +17.6%（wqd10nba07g5），chunked 两次为 256.2 和 255.9。
9. **实验室与 HPC 分开报告。** 实验室卡为 48 GB 改装卡，KV 池人为限制在 37,225 token；GPU1 为 PCIe x4。HPC 为标准 24 GB 卡（KV 37,215）。两者不混合计算。
10. **失败请求。** BurstGPT 中少量客户端 `ServerDisconnectedError` 从指标中排除，服务端无错误。
11. **QoS 权重。** λ、μ 以阅读速度 r 的倍数表示；τ₁/τ₂ 三组（5%/10%、10%/20%、20%/40% L），每负载 48 个权重点；"最优比例" = 该系统在多少个权重点上 QoS 最高。
12. **剖析数据。** nsys 使用 CUPTI 的 GPU 物理时间戳；图跟踪增加了启动开销，只有比例可比，绝对时间不可比。剖析运行不是性能运行。
