# 图的来源

- **F01–F06**：示意图，由 [scripts/make_diagrams.py](scripts/make_diagrams.py) 绘制，不含实验数据（F03 是手工设定数字的玩具示例；F06 中的比例取自 T14）。
- **F07–F26**：由 [scripts/make_figures.py](scripts/make_figures.py) 从 [tables/](tables/) 中的 CSV 绘制（F19 直接读取仓库外原始剖析时间线 `prof_timeline.csv`）。每张图底部有一行来源说明（平台、重复次数、作业 / 数据目录）。
- **E01–E13**：此前各阶段分析脚本生成的原图，由 `make_figures.py` 原样复制，来源路径如下。

所有图同时输出 PNG（200 dpi）和 SVG。

| 图 | 内容 | 数据 | 对应论文 | 报告章节 |
|---|---|---|---|---|
| F01 | 系统结构 | 示意 | 论文系统结构图 | 2.1 |
| F02 | 请求生命周期 | 示意 | — | 2.1 |
| F03 | 缓冲感知玩具示例 | 示意 | §4 思想 | 2.3 |
| F04 | 分层 KV 与 I/O 机制 | 示意 | §5 | 2.4 |
| F05 | Fixed TokenFlow 调度路径 | 示意 | — | 5.2 |
| F06 | Sync-Evict 机制 | 示意（比例来自 T14） | — | 6.2 |
| F07 | Fig. 2 动机 | T01（作业 1937248） | Fig. 2 | 4.1 |
| F08 | 官方 TokenFlow Table 1（24 GB 卡） | T03 | Table 1 / Fig. 16–17 | 4.2 |
| F08b | 官方结果 vs 论文 | T04 | 同上 | 4.2 |
| F09 | 官方增益来源消融 | T02（48 GB 卡） | — | 4.2 |
| F10 | BurstGPT 180 s 官方 + 队列时间线 | T06 | Fig. 12–13 | 4.3 |
| F11 | BurstGPT 20 分钟等待 / 运行时间线 | `r3_burst20fix`（作业 1944399） | Fig. 14–15 | 4.3 |
| F12 | Fig. 6 后到 TTFT：官方 vs Fixed | T08a、T08b | Fig. 6 | 4.4、5.5 |
| F14 | 阅读速度 | T09a | Fig. 20 | 4.5 |
| F15 | 混合阅读速度 | T09b、T09c | Fig. 19 | 4.5 |
| F16 | Table 2 消融：论文 / 官方树 / Fixed | T10a、T10b、T10c | Table 2 | 4.6、8.1 |
| F17 | 敏感性 Δt、μ | T11a、T11b | Fig. 22–23 | 4.7 |
| F18 | 调度开销 | T12 | §7.6 | 4.8 |
| F19 | GPU 物理时间线（nsys） | 原始 `r3_prof/tffix3_*/prof_timeline.csv`（作业 1944396） | §5 | 4.8 |
| F20 | Sync-Evict 计数器 | T14 | — | 6.3 |
| F21 | Table 1：Fixed / Sync 主结果 | T13 | Table 1 | 5.4、6.4 |
| F22 | BurstGPT：Fixed / Sync | T16、T07 | Fig. 12–15 | 6.4 |
| F23 | QoS 最优系统热图 | T18 | Eq. 2 | 9.1 |
| F24 | TTFT–卡顿权衡 | T13 | — | 9.1 |
| F25 | 创新策略校准 | T17（作业 1937429，pre-I11） | — | 7 |
| F26 | Andes 对比 | T05 | — | 7 |
| E01 / E02 | token 时间线 burst_short / long | `r3_fig23/fig23_fig18_burst_*.png` | Fig. 18 | 4.4 |
| E03 / E13 | Δt 时间线 burst_short / long | `r3_fig23/fig23_dt_burst_*.png` | Fig. 22 | 4.7 |
| E04 | 保守系数时间线 | `r3_fig23/fig23_cons_burst_short.png` | Fig. 23 | 4.7 |
| E05 / E06 | Fig. 6 官方 count / memtight 时间线 | `p0_fig6/fig6_timeline_*.png` | Fig. 6 | 4.4 |
| E07 / E08 | Fig. 6 Fixed memtight / count 时间线 | `r3_fig6_v4/`、`r3_fig6_v2/` | Fig. 6 | 5.5 |
| E09 | BurstGPT 20 分钟官方时间线 | `r3_burst20/timeline_burst_winB_20m.png` | Fig. 14 | 4.3 |
| E10 | BurstGPT winA 时间线 | `hpc_burst/analysis/timeline_burst_winA_p180.png` | Fig. 12 | 4.3 |
| E11 | Fig. 2 原图 | `r3_fig2/fig2_4090.png` | Fig. 2 | 4.1 |
| E12 | stage 4 trace 时间线 | `stage4/figures/timeline_burst_short_r0.png` | Fig. 18 | 4.4 |

（编号 F13 未使用。）
