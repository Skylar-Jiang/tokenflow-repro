# 分工与贡献（Track A）

本目录只覆盖 Track A（RTX 4090 + Llama-3-8B）。Track B（RTX 5060 / WSL2 / Qwen2.5-0.5B）的报告由队友另行撰写，本报告不包含其实验结果。

## 1. Track A 完成的工作

| 类别 | 内容 |
|---|---|
| 环境 | 实验室 RTX 4090 与 Paratera HPC RTX 4090 环境搭建（离线安装、24 GB KV 校准、GPU 干净性守卫） |
| 复现实验 | Fig. 2、Table 1 / Fig. 16–17（实验室 + HPC）、BurstGPT 180 s 与 20 分钟、Fig. 6 / 18 机制测试、Fig. 19–20、Table 2（官方树 + Fixed）、Fig. 22–23、§7.6 开销、§5 nsys 剖析 |
| 代码审计 | 官方代码问题 I1–I9 及本轮新发现的 I10 |
| 增益来源分析 | priority-only / HiCache-only / 墙钟缓冲等消融，证明官方增益来自 SGLang 优先级抢占 |
| Fixed TokenFlow | `tokenflow_fix.py`（580 行）与调度钩子；工程修正 I11–I14；33 项 CPU 单元测试 |
| **Sync-Evict** | 发现写穿下被抢占 KV 无法立即驱逐的问题，设计并实现同步驱逐，定义并统计重试成功率 |
| 其他策略 | 滞回、代价感知、冷却、最短运行、老化、组合策略的实现、校准与正式评估 |
| 指标 | QoS Eq. 1–2 权重网格、有效吞吐、卡顿、输出一致性检查 |
| 本报告 | report.md、appendix.md、表 T01–T18、图 F01–F26、全部说明文档与生成脚本 |

## 2. 使用的 Track B（队友）工具

下列工具由队友编写，Track A 在 4090 / 8B 上运行时原样使用或在其基础上构建；相关结果在报告中都已注明。

| 工具 | 在 Track A 中的用途 | 报告位置 |
|---|---|---|
| Andes v1 移植（`prepare_andes.py` 等） | Table 1 负载上的 Andes 对比 | 3.3、7、T05 |
| Andes v2 移植 | BurstGPT 对比、乒乓现象诊断 | 4.3、7、T06、T07 |
| BurstGPT 窗口搜索、`prepare.py`、`replay.py` | 选择窗口 A/B；Track A 用 Llama-3 tokenizer 重建 fixture | 3.2、4.3 |
| Table 2 消融开关（无卸载 / 无写穿 / 无重叠，含 `SGLANG_REPRO_SERIAL_KV_IO`） | 官方树上的 Table 2 消融 | 4.6、T10a |
| 墙钟缓冲 `PAPER_BUFFER` | I3 修正的参照（Fixed TokenFlow 采用相同语义，独立实现） | 附录 A |
| 被抢占 KV 插入（`cache_preempted`） | Fixed TokenFlow 中 I6 修正的思路 | 5.2 |
| HiCache 主机池驱逐修复（`host-eviction.diff`） | Track B 树（`tokenflow_trackb`）中包含 | 4.6、4.7 |
| `policy_ext`（滞回 / 老化，官方风格树） | 早期 8B 对比：在官方风格树上与基线差异 ±1.2%（策略不触发抢占） | 7 |

队友较新的 `20-innovation.patch` 未在 8B 上运行。

## 3. 外部资源

- 论文与上游代码：SJTU-RTEAS/TokenFlow（commit `2f2ec646a`），SGLang（`505eb312e`）。
- BurstGPT 公开 trace。
- Llama-3-8B-Instruct 模型权重。
- 计算资源：实验室 RTX 4090 服务器；Paratera HPC RTX 4090（第三轮约 27.7 GPU·小时）。
