# RTX 5060 Laptop / WSL2 复现交接

Qwen2.5-0.5B-Instruct，WSL2 Ubuntu 24.04，单张 RTX 5060 Laptop GPU。上游 TokenFlow 版本见 [base-commit.txt](source/base-commit.txt)。本机共核验 **223 轮有效推理实验**，包括主实验 184 轮、补跑 39 轮。

## 完成内容

- 主实验完成论文 §7.2–§7.6 的本机对照，包括 36 轮受控负载、同一 20 分钟 BurstGPT 原时序回放、多速率、参数敏感性、调度开销和缓存消融。固定请求、启动配置、TTFT、有效吞吐、队列和资源数据均已归档。
- WSL 单拷贝引擎上，用 GPU kernel 写回映射 Host KV，保留 DMA 换入。四种长突发消融各三轮。完整组平均 156.8 秒，上一版 direct 为 340.0 秒。正式长突发三轮中一轮观测到 0.668 ms 交叠，串行组三轮为 0 ms。完整组与串行组的整批耗时接近。
- 将 Andes 公开的 QoE 评分和请求选择器接入 SGLang，完成 12 轮受控实验及 105 请求的 BurstGPT 回放。该移植记录到调度决策，未触发主动抢占。另完成同一 Azure 公开生产突发的四组对照，每组 132 请求。
- 操作系统方向还测试了抢占迟滞和等待老化。迟滞在近阈值定向试验中把显式抢占从 8 次降到 0 次。老化降低了长突发 P99 首 token 延迟，也增加了重缓冲时间。组合策略未达到预设综合门槛。

## 文件入口

- [主实验验收](validation/full.json) · [补跑验收](validation/retry.json) · [映射 KV 逐值校验](validation/mapped-kv-roundtrip.json)
- [主实验逐轮](tables/full-per-run.csv) · [补跑逐轮](tables/retry-per-run.csv) · [Andes 对照](tables/andes-matched-comparison.csv) · [创新评估](tables/innovation-outcomes.json)
- [受控实验图](plots/controlled-metrics.png) · [BurstGPT 队列图](plots/trace-queue.png) · [混合搬运消融图](plots/hybrid-ablation.png) · [Azure 对照图](plots/azure-production.png)
- [主实验配置](protocol/full-configs.json) · [补跑配置](protocol/retry-configs.json) · [固定请求指纹](protocol/retry-fixtures.json) · [运行与分析脚本](runner/)

## 复现边界与原始数据

论文作者自用的 Andes 实现和私有生产轨迹尚未取得。补充材料复用了 [Andes 作者公开实现](https://github.com/AmberLJC/vllm-0.6.1/tree/3cc5c8458bd2a2744b8392ab6aa311c645105655) 的算法，并使用 [Azure 公开生产轨迹](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md) 的 5 秒片段。公开时序轨迹按原始长度生成确定性输入，未包含原提示文本。

[运行脚本](runner/) 是实测版本的快照。[基础补丁](source/runner-base.patch) 对应上游固定提交。运行前将 runner 下的 repro 和 reproduction 文件放到该上游检出目录，按阶段初始化源码副本和数据目录。启动器和分析入口引用了本机已有 Python 环境、模型、数据、原服务与分析依赖路径。

完整逐 token 输出、服务日志、资源监控与失败试跑留在本机 WSL 的 TokenFlow_Project/tokenflow-team-integration/local-runs/full-20261203 和 retry-20261203。本目录收录统计、图表、协议、验收记录和代码。
