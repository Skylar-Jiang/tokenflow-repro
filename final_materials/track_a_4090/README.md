# TokenFlow 复现与改进 — Track A 最终材料（RTX 4090 + Llama-3-8B）

| 文件 | 内容 |
|---|---|
| [report.md](report.md) | **主报告**（中文）：论文原理、复现结果、Fixed TokenFlow、Sync-Evict、其他策略、消融、QoS 权衡、OS 概念对应 |
| [appendix.md](appendix.md) | 附录：I1–I14 详情、参数与开关、单元测试、复现命令、无效数据 |
| [data_sources.md](data_sources.md) | 每张表的来源文件、作业、节点、代码树、重复次数，以及口径说明与更正 |
| [experiment_coverage.md](experiment_coverage.md) | 论文实验覆盖矩阵与本组新增实验 |
| [figure_sources.md](figure_sources.md) | 每张图的数据来源 |
| [code_index.md](code_index.md) | 代码改动、提交、脚本与笔记索引 |
| [contributions.md](contributions.md) | Track A 工作与使用的 Track B 工具 |
| [tables/](tables/) | T01–T18 CSV 与汇总 [ALL_TABLES.md](tables/ALL_TABLES.md) |
| [figures/](figures/) | F01–F26（PNG + SVG）与 E01–E13 |
| [word/](word/) | 以上 Markdown 文档的 Word 版本（由 `build_word.py` 生成） |
| [scripts/](scripts/) | `build_tables.py`、`make_figures.py`、`make_diagrams.py`、`build_word.py` |

## 主要结论

1. 官方代码在突发负载下有效吞吐 +10%～+32%（论文最高 +52.9%），Poisson 负载无增益；增益来自 SGLang 优先级抢占，缓冲驱动抢占在所有测试中为 0 次（I1–I10）。
2. Table 2 卸载消融在官方代码上不复现（±4%）。
3. Fixed TokenFlow（按论文文字实现 + I11–I14）：有效吞吐 +65%～+157%，平均 TTFT −29%～−81%，卡顿 ×2.8～×9.3。
4. **Sync-Evict**（本组创新）：抢占后重试准入成功率 2% → 62%；在 burst_short、Poisson λ=2/4 上比 Fixed 再 +31%～+47%（burst_long +2.9%）；BurstGPT 窗口 B 同机器 vs chunked +54.5%。
5. QoS 权重扫描：卡顿权重 μ ≥ 5r 时，抢占式方案不再占优。

## 重新生成

```powershell
python final_materials/track_a_4090/scripts/build_tables.py
```

```powershell
python final_materials/track_a_4090/scripts/make_figures.py
```

```powershell
python final_materials/track_a_4090/scripts/make_diagrams.py
```

```powershell
python final_materials/track_a_4090/scripts/build_word.py
```

依赖：pandas、numpy、matplotlib，以及中文字体 Microsoft YaHei（Windows 自带）；生成 Word 另需 pandoc 与 python-docx。T14、T15、F19 需要仓库外原始数据，位置见 `reproduction/results/RAW_DATA_LOCATION.md`。

本目录只含 Track A 内容；Track B（RTX 5060）由队友另行提交。
