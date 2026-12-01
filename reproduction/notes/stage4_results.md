# Stage 4 — Section 7.3 controlled workloads (RTX 4090, 24 GB-equivalent) — executed 2026-12-01

**Platform**: lab server 10.137.144.34, GPU0 = RTX 4090 48 GB (AD102, PCIe Gen4 x16) with the KV pool capped to the
24 GB-card value (37,225 tokens, `notes/experiment_design.md`). Llama-3-8B-Instruct bf16. Lengths: paper-normal
(means 512/1024 short, 1024/2048 long). Consumption rate 20 tok/s. 3 repetitions, identical request sequences
(seed 2026). One persistent server per system with warmup + `flush_cache` before each run. Time: 02:23–05:17 CST.
No foreign GPU process was present during any of the 48 runs (`runs/*/gpu_foreign.log` all 0). All 48 runs:
every request completed, 0 failures.

Data: `results/stage4/runs/` (compact per-run data in Git), full raw outside Git (`results/RAW_DATA_LOCATION.md`),
metrics `results/stage4/processed/run_metrics.csv`, `request_metrics.csv`, tables `summary_stage4.{md,csv}`,
figures `results/stage4/figures/` (`fig16_burst_main.png`, `fig17_poisson_main.png`, `ablation_all.png`, `timeline_*`).

## Main table (mean ± std over 3 reps; % vs SGLang without chunked prefill)

| workload | system | Eff. thpt (tok/s) | Raw thpt (tok/s) | Mean TTFT (s) | P50 TTFT (s) | P99 TTFT (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Burst short (60) | SGLang | 256.7 ± 0.0 | 917.8 ± 0.7 | 15.2 | 23.0 | 46.7 |
| | SGLang (chunked) | 260.0 (+1.3 %) | 918.4 (+0.1 %) | 14.5 (−4.9 %) | 23.1 | 46.8 |
| | HiCache only | 260.9 (+1.6 %) | 917.2 (−0.1 %) | 14.6 (−4.3 %) | 23.2 | 47.1 |
| | **TokenFlow** | **338.7 (+32.0 %)** | **1102.7 (+20.1 %)** | **12.6 (−17.5 %)** | **2.5 (−89.3 %)** | **29.1 (−37.6 %)** |
| Burst long (80) | SGLang | 234.9 ± 1.5 | 646.7 ± 2.4 | 81.4 | 89.0 | 182.2 |
| | SGLang (chunked) | 242.4 (+3.2 %) | 650.4 (+0.6 %) | 78.2 (−3.9 %) | 89.2 | 146.9 (−19.4 %) |
| | HiCache only | 243.0 (+3.5 %) | 655.2 (+1.3 %) | 78.5 (−3.5 %) | 89.5 | 147.6 (−19.0 %) |
| | **TokenFlow** | **259.0 ± 3.6 (+10.3 %)** | 661.5 (+2.3 %) | **66.1 (−18.7 %)** | **54.9 (−38.3 %)** | **144.4 (−20.7 %)** |
| Poisson λ=2 (200) | SGLang | 394.9 ± 4.3 | 1148.3 | 21.1 | 19.2 | 50.9 |
| | SGLang (chunked) | 395.0 (+0.0 %) | 1147.0 | 20.9 | 18.6 | 50.8 |
| | HiCache only | 401.5 (+1.7 %) | 1158.6 | 21.6 | 20.0 | 51.5 |
| | TokenFlow | 394.1 ± 9.6 (−0.2 %) | 1144.8 (−0.3 %) | 22.4 (+6.6 %) | 19.7 | 59.1 ± 8.4 (+16.3 %) |
| Poisson λ=4 (200) | SGLang | 425.4 ± 7.6 | 1150.6 | 40.1 | 37.4 | 90.1 |
| | SGLang (chunked) | 429.3 (+0.9 %) | 1159.7 | 39.9 | 36.9 | 90.0 |
| | HiCache only | 446.8 (+5.0 %) | 1175.3 (+2.1 %) | 38.5 (−3.9 %) | 36.1 | 87.9 (−2.4 %) |
| | TokenFlow | 435.2 ± 3.7 (+2.3 %) | 1164.3 (+1.2 %) | 40.9 (+2.0 %) | 35.8 | 95.9 ± 9.7 (+6.4 %) |

Extra columns (ITL, stalls, rebuffering, fraction of requests generated below 20 tok/s, completed/failed, GPU memory,
server RSS) are in `summary_stage4.md`. TokenFlow's server RSS ≈ 36 GB (32 GiB pinned host KV pool) vs ≈ 8.5 GB for
SGLang; GPU memory peaks differ only by allocator caching (KV pool identical).

## Comparison with the paper (RTX 4090 rows of Fig. 16 / 17)

| | Paper (RTX 4090) | This reproduction |
| --- | --- | --- |
| Burst: effective throughput | "up to 52.9 %" higher | +32.0 % (short), +10.3 % (long) |
| Burst: P99 TTFT | "up to 80.2 %" lower | −37.6 % (short), −20.7 % (long) |
| Burst: mean TTFT | "up to 48.4 %" lower | −17.5 % (short), −18.7 % (long) |
| Burst: raw throughput | "similar to SGLang" | +20 % (short), +2 % (long) — not degraded |
| Poisson: effective throughput | up to +82.5 % (4090) | ≈ 0 % (λ=2), +2.3 % (λ=4) — **not reproduced** |
| Poisson: TTFT | lower | equal or slightly higher, larger variance |
| Andes | worse than SGLang in throughput | not run (not released) |

Agreement: under bursts TokenFlow clearly improves responsiveness (especially median/P99 TTFT) and effective
throughput without hurting raw throughput, and SGLang with/without chunked prefill behave almost identically —
qualitatively matching Fig. 16. Disagreement: magnitudes are smaller, and the Poisson gains are absent.

## Interpretation (evidence in Stage 5 notes)
- The `hicache_only` control (HiCache + write-through without `paper_v1`) gives no burst gain, so the improvement
  comes from the `paper_v1` scheduling path (forced priority scheduling + preemption with policy priorities),
  not from merely having a CPU KV tier.
- The code differs from the paper (Stage 0 mapping): tick-based buffer decay (1 s per scheduler tick), reschedule
  every 5000 ticks, objective without the paper's exponential stall penalty, admission via SGLang's priority
  preemption. These plausibly explain the weaker / absent gains; Stage 5 traces and the Stage 6 wall-clock variant test this.
- Differences in setup that may also matter: 48 GB card with a 24 GB-equivalent KV cap (same chip and bandwidth);
  the paper's exact prompt/length distribution, request count for Poisson runs, host pool size and SGLang version
  are unknown; we used ShareGPT-token prompts with normal lengths (std 10 %, our assumption).

## Contaminated attempt (excluded)
Seven SGLang runs on 2026-12-01 00:10–00:57 shared GPU0 with another training job (99 % util). They are kept as
`results/stage4/runs_contaminated_gpu_shared_20261201/` for transparency and excluded from all tables.
