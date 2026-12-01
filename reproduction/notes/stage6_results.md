# Stage 6 — ablation and optional extensions (executed 2026-12-01 05:31–08:50, same platform as Stage 4)

Data: ablation runs in `results/stage4/runs/` (same protocol as Stage 4, 3 reps), extensions in
`results/stage6/runs/`; tables `results/stage4/processed/summary_stage4_all.md`, `results/stage6/processed/summary_ext.md`;
figures `results/stage4/figures/ablation_all.png`, `results/stage6/figures/mixed/`.

## 1. Where does TokenFlow's gain come from? (ablation, 3 reps, % vs SGLang)

| system | what it changes vs SGLang (chunk 2048) | burst short eff. | burst long eff. | poisson2 eff. | poisson4 eff. | burst short P50 / P99 TTFT (s) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| SGLang (no chunk) | baseline | 256.7 | 234.9 | 394.9 | 425.4 | 23.0 / 46.7 |
| HiCache only | + hierarchical cache (write-through) | +1.6 % | +3.5 % | +1.7 % | +5.0 % | 23.2 / 47.1 |
| SGLang + priority sched., **no** priority preemption | + priority sort only | +1.3 % | +2.5 %* | – | – | 23.1 / 46.8 |
| **SGLang + priority sched.** (preemption on) | + priority-preemption mode | **+32.2 %** | **+12.7 %** | −0.8 % | +1.9 % | **2.4 / 28.9** |
| HiCache + priority sched. | both, no `paper_v1` | +31.9 % | +14.3 % | +0.7 % | +0.5 % | 2.5 / 29.1 |
| **TokenFlow** (official) | `paper_v1` (+ forced priority preemption + SyncCache/HiCache) | **+32.0 %** | **+10.3 %** | −0.2 % | +2.3 % | 2.5 / 29.1 |
| TokenFlow, interval 50 ticks | policy actually active | +32.8 % | +14.8 % | −6.2 % | −1.2 % | 2.2 / 29.0 |
| TokenFlow, wall-clock decay, Δt = 1 s (our variant) | buffer drains in real time | +33.2 % | +11.2 % | +1.4 % | +0.6 % | 2.1 / 28.9 |

\* 2 of the 3 burst-long runs of this row overlapped with another tenant's small GPU process (`gpu_foreign.log`); the
result is consistent across reps but flagged.

**Conclusion.** With the released code, the entire burst improvement is reproduced by plain SGLang with
`--enable-priority-scheduling` (priority preemption on), and disappears when priority preemption is disabled. The
traces (Stage 5) show that no priority preemption is ever executed; the effective change is that in
priority-preemption mode the scheduler resets `running_batch.batch_is_full = False` at every step
(`scheduler.py::_get_new_batch_prefill_raw`), so prefill admission is retried every iteration and new requests start
earlier (P50 TTFT 23 s → 2.4 s). The buffer-aware objective, its time-unit fix, and making it active do not add
further benefit, and with frequent rescheduling Poisson performance gets slightly worse (more KV churn).
This is a property of the public implementation, not necessarily of the system measured in the paper.

## 2. Fig. 20 — different consumption rates (burst short, 3 reps)

| rate | SGLang eff. (tok/s) | TokenFlow eff. (tok/s) | gain | paper gain |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 256.7 ± 0.0 | 338.7 ± 0.0 | +32.0 % | +53.7 % |
| 25 | 378.8 ± 48.5 | 438.3 ± 3.0 | +15.7 % | +48.7 % |
| 30 | 479.9 ± 61.4 | 589.3 ± 0.3 | +22.8 % | +52.9 % |

TokenFlow is consistently better and much more stable (SGLang is bimodal across repetitions at 25/30 tok/s: one
run reaches ~1050 tok/s raw, the others ~915), but the gains are about half of the paper's.

## 3. Fig. 19 — mixed rates (40 % at 15 tok/s, 60 % at 20 tok/s, burst short, 1 rep, tracing client)

| system | rate | #req | mean generation rate (tok/s) | mean TTFT (s) | eff. ratio | mean stall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SGLang | 15 | 22 | 41.0 | 14.5 | 0.23 | 0.06 |
| SGLang | 20 | 38 | 41.1 | 14.7 | 0.29 | 0.05 |
| TokenFlow | 15 | 22 | 40.9 | 12.9 | 0.23 | 0.34 |
| TokenFlow | 20 | 38 | 38.1 | 12.4 | 0.31 | 0.58 |

Overall effective throughput 315.0 vs 285.0 (+10.5 %). Both systems serve every request at ~2× its target rate;
the paper's "each request type maintains its own target rate" behaviour is not observed (no rate differentiation).

## 4. Not done in Stage 6
- Table 2 (w/o offload / write-through / load-evict overlap): the official code has no switches; emulating them
  would require source changes that are not demonstrably equivalent to the paper's ablation.
- Fig. 22 (Δt): only two points (5000 vs 50 ticks) — see table above. Fig. 23 (buffer conservativeness): the flag
  is stored but never used by `PaperV1OffloadReschedulePolicy` (Stage 0), so sweeping it would be meaningless.
- BurstGPT trace replay, RTX 5090 cross-hardware, Andes: not run (time; Andes not released). The true-24 GB
  RTX 4090 replication on the Paratera HPC was prepared (env, model, source staged) but blocked by the expired
  papp_cloud login token.
