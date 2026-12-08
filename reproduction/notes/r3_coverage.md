# Round 3 (Track A independent completion): living task list and paper-coverage matrix

Hardware for all new data: dedicated Paratera RTX 4090 24 GB (PCIe x16), Llama-3-8B-Instruct BF16, KV pool 37,215
tokens (guarded), HiCache host pool 20 GiB (16 GiB in the Fig. 6 harness, as in round 2). Not reproduced on purpose:
H200 / A6000 / Ascend / 32B (no hardware, user decision).

Status vocabulary: **ran** (executed, numbers exist) · **trend** (direction of the paper's result reproduced) ·
**mechanism** (core mechanism observed in traces) · **modified** (only with a labelled modification: Fixed TokenFlow,
Track B tree, diagnostic switch) · **negative** (ran, paper's claim not reproduced) · **not done** (reason given).

## 1. Paper artifacts

| Paper item | Status | Evidence | Notes / difference from the paper |
|---|---|---|---|
| Fig. 1 (motivation, burst TTFT) | trend | Fig. 2 scan below | same mechanism (HOL blocking), smaller model |
| Fig. 2 (SGLang under bursts: TTFT, speed vs 2× reading speed) | **trend** (HOL blocking: TTFT 0.4 → 37 s at N = 120; speed ≈ 2× reading, 46–63 % of tokens unread at finish; 2 systems × 8 N × 3 reps) | `r3_results.md` §1, `results/r3_fig2` | x-axis = burst size 10–120 instead of "load 0.5–1.0" on H200 |
| Fig. 3–5 (concepts, QoS factors) | – | `scripts/qos_eq12.py` | QoS Eq. 1–2 implemented, see §3 |
| Fig. 6 (buffer-aware preemption example) | official: **negative** (0 preemptions); **modified (Fixed TokenFlow): mechanism reproduced** on memtight: late TTFT 10.4 → 1.4 s, victims resumed in time 15.7/16, KV reused (median 96.5 %), outputs identical | `r3_results.md` §4, `results/r3_fig6_v2` | |
| Fig. 7–10 (design figures: two-step scheduling, write strategies, sync chunked write, load–evict overlap) | mapped; Fig. 8–10 profiled | `notes/paper_mapping.md`, `notes/tf_fix_design.md`, `results/r3_prof` | |
| Fig. 11 (trace distribution) | adapted (BurstGPT window statistics) | `notes/burstgpt_8b.md` | |
| Fig. 12 / 13 (end-to-end on H200 / A6000, real traces) | adapted on 4090 (BurstGPT public trace) | `notes/burstgpt_8b.md` | different GPUs and traces; same metrics |
| Fig. 14 / 15 (queued / running requests over 20 min, BurstGPT) | ran 180 s × 3 (round 2); **20-min window B done** (job 1937251, `r3_results.md` §7): official TokenFlow +5.1 % eff. throughput, 0 proactive preemptions; Andes +10.5 % with +54 % P99 TTFT | `notes/burstgpt_8b.md`, `results/r3_burst20` | 32B/H200 → 8B/4090; window chosen for KV pressure |
| Fig. 16 / 17, Table 1 (4090 burst, Poisson) | trend (burst), negative (Poisson ≈ 0) | `notes/stage4_*.md`, `results/hpc4090` | priority scheduling alone gives the gain. **Fixed TokenFlow: +69 % to +153 % eff., TTFT −30 to −77 %, but 2–5× more stalled requests** (`r3_results.md` §9; pre-I12, rerun 1939788) |
| Fig. 18 (token timelines) | mechanism (official: no buffer preemption) | `notes/stage5_mechanism.md` | redo with the fix pending |
| Fig. 19 (mixed rates) | negative (official); **fix: both classes gain, 15 tok/s +122 %, 20 tok/s +86 %** (`r3_results.md` §13, pre-I12) | `notes/p1p2_8b.md`, `results/r3_innov_burst/mixed_summary.md` | rerun 1939791 |
| Fig. 20 (rates 20/25/30) | trend | `notes/stage6_results.md` | |
| Fig. 21 (Huawei Ascend 910B) | not done | – | no Ascend hardware (user decision) |
| Fig. 22 / 23 (Δt, conservativeness) | ran (Track B tree): flat / −1…−3.5 % | `notes/p1p2_8b.md` | conservativeness is a no-op in official code (I9). **With the fix: Δt dominates (0.25 s +60 %, 4 s −40 %), μ flat for 0.5–2** (`r3_results.md` §11) |
| Table 2 (ablation) | **negative** (all within ±1.5 %); explained by nsys: KV copies < 0.3 % of GPU time and 99 % overlapped; the "w/o overlap" switch does not remove the overlap | `notes/table2_8b.md`, `r3_results.md` §5 | |
| §5 memory management (write-through, overlap, PCIe) | **mechanism** (physical overlap 99 %, ≈ 22 GB/s copy kernels, write-through 4.3× write-back volume, write-through locks delay eviction); load–evict overlap not observable in these windows | `r3_results.md` §5, `results/r3_prof` | nsys 2025.5, profiling runs only |
| §7.6 scheduling overhead (text, no figure) | **ran** (job 1937432): policy cost per busy iteration 1.49 ms official (6.7 % of a model step), 0.46 ms fix (2.2 %); timers change end-to-end ≤ 5 % | `r3_results.md` §8, `results/r3_overhead` | |

## 2. Scheduler mechanisms (official vs Fixed TokenFlow)

See `notes/tf_fix_design.md` §2–3 (I1–I10 and the complete / partial / missing table).

## 3. QoS (Eq. 1–2), offline

`scripts/qos_eq12.py`. τ, α are tied to the §7.1.3 thresholds (λ = μ = 0 equals effective throughput exactly: max
difference 0.0 over 48 Table 1 runs). λ, μ are in multiples of the reading rate. Grid: 3 τ × 4 λ × 4 μ = 48 points.
Results in `results/r3_qos/{table1,p1p2,burstgpt}`.

Finding: the ranking of systems **depends on λ and μ**. On Table 1 at the default point (τ = 10/20 % L, λ = μ = r),
priority-only and official TokenFlow lead the burst workloads (burst short +63.6 / +60.7 vs SGLang −0.1). Across the
grid, however, plain SGLang is best at 52 % of the points for burst long (heavy TTFT weight favours it), and TokenFlow
at 52–58 % for Poisson. A single QoS number without stating λ and μ is therefore not a robust comparison. We report the
grid.

## 4. Task list (round 3)

Tree labels: `tffix_7112d0480` and older are **pre-I11** (KV-accounting leak on the memory preemption path, see
`tf_fix_design.md` §7). Formal Fixed TokenFlow results come from `tffix_75c994771` (I11 fixed). All jobs exclude the
two 23,028-MiB nodes (KV pool 31,819 ≠ 37,215) after job 1937670 hit one.

| # | Task | State |
|---|---|---|
| 1 | Fixed TokenFlow module, hooks, CPU tests (22), design note | done (I11 fix `75c994771`) |
| 2 | Fix tree on HPC, blob-verified (0 mismatches) | done (`tffix_75c994771`) |
| 3 | Fig. 6 validation count / mem / memtight + ablations (pre-I11) | done, job 1937411 (`r3_results.md` §4) |
| 4 | Fig. 6 v3 on corrected tree + output consistency + Table 2 ablation on memtight (no offload / write-back / sync) | done; crashed variants invalid (I12); rerun 1939795 → `r3_fig6_v4` |
| 5 | Fig. 2 scan | done, job 1937248 (§1) |
| 6 | 20-min BurstGPT, 4 official systems | done, job 1937251 (§7) |
| 7 | §5 nsys profiling (Table 2 switches, write policy) | done, job 1937370 (§5) |
| 7b | §5 re-profile Fixed TokenFlow memtight (H2D on resume, load–evict overlap), plain and sync | queued 1937699 → `r3_prof/tffix2_*` |
| 8 | §7.6 overhead (oh vs plain) | done, job 1937432 (§8) |
| 9 | Formal Table 1: chunked, tf_fix, h05, sync, hs × 4 workloads × 3 reps, same node | done (tf_fix, h05 valid; sync, hs crashed, I12) → rerun 1939788 `r3_p1c` |
| 9b | Table 1 official TokenFlow + chunked same node | done (§9) |
| 10 | BurstGPT 180 s A/B + Fig. 19 mixed rates: chunked, tf_fix, h05, sync, hs, 2 reps | done (§13–14; hs crashed) → rerun 1939791 `r3_innov_burst2` |
| 10b | BurstGPT 180 s official TokenFlow same node | done (§14) |
| 11 | Table 2 ablation on the fix (burst short/long × 3): tf_fix, no offload, write-back | crashed variants (I12), invalid → rerun 1939793 `r3_t2fix3` |
| 12 | Fig. 22 / 23 with the fix: μ ∈ {0.5, 1, 2, 4}, Δt ∈ {0.25, 1, 4} s, burst short/long × 2 | done (§11) |
| 13 | Fig. 20 rates 25 / 30 tok/s: chunked vs tf_fix, burst_short × 3 | done (§12) |
| 14 | Fig. 23 timelines (`scripts/fig23_timeline.py`) | script done; data from 12 |
| 15 | Andes v2 ping-pong analysis | done (§3) |
| 16 | Reliability / failure statistics, final coverage, README | after the jobs |

Cancelled (pre-I11 tree or bad node, no results used): 1937312, 1937569, 1937618, 1937620, 1937623, 1937624–1937628
(never started), 1937670 (23 GB node). Their result directories on HPC carry `INVALID_*.txt`.

## Round-3 I12 reruns (2026-12-08), all finished

| job | result | status |
|---|---|---|
| 1939788 `r3_p1c` | Table 1: tf_fix (I12), sync, hs × 4 × 3 | done, no crash; sync-evict +30–47 % over tf_fix (`r3_results.md` §16.1) |
| 1939791 `r3_innov_burst2` | BurstGPT A/B + mixed rates: tf_fix, sync, hs × 2 | done, no crash (§16.4) |
| 1939793 `r3_t2fix3` | Table 2 ablation: tf_fix, nooffload, wb × burst short/long × 3 | done; wb burst_long crashed in official `hiradix_cache` write-back path (§16.2) |
| 1939795 `r3_fig6_v4` | Fig. 6 mem/memtight: 6 systems × 3 | done, 36/36 runs ok (§16.3) |

Remaining gaps: Fig. 23 timelines from `r3_sens2`; same-node chunked for BurstGPT window B on the I12 tree (optional);
the write-back crash is documented, not fixed (upstream cache code, ablation only).
