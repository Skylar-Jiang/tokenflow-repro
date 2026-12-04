# Team status and remaining replication work (as of 2026-12-04)

Two result trees exist in this repo:
- `reproduction/` — Llama-3-8B-Instruct bf16 on RTX 4090: lab server (48 GB card, 24 GB-equivalent KV cap) and the
  Paratera HPC (true 24 GB card). Official TokenFlow code; ~190 measured runs.
- `integration/rtx5060-full-20261203/` — teammate's work (commit `24a86f5e0`): Qwen2.5-0.5B-Instruct on an RTX 5060
  Laptop GPU under WSL2; 223 runs (184 main + 39 follow-up), 0 failed requests, identical workload hashes across
  systems, 3 reps for every formal configuration. Her own validation file marks `local_complete: false`
  (2 failed pilot runs, load-evict overlap not observed in the formal burst) and says so openly.

## 1. What the teammate's work adds

| Paper item | Her result (0.5B, RTX 5060 Laptop, WSL2) | Value for the report |
| --- | --- | --- |
| Table 2 ablation (w/o offload / write-through / overlap) — previously **not done** | Implemented: `nooffload` = policy without HiCache, `nowritethrough` = write-back (`SGLANG_REPRO_WRITE_BACK`), `nooverlap` = serialized KV I/O (`SGLANG_REPRO_SERIAL_KV_IO`), on the wall-clock variant, burst-long, 3 reps. Paper ordering **not reproduced**: first offload made it 2.2× slower (WSL I/O); after her mapped-KV fix all four variants are equal (eff. 214–227 tok/s, 154–165 s) | First implementation of Table 2; mechanism works, no benefit on this platform |
| Fig. 22 (reschedule Δt 0.5/1/1.5 s) | wall500/1000/1500 → flat (eff. 158.6 / 156.7 / 154.4) | Covers Fig. 22 on a small model |
| Fig. 23 (buffer conservativeness) | official flag is a no-op; her variant with 20.0 gives lower eff. (143 vs 157) | Partially covered |
| §7.6 scheduling overhead | 0.67–0.72 ms per policy decision vs ~0.03 ms SGLang (paper: 0.4 vs 0.07 ms); tracing overhead negligible | Covers §7.6 |
| Andes baseline (not released by the authors) | Ported the Andes authors' public QoE scorer + selector into SGLang; 2,208 decisions, **0** preemptions proposed; ≈ SGLang in all workloads | Andes column available (small model) |
| BurstGPT real trace (§7.2) | 20-min original-timestamp replay: load far too low (≈4 tok/s effective, TTFT 0.1 s for every system) → no contention, no difference | Pipeline exists, but not a meaningful replication yet |
| Azure public production burst (stand-in for private traces) | 5-s burst, 132 req, 1 rep: TokenFlow worse (eff. 106 vs 165) | Indicative only (1 rep, WSL I/O) |
| Fig. 19/20 rates, controlled matrix | TokenFlow **much worse** than SGLang everywhere (burst short eff. 191 vs 500; Poisson-4 mean TTFT 94 vs 6.5 s) | See caveat below |
| Platform engineering | GPU-kernel writes into mapped host memory + DMA loads ("hybrid"): long burst 340 → 157 s; exact KV round-trip check; overlap 1.3 ms in microbenchmark | Her own contribution, not paper code |
| OS-style extensions | preemption hysteresis (explicit preemptions 8 → 0 near threshold), waiting aging (lower P99 TTFT, more rebuffering); combined policy failed her pre-set criteria | Course "innovation" material |
| Upstream bug fix | HiCache host-pool eviction could crash when the host pool is full (`source/host-eviction.diff`) | Worth citing as a found bug |

**Caveat for the report.** Her controlled results show TokenFlow far behind SGLang, but her own controls attribute
this to the platform, not the scheduler: "HiCache only" is equally slow (eff. 210 vs 501), "priority scheduling
only" equals SGLang, the GPU has a single copy engine under WSL2 (`async_engine_count: 1`), HiCache uses the
`direct` I/O backend, and every run writes ~3.7 GB GPU→CPU. With a 0.5B model (≈3,000 tok/s) requests are also too
short-lived for buffer-aware scheduling to matter. These runs should be presented as "TokenFlow on a
single-copy-engine laptop GPU", not as a counter-example to the paper. Her TokenFlow configuration also differs
from ours (reschedule interval 128 ticks, `--enable-priority-scheduling`, no chunked prefill, `--hicache-ratio 1`).

## 2. Combined coverage of the paper

| Paper experiment | Status | Where |
| --- | --- | --- |
| §3–6 mechanisms ↔ code | done | `reproduction/notes/paper_mapping.md`, `os_concepts.md` |
| Fig. 12/13 real traces (H200/A6000, Llama3-8B/Qwen2.5-8B) | **missing** (hardware; BurstGPT replay only at non-stressing load on 0.5B) | – |
| Fig. 14/15 queue/running timelines (32B, H200, 20-min BurstGPT) | **missing** (hardware); her trace-queue plot is at too low load | – |
| Fig. 16/17 RTX 4090 burst/Poisson | done for SGLang, SGLang-chunked, TokenFlow on 2 platforms (8B); Andes only on 0.5B | `reproduction/notes/stage4_*.md` |
| Fig. 16/17 H200 rows | not possible (hardware) | – |
| Fig. 18 timelines + preemption | done (8B, traced) | `reproduction/notes/stage5_mechanism.md` |
| Fig. 19 multi-rate | done: 8B 1 rep, 0.5B 3 reps; no per-rate differentiation | both trees |
| Fig. 20 rates 20/25/30 | done on both | both trees |
| Fig. 21 Ascend 910B | not possible | – |
| Fig. 22 Δt | done: 8B (5000 vs 50 ticks), 0.5B (0.5/1/1.5 s) | both trees |
| Fig. 23 conservativeness | flag is a no-op in official code; her variant tested 1 vs 20 | both trees |
| §7.6 overhead | done (0.5B) | integration tree |
| Table 2 ablation | done on 0.5B/WSL only; **missing on 8B / native Linux** | integration tree |
| Andes | ported (0.5B); **missing on 8B** | integration tree |
| Ablation "priority scheduling alone = TokenFlow gains" | done on 8B, both platforms; consistent with her `priority` ≈ SGLang at 0.5B | `reproduction/notes/stage6_results.md` |

## 3. What still needs to be done (priority order)

1. **Table 2 on Llama-3-8B, native Linux GPU with two copy engines** (lab GPU0 or HPC 24 GB card), workload
   burst-long (= paper's "4090 (b)"), 4 variants × 3 reps, using her patches/env flags on top of our runner.
   This is the one paper table with no meaningful data yet. ≈ 1.5 GPU-h (≈ 4 CNY on HPC).
2. **Andes on Llama-3-8B** for the Fig. 16/17 matrix (her port, 4 workloads × 3 reps). ≈ 1 GPU-h.
3. **BurstGPT replay at a saturating load on Llama-3-8B** (time-compressed so the server is busy, e.g. 2–4 req/s
   average; SGLang / chunked / TokenFlow / priority-only, 3 reps) as the adaptation of Fig. 12–15, including the
   queued/running-requests timelines. ≈ 2–3 GPU-h.
4. Optional: 2 more reps of Fig. 19 on 8B; a wall-clock Δt sweep (0.5/1/1.5 s) on 8B for Fig. 22.
5. Report integration: one combined results table per paper figure, stating model, GPU and platform for each
   number; keep the WSL2 TokenFlow results in a separate "platform limitation" subsection.

Not achievable with our resources: H200/A6000/Ascend runs, Qwen2.5-32B, the authors' private production traces,
and the authors' own Andes implementation.
