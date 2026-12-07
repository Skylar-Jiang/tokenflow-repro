# Round 3 results (Track A, RTX 4090 24 GB, Llama-3-8B-Instruct BF16)

Every number states its job, node and code tree. Raw archives: `D:\2026fall\os\paper\data_raw_track_a\*.tgz`
(SHA256 in `SHA256SUMS.txt`). Coverage and task list: `r3_coverage.md`. Fixed TokenFlow design: `tf_fix_design.md`.

## 1. Fig. 2 micro-benchmark (SGLang, burst size scan) — job 1937248, node wqd10nba08g4, official tree

Workload: N requests at t = 0, 512 prompt / 1024 output tokens (`burst<N>` in `configs/workloads.env`), reading speed
20 tok/s, KV pool 37,215 tokens, 3 reps. Analyzer: `scripts/fig2_analyze.py`.

Final (job complete, 2 systems × 8 burst sizes × 3 reps, all requests succeeded; `results/r3_fig2/fig2_4090.png`):

| N | SGLang TTFT mean / P99 (s) | chunked TTFT mean / P99 (s) | share TTFT > 1.3 s (SGLang / chunked) | speed mean (tok/s) | speed P10 | unread at finish |
|---:|---|---|---|---:|---:|---:|
| 10 | 0.41 / 0.45 | 0.33 / 0.45 | 0 / 0 % | 54.5 | 54.4 | 63 % |
| 20 | 0.68 / 0.92 | 0.56 / 0.92 | 0 / 0 % | 47.6 | 47.0 | 58 % |
| 30 | 3.52 / 21.4 | 1.53 / 16.8 | 13 / 17 % | 44.7 | 42.2 | 56 % |
| 40 | 7.76 / 25.3 | 7.27 / 25.8 | 36 / 38 % | 44.4 | 41.0 | 55 % |
| 60 | 15.0 / 30.5 | 14.8 / 37.2 | 59 / 58 % | 39.8 | 35.6 | 50 % |
| 80 | 23.2 / 53.4 | 23.6 / 53.8 | 70 / 72 % | 39.4 | 34.8 | 49 % |
| 100 | 31.7 / 76.2 | 31.3 / 76.0 | 77 / 75 % | 38.6 | 33.0 | 48 % |
| 120 | 37.5 / 80.0 | 38.9 / 81.6 | 81 / 80 % | 36.2 | 20.9 | 46 % |

(speed / unread columns: SGLang; chunked within ±3 tok/s and ±2 points.) Chunked prefill does not change the
picture: it only helps around N = 30, where admission is at the edge of the KV pool.

**Reproduced (trend):** both halves of the paper's motivation. (1) Head-of-line blocking: TTFT explodes once the burst
exceeds what the KV pool admits at once (37,215 / 1,536 ≈ 24 requests). (2) Over-generation: even at N = 100 the
admitted requests decode at ~39 tok/s, about 2× the reading speed, and about half of every response is still unread
when its generation ends. That KV and compute could have served the queued requests. Difference from the paper: the
x-axis is burst size rather than "burst load 0.5–1.0", and the GPU is an RTX 4090, not an H200.

## 2. QoS (Eq. 1–2) sensitivity — offline, existing runs

See `r3_coverage.md` §3. λ = μ = 0 equals §7.1.3 effective throughput exactly. The system ranking changes with λ / μ.

## 3. Andes v2 ping-pong (directed check, job 1926133 calibration data, `max-running 4`)

Track B `10-andes.patch`, unmodified. One urgent request arrives while 4 warm requests decode.

| quantity | value |
|---|---|
| preemptions | 10 in 4.68 s (mean period 0.52 s) |
| recomputed prefix tokens | 17,216 (1,675–1,766 per preemption) |
| preemptors that were themselves earlier victims | 9 / 10 |
| victims that had already been preempted once | 6 / 10 |

Mechanism: Andes recomputes a victim on resume and ranks requests by QoE gain. While a victim waits, its buffer
drains, so its gain overtakes a running request's within one planning interval. It then preempts that request, and the
cycle repeats (warm-3 → warm-2 → warm-1 → warm-0 → warm-2 …). Nothing in the patch prevents re-victimising a request
that was just resumed: there is no hysteresis, cooldown or victim-safety rule. Fixed TokenFlow has (a) a victim-safety
rule (the victim's buffer must cover μ·(τ_evict + τ_load + Δt)), (b) one preemption round per Δt = 1 s, and
optionally (c) cooldown / minimum run time / hysteresis. Whether `tf_fix` shows any re-victimisation is checked in
§4 (`n_preempt` > 1 in the fix trace).

## 4. Fixed TokenFlow on the Fig. 6 harness — job 1937411 (tree `tffix_ac892eaf5`, pre-I11)

**Tree status.** These runs use a tree without the I11 fix (prefix lock on the memory path, `tf_fix_design.md` §7).
One run in this job (`mem tf_fix_noinsert` rep 2) hit the I11 abort. The rerun on the corrected tree
`tffix_75c994771` is job 1937671 (`results/r3_fig6_v3`, count / mem / memtight, plus no-offload / write-back / sync).

### 4.1 memtight (KV 11,000 tokens: the late phase arrives while the GPU is full), 3 reps, same node

Job 1937411 (node wqd10nba07g7) for all systems in the first table; calibration job 1937429 (node wqd10naf13g7) for the
second. Workload fingerprint `7b358484761908ea` in every run.

| metric | sglang (chunked) | priority only | **tf_fix** | tf_fix w/o memory-path preemption | tf_fix w/o KV insert |
|---|---:|---:|---:|---:|---:|
| requests ok | 16/16 | 16/16 | 16/16 | 16/16 | 16/16 |
| late TTFT mean / max (s) | 10.42 / 10.75 | 9.25 / 10.69 | **1.42 / 3.20** | 8.94 / 10.77 | 0.47 / 0.97 |
| late-request stall (s) | 2.46 | 7.24 | **0.12** | 0.85 | 0.59 |
| early-request stall (s) | 0.96 | 0.44 | 0.78 | 0.53 | 0.79 |
| requests that stalled | 1.33 | 5.0 | 0.33 | 0 | 0.33 |
| makespan (s) | 43.3 | 30.2 | 31.2 | 30.3 | 31.5 |
| buffer-aware preemptions / rep | 0 | 0 | 13.7 | 0 | 17.0 |
| victims resumed before their buffer ran out | 1/1 (retract) | 2/3 (retract) | 15.7/16 | 2/2 (retract) | 20.3/20.7 |
| host→GPU tokens / rep | 0 | 0 | 21.6 k | 2.1 k | 22.7 k |

Same tree on another node (calibration job): tf_fix late TTFT 1.40 / 3.20 s, late stall 0.06 s. **The effect
reproduces across nodes.** Round-2 official TokenFlow on memtight: 10.4 s (§4 of `p0_preemption_mechanism.md`).

Reading:
- **I2 is the decisive fix.** Without preemption on the KV-shortage path, the buffer-aware utility alone gives 8.94 s,
  the same as priority-only. With it, late TTFT drops by 85–86 % against both baselines while early requests stay
  within 0.8 s of stall.
- **KV insert (I6) is not what makes resume cheap under SyncCache.** Without the insert, resume still matches 87 %
  of the victim's KV (median), because SyncCache had already backed up most of it during decode. Without the insert
  the freed KV is also immediately usable (no write-through lock, §5 finding 6). The incoming request is admitted in
  the same pass, so late TTFT is even lower, at the price of more preemptions (17 vs 13.7 / rep). The `sync`
  variant below gets the same TTFT benefit while keeping the insert.

Fix-specific checks (`scripts/fig6_fix_check.py`, fix trace):
- every preemption came from the **memory path** (41 events, 44 victims over 3 reps); 0 from the count path (none
  configured);
- **KV reuse at resume:** prefix matched at re-admission / KV length at preemption: median 0.965, min 0.31; 59.9 k
  tokens loaded from the host tier;
- smallest server-side buffer of a victim at resume: 15.0 s (no victim ran dry);
- no crash, no OOM, no lost request (16/16 in every rep; `requeue_without_admission` 32: victims put back because the
  incoming request was not admitted in the same pass, see below);
- **output consistency (greedy decoding)** against the unpreempted SGLang run of the same rep: tf_fix 24/24 victims
  and 24/24 non-victims token-identical. Over all variants, 2 of 216 compared requests differ, both `fig6-001` at
  output token 4. That is seconds before any preemption, so it is bf16 batch-composition noise, not KV restore.
  **0 of 72 victim outputs changed because of preemption / restore.**

Two findings that the formal runs must keep in view:
1. **Freed KV is not usable in the same pass.** Every memory-path retry of `add_one_req` returned NO_TOKEN
   (`mem_retry_NO_TOKEN` = 35 / 35). Under HiRadix write-through, newly inserted nodes are locked until their D2H
   backup completes, so the victim's KV becomes evictable only one or more passes later. The incoming request is
   admitted then. This costs a pass, not correctness: the I10 re-queue keeps the victims.
2. **Unbounded rotation.** Only ~6 of the 8 early requests fit in 11 k tokens, so the policy time-shares them by
   buffer. A waiting victim's buffer drains, its utility overtakes a running request's, and it preempts it, one round
   per second. Each early request was preempted 5–7 times. Some were re-preempted 0.1–0.5 s after resuming. This is
   the intended Fig. 6/7 behaviour (buffers stay ≥ 15 s), but each switch costs an evict/load of ~1.3 k tokens. It is
   the case for the hysteresis / cooldown / minimum-run variants (§6).

### 4.2 count (max-running 8) and mem (KV 16,000 tokens) caps, same job, 3 reps

| cap | metric | sglang | priority | tf (official) | tf_diag | **tf_fix** | tf_fix nomem | tf_fix noinsert |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| count | late TTFT mean / max (s) | 10.59 / 10.70 | 10.59 / 10.70 | 10.81 / 10.92 | 0.83 / 0.94 | **0.76 / 1.27** | 1.00 / 1.58 | 1.00 / 1.58 |
| count | preemptions / rep (all count path) | 0 | 0 | 0 | 8.0 | 8.7 | 9.3 | 9.3 |
| count | victims resumed in time | – | – | – | 8/8 | 8.7/8.7 | 9.3/9.3 | 9.3/9.3 |
| count | late stall (s) | 0.72 | 0.72 | 0.81 | 0.80 | **0** | 0 | 0 |
| mem | late TTFT mean (s) | 0.36 | 0.36 | 0.38 | 0.36 | 0.37 | 0.38 | 0.36 |
| mem | preemptions / rep | 0 | 0 | 0 | 0 | 2.0 (mem path) | 0 | 3.5 |

- **count:** the fix reproduces Fig. 6 on the count limit too: late TTFT 10.6 → 0.76 s, no stall, every victim
  resumed before its buffer ran out (server buffer at resume ≥ 13.1 s). Official TokenFlow does nothing (I1). The
  diagnostic `priority = -buffered_seconds` switch (tf_diag) gets close (0.83 s) on this simple case. That switch is
  not the paper's algorithm and is not presented as such: it has no safety rule, no memory path and no utility. It is
  kept only as a diagnostic.
- **mem:** with 16 k tokens the late phase fits after ordinary retraction. All systems are at 0.36–0.38 s, so this
  cap does not discriminate. The fix preempts 2 times / rep on the memory path instead of retracting.
- KV reuse at resume (count): median 0.999, min 0.96; with no insert 0.88.
- Output consistency: all count victims identical (26 / 26 for tf_fix). In mem, one tf_fix victim (`fig6-001`) differs
  at token 4, the same bf16 noise as in every other system. One non-victim of `mem tf_fix_noinsert` rep 1 (`fig6-000`)
  differs at token 1,002. That is the run whose next rep hit the I11 abort, so stale prefix slots are a possible cause.
  It is re-checked on the corrected tree (job 1937671).

## 5. §5 memory management on the GPU timeline (Nsight Systems) — job 1937370, node wqd10naf05g8

Tool: Nsight Systems 2025.5.1 from the cluster's NVHPC 25.11 (`profilers/12.9/Nsight_Systems`); CUDA 12.4 in our env
ships no nsys. The server runs under `nsys launch` (`--trace=cuda,nvtx --cuda-graph-trace=node`). Collection covers
90 s from workload start (`burst_long`, KV 37,215, HiCache 20 GiB). Analysis: `scripts/nsys_overlap.py` on the SQLite
export, i.e. **physical** GPU intervals, not CPU submission. Profiling runs are not performance runs. Node-level graph
tracing adds launch overhead: compute is busy only 25–32 % of the window, so ratios are meaningful, absolute times
are not. Summaries: `results/r3_prof/<label>/prof2_overlap.json` (+ 100 ms timelines). Raw:
`r3_prof_20261207T163655Z.tgz`. Token counts come from the same runs' Track A traces (`d2h_write`, `gpu_evict_*`).

| label | tree / switch | KV-copy kernels (`hicache_transfer_all_layer`) | copy busy (s / 90 s) | overlap of copies with compute | tokens written to host | evicted (backed up) |
|---|---|---:|---:|---:|---:|---:|
| t2_full | Track B ablation tree, full TokenFlow | 86 | 0.197 | **98.9 %** | 41,611 | 7,818 |
| t2_writeback | + `SGLANG_REPRO_WRITE_BACK` ("w/o write-through") | 13 | 0.030 | 69.6 % | 9,662 | 9,662 |
| t2_serialio | + `SGLANG_REPRO_SERIAL_KV_IO` ("w/o overlap") | 88 | 0.202 | **98.9 %** | 41,611 | 8,332 |
| tf_sync_wt | official, SyncCache, write-through (default) | 100 | 0.249 | 99.0 % | 41,061 | 8,858 |
| tf_sync_wb | official, SyncCache, `--hicache-write-policy write_back` | 100 | 0.248 | 98.8 % | 41,061 | 8,858 |
| tffix_tight | Fixed TokenFlow, memtight (old tree, crashed at 13 s) | 32 | 0.061 | 99.7 % | 13,793 | 6,286 (1 load: 1,156) |

Findings:
1. **The KV copy path is a kernel, not a memcpy.** With the default io backend (`kernel`), host↔device KV moves are
   `hicache_transfer_all_layer` kernels on a dedicated stream. The CUDA memcpys in the trace are metadata only (~1 MB
   per window). Effective copy rate is ~385 tokens × 128 KiB ≈ 50 MB per kernel in ≈ 2.3 ms, so **≈ 22 GB/s**
   (PCIe 4.0 x16).
2. **Compute–I/O overlap is physical.** 98.9–99.7 % of copy time coincides with compute kernels on another stream. The
   copy engine path and the SMs really run concurrently, not just "submitted asynchronously".
3. **Write-through vs write-back:** write-through copies ~4.3× more KV to host (41.6 k vs 9.7 k tokens) than is ever
   evicted. Write-back copies exactly what is evicted (26 writes = 26 backed-up evictions). Both cost < 0.3 % of the
   window and are almost fully hidden, which is why the Table 2 "w/o write-through" ablation shows no throughput
   effect at this scale.
4. **Table 2 "w/o overlap" switch is not what it says.** `SGLANG_REPRO_SERIAL_KV_IO` leaves the copies concurrent
   with compute (98.9 %, same as full) and moves the same volume, so that ablation never removed the overlap. The
   upstream `--hicache-write-policy write_back` is a **no-op under SyncCache** (identical 41,061 tokens and 100
   kernels), consistent with SyncCache forcing write-through.
5. **Load–evict overlap could not be observed:** these windows contain no host→device loads (KV pressure is relieved
   by evicting backed-up prefixes, and no request resumed from host inside the window). The resume path (H2D) appears
   only with preemption: re-profiling Fixed TokenFlow on memtight with the corrected tree is pending.
6. **Write-through delays eviction.** HiRadix locks a node from `write_backup` until `writing_check` sees its finish
   event (`hiradix_cache.py:641-644, 704-712`). Freshly written KV is therefore not evictable in the same pass. §4.1
   finding 1 is this effect.

## 6. Innovation variants — calibration (memtight Fig. 6 harness), then frozen

Calibration job 1937429 (node wqd10naf13g7, tree `tffix_7112d0480`), memtight, 3 reps per variant, all 16/16. The
calibration workload (Fig. 6 harness) is separate from the formal evaluation workloads (Table 1, BurstGPT).

| variant (switch) | preemptions / rep | victims / rep | host→GPU tokens / rep | late TTFT mean / max (s) | early / late stall (s) | requests stalled | makespan (s) | min victim buffer at resume (s) |
|---|---:|---:|---:|---|---|---:|---:|---:|
| tf_fix (reference) | 14.0 | 16.7 | 22.9 k | 1.40 / 3.20 | 0.74 / 0.06 | 0.33 | 31.2 | 15.2 |
| hysteresis 0.5 (`_HYST`) | **4.7** | 6.7 | **7.0 k** | 1.41 / 3.20 | 1.00 / 0.05 | 0.67 | 30.4 | 12.9 |
| hysteresis 1.0 | 4.7 | 6.7 | 7.0 k | 1.40 / 3.19 | 1.00 / 0.05 | 0.67 | 30.4 | 13.0 |
| cost-aware κ = 50 / s (`_COST_AWARE`) | 4.3 | 6.3 | 7.0 k | 1.41 / 3.19 | 0.75 / 0.05 | 0.33 | 30.3 | 12.9 |
| cooldown 5 s (`_COOLDOWN_S`) | 12.0 | 14.0 | 19.1 k | 1.41 / 3.20 | 0.74 / 0.05 | 0.33 | 30.4 | 15.3 |
| minimum run 3 s (`_MIN_RUN_S`) | 13.3 | 15.7 | 21.8 k | 1.41 / 3.19 | 0.48 / 0.06 | 0 | 30.5 | 15.3 |
| combined (hyst 0.5, aging 0.2/s cap 3, cooldown 5, κ 50) | 11.0 | 16.3 | 17.1 k | 1.40 / 3.19 | 1.00 / 0.05 | 0.67 | 31.0 | **3.9** |
| sync-evict (`_SYNC_EVICT`) | 14.3 | 17.0 | 20.1 k | **0.49 / 1.17** | 0.98 / 0.27 | 0.67 | 32.5 | 13.0 |

Reading:
- **Hysteresis and the cost-aware margin remove ~2/3 of all preemptions and ~70 % of the reload traffic at unchanged
  late TTFT.** They suppress the rotation among early requests (small utility gains) but not the admission of new,
  urgent requests (gain ≈ 1 + γ). 0.5 and 1.0 behave identically because the gains are bimodal. The cost is a slightly
  higher early-request stall (0.74 → 1.00 s, summed over 8 requests) and a smaller safety margin at resume (≥ 12.9 s).
- Cooldown and minimum run time act only on recently resumed requests: −5 … −14 % preemptions. Minimum run time gives
  the lowest early stall.
- **The combined variant is worse than its parts.** Aging raises preempted waiting requests and re-creates rotation
  (11 preemptions, 16.3 victims), and one victim resumed with only 3.9 s of buffer. With fewer preemptions alone it
  would have looked successful; we therefore do not carry it forward.
- **Sync-evict is the only variant that changes late TTFT** (−65 %): the freed KV becomes usable in the same pass
  (§4.1 finding 1). It costs ~1.3 s of makespan (CPU waits for copy events) and slightly more early stall.

**Frozen for the formal evaluation (no further tuning):** `h05` (hysteresis 0.5), `sync` (sync-evict), and `hs`
(both), each against `tf_fix` on the same node.

## 7. 20-minute BurstGPT replay (official trees) — job 1937251, node wqd10naf05g8, commit `f0990dc1f`

Workload `burst_winB_20m`: BurstGPT window B (start 1,973,400 s, 1,200 s, original timing, no compression),
2,658 requests, fixture SHA256 `33f8661c…`, 1 rep per system, all four systems on the same node, no foreign GPU
processes (clean = 1). Analyzer `scripts/burstgpt_analyze.py`; tables and timelines in `results/r3_burst20/`.

| system | eff. tput (tok/s) | vs chunked | raw tput | TTFT mean / P50 / P99 (s) | rebuffer mean (s) | req. with ≥100 ms stall | decode retractions | proactive preemptions | failed |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| sglang_chunked | 256.2 | — | 739.1 | 2.66 / 0.98 / 15.6 | 0.46 | 1,499 | 46 | 0 | 4 |
| sglang_priority | 255.8 | −0.2 % | 740.7 | 2.68 / 0.97 / 15.0 | 0.48 | 1,537 | 50 | 0 | 0 |
| tokenflow (official) | 269.2 | **+5.1 %** | 740.1 | 2.99 / 1.10 / 16.0 | 0.55 | 1,574 | 49 | **0** | 2 |
| andes2 | 283.1 | **+10.5 %** | 740.6 | 1.93 / 0.91 / **23.9** | 0.70 | 1,605 | 57 | 114 | 0 |

Failed requests are client-side `ServerDisconnectedError` (4 and 2 of 2,658), not server errors. They are excluded from
the metrics.

Reading:
- **Over 20 minutes, official TokenFlow still has a small effective-throughput gain (+5.1 %) but no TTFT gain.** Mean
  TTFT is 12 % worse than chunked SGLang and P99 is about the same. Raw throughput is identical for all systems
  (≈ 740 tok/s), so the load is not saturating on average. The gains come only from bursts.
- **Official TokenFlow performs zero proactive preemptions** over 2,658 requests. Every requeue is an ordinary decode
  retraction (49, the same as SGLang's 46–50). This repeats the finding of the 180 s windows (`results/hpc_burst/
  analysis_samenode`): the official `paper_v1` path re-orders admission but never preempts (issues I1–I3,
  `tf_fix_design.md`). The +5 % is a priority-ordering effect, not the paper's preemption mechanism.
- Andes preempts 114 times (171 requeues on 134 requests) and gets the highest effective throughput. It pays for that
  with the worst tail (TTFT P99 23.9 s, +54 %) and the most stalled requests. This is the trade-off the paper's QoS
  metric (Eq. 1–2) is meant to expose: see §2 for how the λ/μ weights change the ranking.
- Compared with the 180 s window B (`hpc_burst`, +16 % for TokenFlow), the 20-minute gain is a third of that. The
  short window is dominated by one large burst. The long one contains long quiet periods where all systems are equal.
- Fixed TokenFlow on the same BurstGPT windows (180 s A/B, mixed rates) runs in job 1937483 (§8, pending).

## 8. §7.6 scheduling overhead — job 1937432 (node wqd10naf05g7, fix tree `tffix_7112d0480` for all systems)

All three systems run from the fix tree (blob-identical to the official tree except the three env-gated files), with
per-function timers (`oh`) and without (`plain`), on burst_short and poisson4, 1 rep. Analyzer
`scripts/overhead_analyze.py`; `results/r3_overhead/`.

| system | busy scheduling iterations | get_next_batch, busy (µs) | prefill admission (µs) | policy per busy iteration (µs) | model step (ms) | policy / model step |
|---|---:|---:|---:|---:|---:|---:|
| SGLang chunked | 10,120 | 271 | 1,428 | 0.07 (priority calc) | 18.9 | ≈ 0 |
| official TokenFlow (`paper_v1` + tracker) | 9,143 | 599 | 2,707 | **1,491** | 22.2 | **6.7 %** |
| Fixed TokenFlow (refresh + preempt) | 9,365 | 1,187 | 3,364 | **456** | 20.5 | **2.2 %** |

Instrumentation cost: end-to-end duration with timers vs without differs by ≤ 5 % (official TokenFlow, poisson4:
196.5 vs 192.6 s; others ≤ 1 %). The wrapper itself costs 0.35 µs per call (≈ 8 s over 24 M calls in the server's
whole lifetime, mostly idle polls).

Reading: the paper reports its scheduling overhead as small. On the 4090 it is measurable but not dominant. The
official policy costs 1.5 ms per busy iteration (6.7 % of a model step), mostly `paper_v1_policy`'s candidate search.
The fix costs 0.46 ms (2.2 %), and its admission path is slower (3.4 ms vs 1.4 ms for SGLang) because it computes
utilities for every live request. The same runs (pre-I11 tree) also gave the first end-to-end comparison:
burst_short effective throughput 598 (fix) vs 340 (official) vs 267 (SGLang chunked) tok/s, mean TTFT 4.5 vs 13.2 vs
15.0 s; poisson4 719 vs 421 vs 429 tok/s. Formal numbers with 3 reps on the corrected tree: job 1937670 (`r3_p1b`).
