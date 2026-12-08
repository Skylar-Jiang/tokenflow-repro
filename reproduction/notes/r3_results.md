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
4. **[Corrected in §17.2: the switch serialises loads against evictions and was simply never exercised, because these windows have no loads.]** **Table 2 "w/o overlap" switch is not what it says.** `SGLANG_REPRO_SERIAL_KV_IO` leaves the copies concurrent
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

## 9. Table 1 (formal P1) — fixed TokenFlow vs SGLang chunked, and official TokenFlow

Effective throughput (§7.1.3 weights) and TTFT, mean of 3 reps. Fix rows: job 1937714 (`r3_p1b2`, node wqd10naf05g7,
tree `tffix_75c994771`, **pre-I12**). Official rows: job 1937431 (node wqd10nba06g1, official tree). The chunked
baseline agrees across the two nodes (241.6 vs 241.5 tok/s on burst_long), so the columns are comparable.
Tables: `results/r3_table1/p1b2_summary.md`, `p1_official_summary.md`.

| workload | chunked eff | official TF | tf_fix | tf_fix + hyst 0.5 | TTFT chunked → tf_fix |
|---|---|---|---|---|---|
| burst_long | 241 | 266 (+10 %) | 611 (+153 %) | 614 (+154 %) | 79.5 → 18.3 s (−77 %) |
| burst_short | 267 | 342 (+28 %) | 638 (+139 %) | 587 (+120 %) | 14.9 → 4.5 s (−70 %) |
| poisson2 | 404 | 432 (+7 %) | 703 (+74 %) | 675 (+67 %) | 22.7 → 15.5 s (−32 %) |
| poisson4 | 432 | 433 (+1 %) | 732 (+69 %) | 706 (+63 %) | 41.3 → 29.1 s (−30 %) |

What the effective-throughput gain costs:
- The fix raises total rebuffering a lot: 9,210 vs 1,840 s on burst_long, 7,160 vs 1,930 s on poisson4.
- Requests with at least one stall > 100 ms rise 2–5× (poisson4: 195 vs 46).
- The fix serves many more requests at once, each with a smaller buffer (Fig. 23 below). Effective throughput counts
  a token as fully useful only while the buffer is small, so it rewards this.
- So the headline gain is real under the paper's metric, but the QoS view (Eq. 1–2) is more mixed; see §10.
- The hysteresis variant (h05) is within noise of tf_fix on every workload. We do not claim it helps on Table 1.
- Official TokenFlow's TTFT is *worse* than chunked on Poisson (+15 %, +17 %), as in round 2.

The tf_fix_sync and tf_fix_hs rows of job 1937714 are **invalid** (duplicate-admission crash, I12) and are left out.
They are rerun on the I12 tree in job 1939788 (`r3_p1c`), together with a same-node tf_fix reference.

## 10. QoS (Eq. 1–2) on Table 1 — `results/r3_qos/table1_r3`

At the default weights:
- burst_short: fix 454 vs chunked −2.
- poisson2: fix 52 vs chunked −197.
- burst_long: fix −228 vs chunked −385 (h05 −210).
- poisson4: about equal.

Across the weight grid, the share of grid points where each system is best:
- burst_long: chunked best at 52 % of points.
- poisson4: official TokenFlow best at 69 %.

So the fix's QoS advantage depends on the stall weight. It is not a uniform win, and we report it that way.

## 11. Parameter sensitivity (Fig. 22) — job `r3_sens2`, node wqd10nba08g4, 2 reps, reference tf_fix

`results/r3_sens/sens2_summary.md`.

| knob | burst_short eff / TTFT vs default | burst_long eff / TTFT vs default |
|---|---|---|
| μ (consumption-ratio weight) 0.5 | −2 % / +5 % | +0 % / +3 % |
| μ 2 | +2 % / +2 % | +1 % / +5 % |
| μ 4 | −5 % / +19 % | −4 % / +27 % |
| Δt (scheduling horizon) 0.25 s | **+60 %** / −45 % | −3 % / −56 % (rebuffer +29 %) |
| Δt 4 s | **−40 %** / +156 % | **−42 %** / +264 % |

Δt dominates, as in the paper's Fig. 22. μ matters little between 0.5 and 2.
These are calibration runs. The formal runs keep the defaults (μ = 1, Δt = 1 s); we did not retune for Table 1.

## 12. Output rates (Fig. 18 axis) — job `r3_rates2`, burst_short, 3 reps

| rate | chunked eff | tf_fix eff | TTFT change |
|---|---|---|---|
| 20 tok/s (Table 1) | 267 | 638 (+139 %) | −70 % |
| 25 tok/s | 344 | 766 (+122 %) | −58 % |
| 30 tok/s | 490 | 1,042 (+112 %) | −61 % |

The relative gain shrinks slowly as the consumption rate rises (buffers fill more slowly), but it stays above 2×.

## 13. Mixed consumption rates (Fig. 19) — `r3_innov_burst`, burst_short, half the requests at 15 tok/s, half at 20

`results/r3_innov_burst/mixed_summary.md` (`r3_table.py --by-rate`). Node wqd10naf05g3, 2 reps, **pre-I12** tree.

| system | eff total | eff @15 | eff @20 | TTFT @15 / @20 | rebuffer total |
|---|---|---|---|---|---|
| chunked | 251 | 77 | 175 | 14.1 / 15.4 s | 26 s |
| tf_fix | 495 (+97 %) | 170 (+122 %) | 324 (+86 %) | 5.1 / 4.5 s | 178 s |
| tf_fix_hyst | 502 (+100 %) | 171 | 330 | 5.1 / 4.5 s | 174 s |
| tf_fix_sync | 662 (+163 %, sd 75) | 233 | 428 | 3.0 / 2.7 s | 123 s |

- Both rate classes gain, and the slower class gains more. That is the expected sign: slow readers build buffer
  faster, so they are the natural victims, and the freed slots go to waiting requests.
- tf_fix_sync is the best variant here but noisy, and it is a pre-I12 run. The rerun (job 1939791) decides it.
- tf_fix_hs: rep 0 crashed (all 60 requests failed, I12) and rep 1 never ran. No result.

## 14. BurstGPT 180 s windows — official (`r3_burstfix`, 3 reps) and fix variants (`r3_innov_burst`, 2 reps)

| window | system | eff tok/s | TTFT mean | TTFT P99 |
|---|---|---|---|---|
| A (bursty) | chunked | 151–155 | 8.2–8.7 s | 33–35 s |
| A | official TokenFlow | 173 (+14.5 %) | 3.9 s | 28.7 s |
| A | tf_fix | 166 (+7 %) | 0.61 s | 1.31 s |
| A | tf_fix_hyst | 183 (+18 %) | 0.59 s | 1.59 s |
| A | tf_fix_hs (pre-I12, runs that finished) | 181 (+17 %) | 0.58 s | 1.51 s |
| B (heavier) | chunked | 296–297 | 3.3 s | 14.7 s |
| B | official TokenFlow | 302 (+1.7 %) | 3.6 s | 15.0 s |
| B | tf_fix | 365 (+23.5 %) | 1.73 s | 7.16 s |
| B | tf_fix_hyst | 364 | 1.66 s | 6.76 s |

- The fix cuts P99 TTFT by 25× on window A and 2× on window B.
- Hysteresis helps on window A (+10 % over tf_fix, 2 reps each, sd ≤ 2) but not on window B or on Table 1.
  This is the one workload where an innovation separates from the fix, and it needs the I12 rerun to confirm.
- Stalled requests rise with the fix (window A 36 vs 25; window B 239 vs 201), in line with §9.

## 15. Validity of pre-I12 data (duplicate admission, see `tf_fix_design.md` §7)

- Doubled KV growth (75–102 tok/s against ~40) shows up only in servers that crashed, right before the crash.
- Servers that did not crash have `mem_retry_OTHER = 0` and no duplicate admission.
- Needless preemptions in those servers stay below ~10 % of victims (e.g. sens2 tf_fix: 756 victims, 675 re-queued
  without admission).
- Therefore the uncrashed tf_fix and hyst runs above are kept, labelled pre-I12. Crashed variants are invalid.
- Reruns on tree `tffix_a6891546a` (jobs 1939788, 1939791, 1939793, 1939795) include same-node tf_fix to check
  whether I12 changes plain tf_fix.

## 16. I12 reruns (tree `tffix_a6891546a`) — jobs 1939788, 1939791, 1939793, 1939795 (2026-12-08, 5.5 GPU-h)

No duplicate-admission crash in any run. The one crash is the write-back ablation on burst_long (below), which is a
different, official-code failure.

### 16.1 Table 1 with the I12 fix — job 1939788 (`r3_p1c`), node wqd10naf05g7, 3 reps

Same node as the pre-I12 job 1937714, so the chunked baseline from that job is the reference.
`results/r3_table1/p1c_summary.md`.

| workload | chunked | tf_fix pre-I12 | tf_fix I12 | tf_fix_sync | tf_fix_hs (hyst + sync) | TTFT tf_fix → sync |
|---|---|---|---|---|---|---|
| burst_long | 241 | 611 | 619 | 637 (+164 %) | 636 | 15.1 → 9.7 s |
| burst_short | 267 | 638 | 581 (sd 25) | 853 (+220 %) | 861 | 4.7 → 3.5 s |
| poisson2 | 404 | 703 | 696 | 914 (+126 %) | 916 | 14.6 → 8.5 s |
| poisson4 | 432 | 732 | 711 | 1,010 (+134 %) | 1,043 | 29.5 → 10.0 s |

- **I12 does not change plain tf_fix.** Same node, within −3 % to +1 %, except burst_short −9 %, where the new run has
  sd 25. The pre-I12 tf_fix and h05 results in §9 stand.
- **Sync-evict (`SGLANG_TF_FIX_SYNC_EVICT=1`) is a real improvement on three of four workloads.** Effective throughput
  over tf_fix: burst_long **+2.9 %** (637 vs 619), burst_short +46.8 %, poisson2 +31.2 %, poisson4 +42.0 %. TTFT:
  −35 %, −26 %, −42 %, −66 %. On burst_long (all requests at t = 0, long outputs) the gain is mostly TTFT, not
  throughput. (Corrected 2026-12-08: an earlier version of this note said "+30–47 % on all four".)
- Hysteresis adds nothing on top of sync-evict (hs ≈ sync on all four), as in §9.
- Cost: total rebuffering rises again (poisson4 11,900 s vs 6,600 s for tf_fix). The number of stalled requests is
  unchanged.

Why sync-evict works (fix-trace counters, one server per system, all 12 runs):

| system | memory-path preemptions | retry admitted | retry NO_TOKEN | victims re-queued without admission |
|---|---|---|---|---|
| tf_fix | 1,843 | 40 (2 %) | 1,803 | 2,432 of 2,569 (95 %) |
| tf_fix_sync | 4,393 | 2,706 (62 %) | 1,568 | 0 of 6,667 |
| tf_fix_hs | 4,383 | 2,758 (63 %) | 1,513 | 2 of 6,726 |

- Without sync-evict, the KV that a victim frees is still pinned by a pending HiCache write-through copy. The retry
  then sees no free tokens, and 95 % of victims are put back without anyone being admitted.
- Plain tf_fix's memory-path preemption is therefore almost entirely wasted work. Its gain over chunked comes from
  utility ordering, buffer-ordered retraction and admission, not from memory-path preemption.
- Waiting for the copies costs 2.2–3.0 ms per memory-path preemption (sync 4,393 calls, 13.2 s in total over 12 runs) and makes the freed KV usable at once.
- This also explains why the write-back ablation is fast (below): write-back has no write-through copies to wait for.
- `mem_retry_OTHER` is 112–119 with sync-evict. These are other budget states (e.g. the chunk cap), not duplicate
  admissions: I12's guard counter `preempt_skip_admitted` handles those, and no server crashed.

### 16.2 Table 2 ablation on the fix — job 1939793 (`r3_t2fix3`), node wqd10nae09g4, 3 reps, reference tf_fix

| workload | tf_fix | w/o offload | write-back |
|---|---|---|---|
| burst_long | 613 | 321 (−48 %, TTFT +354 %) | **crashed** (see below) |
| burst_short | 609 | 336 (−45 %, TTFT +185 %) | 925 (+52 %, TTFT −25 %) |

- Offload is essential. Without a host tier, preempted KV must be recomputed and the fix loses about half its
  throughput, as in the paper's Table 2.
- Write-back crashed on burst_long rep 0 (`AssertionError: parent does not have child key, 315` in
  `HiRadixCache.evict_host`); reps 1–2 could not start.
  - Call path: `load_back → evict → write_backup(write_back=True) → evict_host`.
  - All of these are in the official TokenFlow `hiradix_cache.py`, which the fix does not modify.
  - Cause: a host leaf in `evictable_host_leaves` is no longer a child of its parent. Host eviction runs nested
    inside device eviction, and the set goes stale.
  - It appears only with `--hicache-write-policy write_back`, which no main-result system uses (all use the
    write-through default, `SGLANG_ENABLE_SYNC_CACHE=1`).
  - Not fixed: it is an upstream cache bug outside the scheduler fix. The write-back row is reported for burst_short
    only.

### 16.3 Fig. 6 v4 — job 1939795 (`r3_fig6_v4`), node wqd10nba07g5, 3 reps; all 36 runs finished, 16/16 requests each

`results/r3_fig6_v4/fig6_summary.md`. Late-phase TTFT on memtight is the key number (the late requests arrive while the
GPU is full):

| system | late TTFT mean / max | late stall (s) | preemptions | H2D tokens |
|---|---|---|---|---|
| sglang | 10.31 / 10.56 s | 1.81 | 0 | 0 |
| tf_fix | 1.41 / 3.20 s | 0.06 | 11.7 | 18,000 |
| tf_fix_noinsert (I6 off) | 0.42 / 0.91 s | 0.45 | 18.3 | 24,400 |
| tf_fix_nooff | 8.84 / 10.66 s | 1.57 | 1.0 | 0 |
| tf_fix_sync | 0.43 / 0.93 s | 0.45 | 15.3 | 22,500 |
| tf_fix_wb | 0.50 / 1.18 s | 0.22 | 22.0 | 37,400 |

- The fix reproduces the Fig. 6 mechanism: the late phase is admitted within about 1 s instead of waiting ~10 s.
- With no host tier (nooff), the fix cannot make room and behaves like SGLang.
- I6 (inserting preempted KV into the cache) does not help here: noinsert has lower late TTFT than tf_fix. A plausible
  explanation is that inserted nodes carry pending write-through copies, the same blocking that sync-evict removes.
  We report I6 as not shown to help on memtight.
- On the mem cap (KV 16,000) every system behaves the same (late TTFT 0.31–0.33 s): that cap does not create the
  conflict.

### 16.4 BurstGPT and mixed rates with the I12 fix — job 1939791 (`r3_innov_burst2`), node wqd10nba08g6, 2 reps

`results/r3_innov_burst/innov2_mixed_summary.md`. This job did not run chunked on the same node, so absolute numbers are
compared only among the fix variants.

| workload | tf_fix | tf_fix_sync | tf_fix_hs |
|---|---|---|---|
| BurstGPT window A | 170 | 167 (−2 %) | 184 (+8 %) |
| BurstGPT window B | 450 | 457 (+2 %) | 453 (+1 %), TTFT 2.08 → 1.23 s |
| mixed 15/20 tok/s | 478 | 672 (+41 %) | 697 (+46 %) |
| mixed, 15 tok/s class | 163 | 239 | 248 |
| mixed, 20 tok/s class | 315 | 432 | 449 |

- Window A: hs is again best (+8 %; the pre-I12 run gave hyst +10 %). Sync-evict alone does not help, so on this light
  trace the hysteresis part is what helps.
- Window B: tf_fix is 450 tok/s here but was 365 in the pre-I12 job on node wqd10naf05g3. Table 1 shows I12 does not
  change tf_fix, so node variance is the likely cause. Without a same-node chunked run this window's gain over
  chunked is not re-measured; the §14 value (+23.5 %) stands.
- Mixed rates: sync-evict's gain (+41 %) holds in both rate classes, and the slower class still gains more.

### 16.5 Updated conclusions on the innovations

| innovation | verdict | evidence |
|---|---|---|
| Sync-evict | **effective on 3 of 4 Table 1 workloads**: +31 to +47 % eff. throughput (burst_long only +2.9 %), +41 % mixed rates, TTFT −26 to −66 %; more total rebuffering | §16.1, counters show it turns wasted preemptions into admissions |
| Hysteresis | effective only on light bursty traffic (BurstGPT window A +8–10 %); no effect elsewhere | §9, §14, §16.4 |
| Write-back instead of write-through | fast where it runs (+52 % burst_short) but crashes on burst_long in official cache code | §16.2 |

## 18. Fig. 18 and Fig. 23 timelines (token count versus time) — offline, rep 0 of existing runs

`scripts/fig23_timeline.py` → `results/r3_fig23/`. Each figure has one column per system and three rows:
- client buffer per request over time, with the fix's preemptions marked;
- requests decoding vs waiting or paused (a gap ≥ 1 s between tokens counts as paused);
- generated tokens per request, plus all generated vs all consumed tokens.

Run sources:
- chunked: `r3_p1b2`, node wqd10naf05g7.
- official TokenFlow: `r3_p1`, node wqd10nba06g1.
- fix (I12) and fix + sync: `r3_p1c`, node wqd10naf05g7.
- μ / Δt variants: `r3_sens2`, node wqd10nba08g4, pre-I12 tree, servers that did not crash.

**Fig. 18 (mechanism), `fig23_fig18_burst_{short,long}.png`**

| burst_short | makespan | peak decoding | preemptions (victims) | victim buffer median | client buffer P95 | tokens unread when generation ends |
|---|---|---|---|---|---|---|
| SGLang-chunked | 68.2 s | 31 | 0 | – | 26.1 s | 50 % |
| official TokenFlow | 60.4 s | 34 | 0 | – | 25.1 s | 44 % |
| Fixed TokenFlow (I12) | 55.9 s | 38 | 51 (73) | 17.4 s | 17.7 s | 22 % |
| Fixed TokenFlow + sync | 56.7 s | 40 | 117 (169) | 7.4 s | 11.4 s | 14 % |

- SGLang and official TokenFlow serve the burst in two halves. The first half builds buffers of ~30 s that are never
  needed, while the second half waits 25–30 s for its first token.
- Official TokenFlow never preempts on buffer (as found in round 2).
- The fix pauses requests whose buffer is large (victim median 17 s; with sync-evict 7 s, minimum 2 s), so all 60
  requests start within a few seconds. Their token-count curves become staircases.
- burst_long shows the same pattern: buffer P95 52 s → 13 s (fix) → 5.9 s (sync), with 249 and 573 preemptions.
- Price: the same mechanism that removes the useless buffer also lets some buffers run dry. Total stall time is
  27 s (chunked) vs 227 s (fix) on burst_short, and 1,844 s vs 9,245 s on burst_long.
- **Fig. 18 is now complete for the fix.** (The round-2 Fig. 18 covered the official code only.)

**Fig. 23 (conservativeness μ), `fig23_cons_*.png`.** μ = 0.5, 1, 2, 4 give almost the same timelines:
- burst_short: 49–55 preemptions, victim buffer median 15–17 s, makespan 55.5–56.6 s.
- burst_long: 244–251 preemptions.
- μ = 4 preempts a little less and slightly later (victim median 15.8 vs 14.5 s on burst_long).
- This matches the throughput result (§11): μ is a weak knob in the fix.

**Fig. 22 (Δt), `fig23_dt_*.png`.** Δt changes the behaviour a lot:

| Δt | burst_short preemptions / victim buffer median | burst_long preemptions / victim buffer median |
|---|---|---|
| 0.25 s | 209 / 6.5 s | 1,075 / 3.5 s |
| 1 s | 55 / 15.1 s | 249 / 14.5 s |
| 4 s | 11 / 19.0 s | 59 / 38.0 s |

- A short Δt keeps every buffer small (P95 3.4 s on burst_long) at the cost of more stalling (11,900 s).
- A long Δt lets buffers grow to 36 s and behaves more like SGLang.

## 19. QoS (Eq. 1–2) on the I12 Table 1 set — `results/r3_qos/table1_i12`

Inputs (finished runs only, `qos_eq12.py` now skips runs without a DONE marker):
- chunked and h05 from `r3_p1b2` (node wqd10naf05g7);
- tf_fix, sync and hs from `r3_p1c` (I12, same node);
- official TokenFlow from `r3_p1` (node wqd10nba06g1; its own chunked agreed within 0.1 %).

Defaults are τ = 10 %/20 % of L, λ = μ = r (one second of TTFT or of stall costs the tokens read in a second).

| workload | chunked | official TF | tf_fix | sync | hs |
|---|---|---|---|---|---|
| burst_long | −386 | −349 | −212 | **−187** | −190 |
| burst_short | −2 | 58 | 392 | 729 | **746** |
| poisson2 | −195 | −213 | 74 | 211 | **242** |
| poisson4 | −683 | −685 | −707 | −516 | **−461** |

The trade-off between effective throughput, TTFT and rebuffering depends on the stall weight μ
(`qos_vs_mu.csv`, λ = r):

| workload | μ = 0 | μ = r | μ = 5r | μ = 20r |
|---|---|---|---|---|
| burst_long (chunked / tf_fix / sync) | −245 / 523 / 578 | −386 / −212 / −187 | −949 / −3,152 / −3,245 | −3,062 / −14,178 / −14,713 |
| burst_short | 5 / 481 / 781 | −2 / 392 / 729 | −34 / 35 / **520** | −152 / −1,306 / −262 |
| poisson2 | −93 / 371 / 729 | −195 / 74 / 211 | −604 / −1,115 / −1,862 | −2,138 / −5,573 / −9,635 |
| poisson4 | −472 / 41 / 791 | −683 / −707 / −516 | −1,527 / −3,699 / −5,744 | −4,691 / −14,919 / −25,351 |

Raising the TTFT weight λ (`qos_vs_lambda.csv`, μ = r) has the opposite effect. At λ = 5r the fix and sync lead
everywhere, e.g. poisson4 −3,388 / −1,390 vs chunked −4,299.

Conclusion:
- Fixed TokenFlow (and sync-evict even more) trades rebuffering for TTFT and effective throughput.
- It wins when a second of stall costs about one second of reading or less, or when TTFT matters a lot.
- It loses when stalls weigh ≥ 5× the reading rate. The exception is burst_short with sync-evict, which still leads at
  μ = 5r.
- Share of the 48 grid points where each system is best: hs 79 % on burst_short and 35 % on poisson2; official
  TokenFlow 40 % on poisson2 and 56 % on poisson4; chunked 50 % on burst_long.
- We therefore do **not** claim a uniform QoS win. The paper does not give λ and μ, so this is the honest statement.

## 17. Load–evict overlap (§5) on the physical GPU timeline, and a working "w/o overlap" switch

### 17.1 Job 1937699 (`r3_prof/tffix2_*`, node wqd10naf05g8, Fixed TokenFlow, pre-I12 tree `tffix_75c994771`, Fig. 6 memtight harness, 2 runs, 4.7 min)

These are the first profiles with KV moving in both directions: preempted requests resume from host. The analysis
(`scripts/nsys_overlap.py`) uses CUPTI GPU timestamps, i.e. when the kernels actually ran, not when the CPU submitted
them. With the default `kernel` io backend the KV copies are kernels, so the field `load_evict_overlap_s` (memcpy
H2D ∩ D2H) is 0 by construction: the memcpys are metadata only. The relevant quantity is the overlap of the two
copy-kernel streams.

| profile | window | stream 29: `hicache_transfer_all_layer` (device→host write-through / write-back) | stream 33: `hicache_transfer_per_layer` (host→device load on resume, 32 layers each) | **H2D ∩ D2H on the GPU** | copy ∩ compute |
|---|---|---|---|---|---|
| tffix2_tight (tf_fix) | 37.3 s | 92 kernels, 297 ms | 512 kernels (16 loads), 164 ms | **8.9 ms** (5.4 % of load time) | 99.6 % / 88.7 % |
| tffix2_sync_tight (tf_fix_sync) | 29.9 s | 108 kernels, 135 ms | 736 kernels (23 loads), 239 ms | **11.8 ms** (4.9 % of load time) | 94.1 % / 89.6 % |

- Loads and evictions really do run at the same time on the GPU (full-duplex PCIe), but only for ~5 % of load time,
  because loads and write-backs rarely coincide at this scale.
- Copies overlap compute almost completely (89–100 %).
- The paper's load–evict overlap therefore exists on the 4090, but there is little of it to remove. A "w/o overlap"
  ablation can only cost what the overlap saves: at most ~10 ms per 30 s here.

### 17.2 The existing switch

Track B's `SGLANG_REPRO_SERIAL_KV_IO` (`integration/rtx5060-full-20261203/runner/repro/full/policy_ext.py`,
`TransferTrace.start/end`) makes every KV transfer wait on a fence recorded after the previous transfer. That is the
right semantics: loads and evictions are serialised against each other, and compute overlap is kept.

§5 finding 4 said this switch "does not remove the overlap". That statement measured copy-vs-compute overlap, which
the switch is not meant to remove. The windows profiled there also had **no host→device loads at all**, because
official TokenFlow never resumes from host on these workloads. So the switch could not be exercised by the system it
was built for. The §5 statement is corrected accordingly: the switch was untested, not shown to be wrong.

### 17.3 The same switch in the fix tree (I14-ablation, `SGLANG_TF_FIX_SERIAL_KV_IO`, commit 70176e29d)

- In `cache_controller.py`, `start_loading` makes `load_stream` wait for the event of the last write, and
  `start_writing` makes `write_stream` wait for the event recorded after the last load's 32 layers.
- Off by default. Compute overlap is untouched.
- CPU test `tests/test_serial_kv_io.py` (real functions, fake device module) checks three things: with the switch off
  there are no cross-direction waits; with it on, every load after a write waits for it and every write after a load
  waits for it; and the load fence is recorded after all layers.
- GPU validation: job 1944396 (`PROF_SET=overlap`, tree `tffix_70176e29d`) profiles tf_fix, tf_fix_serialio and
  tf_fix_wb on memtight. The serialised run must show zero stream-29/33 overlap. Result in §17.4.

### 17.4 GPU validation of the switch — job 1944396 (node wqd10nba06g2, tree `tffix_70176e29d`, memtight harness, 13.6 min)

| profile | window | D2H copy kernels (stream 29) | H2D load kernels (stream 33) | **H2D ∩ D2H** | copy ∩ compute (D2H / H2D) | requests ok | crash |
|---|---|---|---|---|---|---|---|
| tffix3_tight (tf_fix) | 30.3 s | 96, 718 ms | 608 (19 loads), 205 ms | **10.5 ms** | 99.9 % / 92.9 % | 16/16 | no |
| tffix3_serial_tight (tf_fix_serialio) | 30.4 s | 97, 721 ms | 608 (19 loads), 190 ms | **0.0 ms** | 99.7 % / 92.4 % | 16/16 | no |
| tffix3_wb_tight (tf_fix_wb, I13) | 30.7 s | 57, 694 ms | 768 (24 loads), 302 ms | 41.0 ms | 66.8 % / 81.1 % | 16/16 | no |

- `SGLANG_TF_FIX_SERIAL_KV_IO=1` removes the load–evict overlap completely (10.5 → 0.0 ms of GPU time) and keeps
  copy–compute overlap unchanged. The switch has the intended semantics, so the Table 2 "w/o overlap" row (job 1944409)
  measures what it claims.
- Write-back with I13 completes the memtight run without the `evict_host` assertion. It shows four times more
  load–evict overlap than write-through, because its write-backs happen at eviction time, which is also when
  preempted requests are loaded back.

## 20. BurstGPT window B, same node — job 1944400 (`r3_winb_same`, node wqd10nba07g7, tree `tffix_70176e29d`, 3 reps, 37.2 min)

Identical fixture (`winB_p180`, original timing, 448 requests), configuration and node for all three systems.
`results/r3_winb_same/winb_summary.md`; QoS: `results/r3_qos/winb_same`.

| system | eff tok/s (sd) | vs chunked | TTFT mean / P99 | total rebuffer | requests with a stall > 100 ms | QoS (λ = μ = r) |
|---|---|---|---|---|---|---|
| SGLang-chunked | 297.7 (1.4) | – | 3.35 / 14.8 s | 173 s | 202 | 136 |
| Fixed TokenFlow | 404.3 (5.7) | **+35.8 %** | 1.87 / 7.2 s | 193 s | 253 | 304 |
| Fixed TokenFlow + sync-evict | 459.9 (4.9) | **+54.5 %** | 1.25 / 5.8 s | 225 s | 302 | 384 |

- Window B needs no cross-node caveat any more. On one node, the fix gains +35.8 % and sync-evict +54.5 %, TTFT falls
  by 44 % and 63 %, and sync-evict has the best QoS at 85 % of the 48 weight-grid points.
- **Cross-node variance is specific to the fix.** SGLang-chunked gives 295.7–297.7 tok/s on every node used
  (wqd10naf05g3, wqd10naf05g7, wqd10nba07g7). Fixed TokenFlow on window B gave 365 (wqd10naf05g3, pre-I12),
  450 (wqd10nba08g6) and 404 (here), with sd ≤ 6 within each node.
  - The fix's preemption decisions depend on timing (buffer estimates, I/O completion), so small speed differences
    between cards change the schedule.
  - Only same-node comparisons are used for claims. This is why every round-3 table names its node.
- Rebuffering is again the price: +12 % (fix) and +30 % (sync) total stall time, and more stalled requests.
- Reliability: 1 of 1,344 sync-evict requests failed with a client-side `ServerDisconnectedError` (rep 0). The server
  log has no error, the server stayed up, and reps 1–2 were clean. It is recorded as a transient client failure, not
  removed.

## 21. Table 2 ablation on Fixed TokenFlow, complete — jobs 1944409 (`r3_t2fix4`) and 1944989 (`r3_t2wb5`), both node wqd10nba06g2

Trees `tffix_70176e29d` (1944409) and `tffix_c007c77db` (1944989, adds I13(c)). Each job has its own tf_fix reference.
w/o offload comes from job 1939793 (`r3_t2fix3`, node wqd10nae09g4) against that node's tf_fix. 3 reps everywhere.
Effective throughput, with completion time (makespan, the paper's Table 2 metric) in brackets:

| variant | burst_short | vs full | burst_long | vs full |
|---|---|---|---|---|
| full (Fixed TokenFlow, write-through, overlap) | 602 tok/s (58.5 s) | – | 601 (261 s) / 616 (254 s) in 1944989 | – |
| w/o offload (no host tier) | 336 (57.2 s) vs 609 | **−44.8 %** | 321 (280 s) vs 613 | **−47.7 %**, makespan +9 % |
| w/o load–evict overlap (`SGLANG_TF_FIX_SERIAL_KV_IO`) | 590 (55.6 s) | −2.0 % (sd 23–33) | 618 (252 s) | +2.9 % |
| write-back instead of write-through (I13) | 901 (60.1 s) | **+49.6 %** | 640 (261 s) vs 616 | +4.0 %, TTFT −37 % |

Compared with the paper's Table 2 (full better than w/o offload by +92 %, than w/o write-through by +26 %, than
w/o overlap by +12 %):
- **Offload: reproduced in sign.** Removing the host tier costs 45–48 % effective throughput and 2.8–4.5× TTFT; the
  paper reports +92 %. Completion time barely changes (+9 % on burst_long), because the GPU still does the same work.
- **Load–evict overlap: no measurable effect.** The switch is verified to remove all H2D/D2H overlap (§17.4). On the
  4090 that overlap is only ~10 ms per 30 s of GPU time, so serialising it is lost in run-to-run noise. The paper's
  +12 % is not reproduced at this scale.
- **Write-through: opposite sign.** Write-back beats write-through: +49.6 % on burst_short and +4.0 % (TTFT −37 %) on
  burst_long.
  - Mechanism, from fix-trace counters: under write-through, KV that a preemption frees is still locked by a pending
    copy, so the retry admits a request only 2 % of the time (22/912, 15/746). Under write-back it does 59–62 % of
    the time (521/885, 1,057/1,710), and no victim is re-queued without an admission.
  - This is the same effect sync-evict removes (§16.1). Write-through pays off for the paper on reuse; our
    workloads have none.
- Write-back with I13(c) completed all 6 runs. The guard skipped exactly **one** detached host leaf
  (node 1231, key 2011) in the 3 burst_long reps, at the point where the official code asserts.

**Write-back crash, final status.**
- Crash evidence is preserved: job 1939793, `r3_t2fix3/burst_long__tf_fix_wb__r0/server.log`, key 315; job 1944409,
  `r3_t2fix4/_servers/tf_fix_wb__221855/server.log.gz`, key 2038.
- I13(a) (protect the nodes being loaded) and (b) (drop instead of a phantom write-back) remove one demonstrated cause.
  The CPU test reproduces it.
- A second source of stale `evictable_host_leaves` entries remains unidentified in the official `hiradix_cache.py`.
  I13(c) makes `evict_host` skip such entries without freeing host slots twice, instead of asserting.
- It is a **defensive guard, not a root-cause fix**. It fires about once per 3 burst_long runs and leaks at most that
  node's host slots.
- All three parts sit behind `SGLANG_TF_FIX_WB_SAFE` (default on only with `SGLANG_TF_FIX=1`). Tests:
  `tests/test_hiradix_wb_safe.py` (7 tests, official assertion reproduced in each case).

## 22. 20-minute BurstGPT replay, window B — job 1944399 (`r3_burst20fix`, node wqd10nba07g5, tree `tffix_70176e29d`)

Fixture `winB_20m` (BurstGPT from 1,973,400 s, 1,200 s, original timing, 2,658 requests), identical for all four
systems, one 20-minute replay each, same node. `results/r3_burst20fix/`; QoS: `results/r3_qos/burst20fix`.

| system | eff tok/s | vs chunked | TTFT mean / P99 | total rebuffer | stalled requests | buffer preemptions | max waiting | QoS (λ = μ = r) | failed requests |
|---|---|---|---|---|---|---|---|---|---|
| SGLang-chunked | 255.9 | – | 2.57 / 15.1 s | 1,181 s | 1,446 | 0 | 52 | 125 | 1 (client disconnect) |
| official TokenFlow | 300.9 | +17.6 % | 3.98 / 17.6 s | 1,449 s | 1,684 | 0 | 64 | 104 | 0 |
| Fixed TokenFlow | 307.5 | +20.2 % | 1.52 / 8.4 s | 1,296 s | 1,643 | 502 | 41 | 220 | 0 |
| Fixed TokenFlow + sync-evict | 347.5 | **+35.8 %** | 1.22 / 6.3 s | 1,624 s | 1,814 | 1,208 | 41 | **268** | 1 (client disconnect) |

- **Long-duration stability.** All four servers ran the full 20 minutes without a scheduler exception. Raw throughput
  is identical (740–741 tok/s), so every system kept up with the trace. The differences are in who gets tokens when.
- **TTFT.** The fix halves P99 TTFT (15.1 → 8.4 s; sync 6.3 s). Official TokenFlow's TTFT is *worse* than chunked
  (mean +55 %), as in every earlier official run.
- **Effective throughput.** Sync-evict +35.8 %, fix +20.2 %. Official TokenFlow +17.6 %, but the earlier 20-minute run
  on node wqd10naf05g8 gave official +5.1 %: its gain varies across runs, while chunked was 256.2 there and 255.9 here.
  One replay per system, so these are single measurements.
- **QoS.** Sync-evict is best at 71 % of the 48 weight points and the fix at 27 %. Official TokenFlow scores below
  chunked at the default weights (104 vs 125) because of its TTFT.
- **Price.** More rebuffering (+10 % fix, +38 % sync) and more stalled requests, as on every workload.
- **Failures.** 2 of 10,632 requests, one in chunked and one in sync-evict, both a client-side
  `ServerDisconnectedError` with no server-side error. They are harness transients, not caused by the fix.
