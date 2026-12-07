# Round 3 results (Track A, RTX 4090 24 GB, Llama-3-8B-Instruct BF16)

Every number states its job, node and code tree. Raw archives: `D:\2026fall\os\paper\data_raw_track_a\*.tgz`
(SHA256 in `SHA256SUMS.txt`). Coverage and task list: `r3_coverage.md`. Fixed TokenFlow design: `tf_fix_design.md`.

## 1. Fig. 2 micro-benchmark (SGLang, burst size scan) — job 1937248, node wqd10nba08g4, official tree

Workload: N requests at t = 0, 512 prompt / 1024 output tokens (`burst<N>` in `configs/workloads.env`), reading speed
20 tok/s, KV pool 37,215 tokens, 3 reps. Analyzer: `scripts/fig2_analyze.py`.

Preliminary (SGLang without chunked prefill, burst 10–100; final table after the job ends):

| N | TTFT mean (s) | TTFT P99 (s) | share TTFT > 1.3 s | speed mean (tok/s) | speed P10 | unread at finish |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.41 | 0.45 | 0 % | 54.5 | 54.4 | 63 % |
| 20 | 0.68 | 0.92 | 0 % | 47.6 | 47.0 | 58 % |
| 30 | 3.52 | 21.4 | 13 % | 44.7 | 42.2 | 56 % |
| 40 | 7.76 | 25.3 | 36 % | 44.4 | 41.0 | 55 % |
| 60 | 15.0 | 30.5 | 59 % | 39.8 | 35.6 | 50 % |
| 80 | 23.2 | 53.4 | 70 % | 39.4 | 34.8 | 49 % |
| 100 | 31.7 | 76.2 | 77 % | 38.6 | 33.0 | 48 % |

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

## 4. Fixed TokenFlow on the Fig. 6 harness — job 1937411 (tree `tffix_ac892eaf5`)

### 4.1 memtight (KV 11,000 tokens: the late phase arrives while the GPU is full), 3 reps — preliminary

Same-node baselines from this job are still running. The comparison column below is round 2 (lab GPU1, shared, x4),
so only the size of the effect is meaningful, not the absolute times.

| metric | **tf_fix** (v2) | official tf (r2) | priority (r2) | sglang (r2) |
|---|---:|---:|---:|---:|
| requests ok | 16/16 ×3 | 16/16 | 16/16 | 16/16 |
| late TTFT mean / max (s) | **1.42 / 3.20** | 10.4 / 14.0 | 9.9 / 13.3 | 13.1 / 13.3 |
| late-request stall (s, sum) | **0.12** | 12.6 | 14.1 | 2.0 |
| early-request stall (s, sum) | 0.78 | 0.65 | 0.55 | 0.92 |
| requests that stalled | 0.33 | 3.3 | 6.0 | 0 |
| makespan (s) | 31.2 | 34.4 | 33.5 | 48.1 |
| buffer-aware preemptions / rep | 13.7 (memory path) | 0 | 0 | 0 |
| victims resumed before their buffer ran out | 15.7 / 16 | 2 / 4 (retractions) | 2 / 4 | 1 / 1 |

Fix-specific checks (`scripts/fig6_fix_check.py`, fix trace):
- every preemption came from the **memory path** (41 events, 44 victims over 3 reps); 0 from the count path (none
  configured);
- **KV reuse at resume:** prefix matched at re-admission / KV length at preemption: median 0.965, min 0.31; 59.9 k
  tokens loaded from the host tier;
- smallest server-side buffer of a victim at resume: 15.0 s (no victim ran dry);
- no crash, no OOM, no lost request (16/16 in every rep; `requeue_without_admission` 32: victims put back because the
  incoming request was not admitted in the same pass, see below).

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
