# P0 — Does the official TokenFlow perform buffer-driven proactive preemption? (Track A, 2026-12-05)

**Answer: no.** In a Fig. 6-style experiment on Llama-3-8B, the official `paper_v1` policy, its shortened-interval
and wall-clock variants, SyncCache on, and Track B's adapted "paper buffer" variant performed **0 priority
preemptions in 63 runs**. With a minimal diagnostic change of the priority value alone (priority = −buffered
seconds), the same harness produces the paper's Fig. 6 behaviour: 8 preemptions per run, victims holding ~18 s of
client buffer, all resumed after ~8.5 s **without rebuffering**, late-request TTFT 13.8 s → 0.9 s. When the binding
resource is KV memory (the paper's actual scenario), no variant preempts, the diagnostic one included, because SGLang's
admission never calls the preemption routine on the memory path. Every preemption we observed under memory pressure is
an SGLang decode-OOM retraction that ignores buffers; half of those victims rebuffered.

Function-verification runs (tracing on), not performance runs. **GPU sharing:** another tenant's process (3.2 GB,
~15–17 % GPU utilisation) was resident on GPU1 during all of these runs (logged per run in `gpu_apps_end.csv`); it
affects absolute latencies equally for all systems but not the preemption/retraction counts this report is about. Do not compare their absolute times with Stage 4.

## 1. Setup

| item | value |
| --- | --- |
| Hardware | lab server 10.137.144.34, **GPU1** RTX 4090 48 GB (PCIe Gen4 **x4**; GPU0 x16 was busy with another tenant) |
| Model | Llama-3-8B-Instruct BF16 (SHA256-verified RAM copy), `--mem-fraction-static 0.45`, TP 1 |
| KV budget | `count`: 37,215 tokens (24 GB-card budget) + `--max-running-requests 8`; `mem`: 16,000 tokens; `memtight`: 11,000 tokens |
| Code | upstream `2f2ec646a` + Track A trace/diagnostic commit `bc65ffaf3` (all hooks env-gated, off by default) |
| Track B tree | `integration/rtx5060-full-20261203/runner/repro/full/prepare_adaptation.py` applied **unmodified** to our tree (`env/build_trackb_adapted.sh`) |
| Common args | chunked prefill 2048, `--disable-piecewise-cuda-graph --cuda-graph-max-bs 24`, HiCache host pool 16 GiB, output speed 20 tok/s |
| Workload | `fig6_client.py`: 8 requests at t=0 (512 prompt / 1200 output tokens) + 8 requests at t=12 s (512 / 400); random token ids, no shared prefix, `ignore_eos`; seed 2026; **fingerprint `7b358484761908ea`** (identical in all 72 runs) |
| Protocol | fresh server per (cap, system), warmup + `flush_cache`, 3 reps, `flush_cache` between reps; `SGLANG_REPRO_TRACE_FILE` on |
| Scripts | `scripts/fig6_mechanism.sh`, `fig6_client.py`, `fig6_analyze.py`; systems in `configs/systems.env` |
| Data | `results/p0_fig6/` (summary/victims/per-request CSV, server args, workload meta, figures); raw traces `D:\2026fall\os\paper\data_raw_p0\fig6_v2.tgz` (SHA256 in `SHA256SUMS.txt`) |

Systems (official vs modified kept apart):

| label | what | official? |
| --- | --- | --- |
| `sglang` | SGLang, chunked prefill 2048 | baseline |
| `priority` | + `--enable-priority-scheduling` (no HiCache, no policy) | baseline ablation |
| `tf` | `--kv-offload-policy paper_v1 --enable-hierarchical-cache`, defaults (interval 5000) = upstream README | **official** |
| `tf_iv50` | `tf` with `--kv-offload-reschedule-interval 50` | official code, shortened interval |
| `tf_sync` | `tf` + `SGLANG_ENABLE_SYNC_CACHE=1` | official code, SyncCache on (see §2.7) |
| `tf_wall` | our wall-clock decay variant, Δt = 1000 ms | modified (Track A) |
| `tf_trackb` | Track B adapted tree, "wall1000" config (paper buffer drained from the first token, preempted KV inserted into the tree, SyncCache on) | modified (Track B) |
| `tf_diag` | `tf_wall` + SyncCache + **priority = −(buffered seconds)** (`SGLANG_REPRO_DIAG_BUFFER_PRIORITY=1`) | **diagnostic only** |
| `andes` | Track B Andes port (QoE tracker + knapsack selector driving priority admission/preemption; chunked + priority, threshold 0, no HiCache); `count` and `memtight` only, run 2026-12-05 05:21 | port, not the Andes authors' system |

How the client measures buffer: playback starts at the first token and consumes 20 tok/s; when the generated count is
reached, playback stalls (rebuffering). Buffer = generated − played tokens. A victim "rebuffered" if its playback stalls
between the preemption/retraction and its resumption.

## 2. Source inspection (official code, upstream `2f2ec646a`)

1. **Time unit of the buffer.** `schedule_tick` is incremented on every `get_next_batch_to_run` call
   (`scheduler.py:2254`), including idle event-loop iterations. `_decay_kv_offload_request_buffers` drains
   `elapsed_ticks × seconds_per_tick × speed` with `seconds_per_tick = interval / interval = 1` (`scheduler.py:1003`),
   so every tick is treated as **one second**. Measured: **47 ticks/s under load, 30,000–58,000 ticks/s idle**. The
   server-side buffer therefore runs at ≈ −14,000 tokens while the real client buffer is ≈ +240 tokens (table below,
   last column). The wall-clock variants fix this (error −7 / 0 tokens).
2. **Reschedule gate.** 5000 ticks ≈ **106 s under load** (and 0.1 s when idle). The official policy ran **0 times**
   during the 34 s measured window; the ~20 policy runs per experiment all happened in idle gaps.
   `--kv-offload-reschedule-interval` is documented as "seconds" but compared against ticks.
3. **Priority of new requests.** With priority scheduling on, a request without priority gets `-sys.maxsize-1`
   (`scheduler.py:2042`) until the next policy run, i.e. the lowest possible priority.
4. **Objective sign (the decisive blocker).** `PaperV1OffloadReschedulePolicy._estimate_terms` gives every request
   `0.6·(output_tokens+1)` "decode progress" utility (`schedule_policy.py:311`); running requests additionally get
   `+γ·cache_protected_len` (keep objective, `:183`), waiting ones `−δ·uncached_len` (≈ −prompt length, `:348`). The
   buffer only enters via `1.5/(1+ibt)` (≤ 1.5) and a penalty that is zero while the buffer is positive. Result in our
   trace: early requests with **455 buffered tokens (≈23 s) get objective +1004, newly arrived requests −556**. The
   objective is written into `req.priority`, so the request with the most buffer is the *least* preemptible —
   the opposite of the paper's buffer-aware rule.
5. **Preemption threshold.** `PrefillAdder.preempt_to_schedule` needs `new.priority − running.priority >
   priority_scheduling_preemption_threshold` (10, `schedule_policy.py:1268`).
6. **Preemption is only reachable through the request-count limit.** In `_get_new_batch_prefill_raw`
   `preempt_to_schedule` is called only when `running_batch.batch_is_full` was set by the
   `max_running_requests` check (`scheduler.py:2655`). When KV memory is short, `add_one_req` returns `NO_TOKEN` and the
   loop breaks (`:2680`) without ever trying to preempt. With the default `max_running_requests` (derived from the pool
   size) the count limit is never hit on a 24 GB card, so buffer-driven preemption cannot happen in Fig. 16/17-type
   runs even if the priorities were right. Measured: 324–669 memory-blocked admissions per memory-capped run, 0
   preemption attempts.
7. **SyncCache is opt-in.** `SyncCache` (incremental write-through of unfinished requests) is only constructed with
   `SGLANG_ENABLE_SYNC_CACHE=1` (`scheduler.py:245`, `:778`); the upstream README does not set it, so "official"
   TokenFlow runs plain `HiRadixCache`. Track A's Stage 4/HPC runs used the README configuration; Track B sets the
   variable in all TokenFlow runs. This corrects our earlier notes (`paper_mapping.md`, `os_concepts.md`), which
   described SyncCache as active.
8. **Preempted KV is discarded, not offloaded.** `ScheduleBatch.release_req` frees with
   `release_kv_cache(..., is_insert=False)` (`schedule_batch.py:1987`, upstream `TODO`) for both priority preemption
   and OOM retraction. Diagnostic victims resumed with `cached_tokens = 0` and 0 H2D tokens: prompt + 630 generated
   tokens were recomputed. Track B's adaptation inserts the KV for priority preemptions (`cache_preempted`), but its
   policy never preempts, so this path was not exercised here.
9. **No explicit eviction.** `_apply_offload_reschedule_decision` only sets priorities and reorders the waiting queue
   ("does NOT evict running requests", `scheduler.py:2518`); `keep_running_list` is always all running requests.
10. **Retraction victim choice is buffer-blind.** Decode-OOM `retract_decode` picks victims by sequence length, not
    buffer; in `memtight` it mostly retracted late requests with 3–6 s of buffer.
11. Minor: `kv_offload_buffer_conservativeness` is stored but never used by the official policy; `candidate_map.jsonl`
    is appended on every policy run (thousands of writes per second while idle); `extra_delay` uses the interval value
    as seconds (5000 s × 20 tok/s penalty).

## 3. Results (3 reps each, means; 78 runs incl. Andes, 16/16 requests successful in every run)

Columns: early TTFT (s); late TTFT mean / max (s); total stall of early / late requests per run (s, client playback);
priority preemptions and OOM retractions per run; memory-blocked admission checks per run; victims that rebuffered /
all victims (3 reps); victim buffer at the event / pause (median, s); server-side minus client buffer (median, tokens).

| cap | system | early TTFT | late TTFT | stall early | stall late | preempt | retract | NO_TOKEN | rebuffered victims | victim buffer / pause | server − client buffer |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| count | sglang | 0.35 | 11.9 / 12.0 | 0.6 | 0.7 | 0 | 0 | 0 | – | – | |
| count | priority | 0.34 | 12.4 / 12.5 | 0.7 | 0.5 | 0 | 0 | 0 | – | – | |
| count | tf | 0.26 | 13.7 / 13.8 | 0.8 | 0.9 | 0 | 0 | 0 | – | – | −14,204 |
| count | tf_iv50 | 0.28 | 13.8 / 13.9 | 1.0 | 0.7 | 0 | 0 | 0 | – | – | −14,219 |
| count | tf_wall | 0.28 | 13.9 / 14.0 | 1.0 | 0.7 | 0 | 0 | 0 | – | – | −7 |
| count | tf_sync | 0.27 | 13.9 / 14.0 | 1.0 | 0.7 | 0 | 0 | 0 | – | – | −14,312 |
| count | tf_trackb | 0.27 | 13.6 / 13.7 | 0.9 | 0.7 | 0 | 0 | 0 | – | – | 0 |
| count | andes | 0.42 | 21.4 / 21.6 | 1.2 | 0.9 | 0 | 0 | 0 | – | – | |
| count | **tf_diag** | 0.36 | **0.9 / 1.0** | 1.2 | 1.0 | **8** | 0 | 0 | **0 / 24** | **18.1 / 8.5** | −10 |
| mem | sglang | 0.34 | 0.4 / 0.5 | 0.8 | 0.8 | 0 | 4 | 6 | 0 / 12 | 7.7 / 4.9 | |
| mem | priority | 0.34 | 0.3 / 0.5 | 0.8 | 0.7 | 0 | 4 | 348 | 0 / 12 | 8.0 / 3.7 | |
| mem | tf | 0.27 | 0.3 / 0.4 | 0.9 | 0.8 | 0 | 4 | 354 | 0 / 12 | 7.5 / 3.7 | −8,470 |
| mem | tf_iv50 | 0.29 | 0.3 / 0.4 | 1.0 | 1.0 | 0 | 4 | 361 | 1 / 12 | 7.1 / 4.0 | −8,500 |
| mem | tf_wall | 0.28 | 0.3 / 0.4 | 1.0 | 0.8 | 0 | 4 | 279 | 0 / 12 | 7.2 / 3.5 | −7 |
| mem | tf_sync | 0.28 | 0.3 / 0.4 | 0.9 | 0.7 | 0 | 4 | 369 | 0 / 12 | 7.7 / 3.9 | −8,544 |
| mem | tf_trackb | 0.27 | 0.3 / 0.4 | 0.8 | 0.8 | 0 | 4 | 331 | 0 / 12 | 7.9 / 3.9 | 0 |
| mem | tf_diag | 0.27 | 0.3 / 0.4 | 0.7 | 0.8 | 0 | 4 | 324 | 0 / 12 | 7.5 / 3.6 | −6 |
| memtight | sglang | 3.37 | 13.1 / 13.3 | 0.9 | 2.0 | 0 | 1 | 2 | 0 / 3 | 31.6 / 3.5 | |
| memtight | priority | 0.41 | 9.9 / 13.3 | 0.5 | 14.1 | 0 | 4 | 648 | 6 / 12 | 15.4 / 8.5 | |
| memtight | tf | 0.34 | 10.4 / 14.0 | 0.7 | 12.6 | 0 | 4 | 663 | 6 / 12 | 15.5 / 8.7 | −13,561 |
| memtight | tf_iv50 | 0.38 | 10.5 / 14.0 | 0.8 | 11.6 | 0 | 4 | 660 | 6 / 12 | 15.1 / 8.3 | −13,597 |
| memtight | tf_wall | 0.38 | 10.5 / 14.1 | 0.8 | 12.5 | 0 | 4 | 667 | 6 / 12 | 15.2 / 8.6 | −7 |
| memtight | tf_sync | 0.43 | 9.9 / 13.3 | 0.9 | 11.3 | 0 | 4 | 652 | 6 / 12 | 15.3 / 8.2 | −13,508 |
| memtight | tf_trackb | 0.37 | 9.9 / 13.2 | 0.7 | 11.3 | 0 | 4 | 647 | 6 / 12 | 15.1 / 8.1 | 0 |
| memtight | andes | 0.45 | 12.9 / 17.4 | 0.8 | 15.8 | 0 | 4 | 718 | 6 / 12 | 14.7 / 10.0 | |
| memtight | tf_diag | 0.38 | 10.5 / 14.1 | 0.8 | 11.4 | 0 | 4 | 669 | 6 / 12 | 15.1 / 8.5 | −7 |

Figures: `results/p0_fig6/fig6_timeline_{count,mem,memtight}.png` (top: tokens generated per request; bottom: client
buffer in seconds; red = priority preemption, gray = OOM retraction).

### Reading the results

- **Count-limited (`count`)**: every non-diagnostic system behaves like FCFS: late requests wait until the early ones
  finish (TTFT 12–14 s) although the early requests hold 18–19 s of buffer. 610–640 preemption checks per run, all
  rejected (priority difference ≤ 10 in the wrong direction). `tf_diag` preempts all 8 early requests at t = 12.8 s
  (buffer 17–19 s), serves the late requests immediately (TTFT 0.9 s) and resumes the early ones after 8.5 s, before
  their buffer runs out (0 / 24 victims rebuffered; early-request stall 1.2 s vs 0.6 s, from the recompute on resume).
  This is Fig. 6 of the paper, obtained by changing only the priority value.
- **Memory pressure (`mem`)**: the late phase still fits; later decode growth causes 4 OOM retractions per run in
  every system. Victims had 7–8 s of buffer and paused 3.5–5 s → almost never rebuffered. Identical across systems.
- **GPU already full on arrival (`memtight`)**: the paper's scenario. No system preempts by priority (memory path,
  §2.6). Plain SGLang keeps `batch_is_full` and admits conservatively (early TTFT 3.4 s, makespan 48 s, 1 retraction);
  every priority-mode system (incl. all TokenFlow variants) resets `batch_is_full` every step, admits the late requests
  earlier (late TTFT ≈ 10 s mean), then hits decode OOM and retracts 4 requests, mostly **late** requests holding
  3–6 s of buffer → 6 / 12 victims rebuffer, 11–14 s total late-request stall per run. Same mechanism we found in
  Stage 6: the TokenFlow gain comes from SGLang's priority-preemption mode, not from the buffer-aware policy.
- **Andes port**: no preemption either. Its knapsack selector chose the late requests for admission but proposed no
  victim at 28 % KV occupancy (Andes preempts only under memory pressure), and under `memtight` the memory path is
  the same as for the other systems (4 OOM retractions, 6 / 12 victims rebuffered). With tracing on, its per-step
  QoE bookkeeping lowered the per-request decode rate at batch 8 from 51 to 37 tok/s, so in `count` the late
  requests started only at 33 s (TTFT 21 s, makespan 44 s vs 32 s for SGLang).
- **KV migration**: D2H write-through 14–21 k tokens per run in every HiCache system; H2D load-back only after OOM
  retractions (3.6–6.3 k tokens per run; prompt prefixes). No priority-preemption victim was reloaded from host.

## 4. Source issue list for Track B (algorithm owner)

| # | issue | location (upstream `2f2ec646a`) | evidence | suggested change |
| --- | --- | --- | --- | --- |
| I1 | Objective ranks requests with a large buffer *higher* (decode progress + protected-len terms dominate; buffer term ≤ 1.5) | `schedule_policy.py:183, 311, 348` | +1004 vs −556 at 23 s buffer; 0 preemptions | priority must decrease with buffered seconds (as in `tf_diag`), and the token-value/cost terms must be on a comparable scale |
| I2 | Preemption is never attempted when admission fails for KV memory | `scheduler.py:2655, 2680` | `memtight`: ~660 NO_TOKEN stops, 0 attempts, even in `tf_diag` | call `preempt_to_schedule` (or a buffer-aware victim selection) on `NO_TOKEN` too |
| I3 | Buffer decay assumes 1 tick = 1 s; ticks run 47/s loaded, up to 58 k/s idle | `scheduler.py:1003, 2254` | server buffer −14 k tokens vs client +240 | wall-clock drain from the first token (Track B `PAPER_BUFFER` already does this correctly: error 0 tokens) |
| I4 | Reschedule gate in ticks (5000 ≈ 106 s loaded, 0.1 s idle); help text says seconds | `scheduler.py:2416`, `server_args.py` | 0 policy runs during load | wall-clock Δt (Track A `tf_wall`, Track B variants) |
| I5 | New requests get `-sys.maxsize-1` until the next policy run | `scheduler.py:2042` | `batch_full` events with prio −9.2e18 | assign a buffer-based priority at arrival |
| I6 | Preempted KV discarded (`is_insert=False`) → resume recomputes prompt + outputs | `schedule_batch.py:1987` | diag victims `cached_tokens=0`, 0 H2D | Track B's `cache_preempted` insert (already in her tree) — needs a run where preemption actually happens |
| I7 | OOM retraction picks victims by length, ignoring buffer | `schedule_batch.py` `retract_decode` | 6/12 `memtight` victims rebuffered (3–6 s buffer) | prefer victims with the largest buffer |
| I8 | SyncCache off unless `SGLANG_ENABLE_SYNC_CACHE=1`; README omits it | `scheduler.py:245, 778` | – | state the flag in every run's metadata; both tracks should report which mode was used |
| I9 | `buffer_conservativeness` unused; `extra_delay` = interval value as seconds; `candidate_map.jsonl` written on every policy run | `schedule_policy.py:160, 197, 381` | – | Track B already scales `extra_delay` by conservativeness |

The diagnostic switch is a test, not a proposed algorithm: it ignores load/recompute costs, has no hysteresis, and
uses the fixed threshold of 10 (= 10 s of buffer difference). A proper fix (I1+I2+I5+I6) belongs to Track B; Track A
will then run it on 8B with this harness (`SYSTEMS="x=<system_fn>" bash scripts/fig6_mechanism.sh`).

## 5. Limitations

- GPU1 is PCIe Gen4 x4 (≈ ¼ of the x16 bandwidth of the paper's card), relevant for H2D/D2H timing, not for whether
  preemption is triggered.
- One synthetic two-phase workload; mean values over 3 reps with identical request sequences.
- Tracing adds JSON writes on the scheduler thread; tick rates and absolute latencies are therefore slightly
  pessimistic and not comparable with the untraced Stage 4 runs.
- A first matrix (30 + 12 runs, `fig6_a.tgz`, `fig6_b.tgz`) gave the same counts but lost the tail of the traces
  (64 KiB write buffer, servers are killed); it is kept as raw data only and superseded by these runs.
