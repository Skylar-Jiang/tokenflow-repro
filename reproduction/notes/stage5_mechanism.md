# Stage 5 — Is TokenFlow's mechanism really active? (traced runs, executed 2026-12-01 05:20–05:32)

Setup: same platform/config as Stage 4, but with the debug tracer on (`SGLANG_REPRO_TRACE_FILE`, commit `3a543df98`)
and the tracing client (`scripts/trace_client.py`, records per-chunk times, `meta_info.total_retractions`,
`cached_tokens`). One repetition each; **traced runs are evidence for the mechanism, not performance numbers**
(the tracing client and debug logging differ from `bench_serving`). Data: `results/stage5/runs/`,
figures `results/stage5/figs/<run>/{timeline,gantt,kv_io,buffer}.png`, `results/stage5/trace_summary.csv`.

## Evidence table

| run | preempted req. (retractions) | priority-preemption events | paper_v1 calls seeing requests | GPU→CPU write-through (tok) | GPU evict w/ host copy (tok) | CPU→GPU load-back (tok) | prefill cached tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| burst_short SGLang | 9 / 60 | – | – | – | – | – | 396 |
| burst_short HiCache only | 6 / 60 | – | – | (HiCache, not traced) | | | 3,805 |
| burst_short TokenFlow (interval 5000, official default) | 10 / 60 | 0 | **0 / 291** | 1,835 | 0 | 0 | 5,831 |
| burst_short TokenFlow (interval 50 ticks) | 11 / 60 | 0 | 49 | 94,505 | 61,495 | 5,738 | 6,145 |
| poisson4 SGLang | 48 / 200 | – | – | – | – | – | 911 |
| poisson4 TokenFlow (default) | 52 / 200 | 0 | **2** / 359 | 258,324 | 258,285 | 19,351 | 27,791 |

## Findings
1. **Preemption + resumption happen** (timelines show plateaus followed by resumed generation; Fig.18-style),
   but in every run they are SGLang's *decode-time memory-pressure retractions* (`retract_decode` →
   `reset_for_retract`), not the buffer-driven priority preemption: `PrefillAdder.preempt_to_schedule` was never taken
   (0 `preempt` events). Under KV pressure the prefill adder stops on the token budget before priority preemption is
   consulted.
2. **Hierarchical KV migration is real**: with TokenFlow, write-through continuously copies synced KV to the pinned
   host pool; device eviction demotes backed-up nodes (KV stays on CPU); resumed requests load their prefix back
   (`h2d_load`) and re-prefill only the un-synced tail. Prefill-time cache hits rise from ~0.4k (SGLang) to ~6k
   (burst) / ~28k (Poisson) tokens. This is the "context switch through the memory hierarchy" of §5.
3. **The buffer-aware policy is almost inactive with the official defaults**: the reschedule gate is 5000
   *scheduler ticks*; under load one tick ≈ one forward pass, so the policy fired 0 times with live requests during
   the burst and 2 times during a 150 s Poisson run (all other calls happened while idle). With a 50-tick interval it
   runs ~49 times but still never triggers a preemption.
4. **Buffer bookkeeping does not represent wall-clock reading**: the virtual buffer is drained by `output_speed`
   tokens per tick (`seconds_per_tick = 1`), so after a few ticks every buffer is deeply negative; the objective is
   then dominated by `buffer_penalty ≈ interval × speed − buffer` (first snapshot in Stage 2: 101,237). Resumption
   timing is therefore not tied to buffer depletion: e.g. in `burst_short TokenFlow iv50` a request preempted at
   ~310 tokens (t≈15 s) resumes at ≈30 s although its 20 tok/s client buffer is exhausted at ≈24 s (visible stall).
5. **Where the burst gain comes from**: since the policy never acted, the TokenFlow-vs-SGLang difference must come
   from side effects of `--kv-offload-policy paper_v1`: forced priority-scheduling mode (which resets
   `running_batch.batch_is_full` every step, changing admission) and SyncCache/HiCache-assisted resumption. The
   `hicache_only` control (no priority mode) shows no gain. Stage 6 ablation tests priority scheduling alone and
   HiCache+priority (see `stage6_results.md`).
6. **Poisson**: KV churn is high (≈258k tokens written / evicted in 150 s) while the policy is inactive; P99 TTFT is
   worse than SGLang in this trace, consistent with Stage 4 (no Poisson gain).

## Mapping to OS concepts
See `notes/os_concepts.md` (preemptive priority scheduling, PCB, producer/consumer buffer, context switch via KV
swap, write-through cache, LRU demand paging, DMA overlap). Observed reality: "preemption" in this code is closer to
the OS reclaiming memory from a process under pressure (swap-out on OOM) than to a scheduler-quantum preemption.
