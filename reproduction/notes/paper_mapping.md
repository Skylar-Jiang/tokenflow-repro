# Paper ↔ official code mapping (Stage 0)

Paper: *TokenFlow: Responsive LLM Text Streaming Serving under Request Burst via Preemptive Scheduling*,
EuroSys '26, pp. 497–513 (local PDF `D:\Downloads\TokenFlow.pdf`, read in full).
Code: upstream commit `2f2ec646a` (see `upstream_version.md`). Line numbers refer to that commit.

## 1. Core mechanisms

| Paper mechanism (section) | Paper description | Where in the code | Status / deviation |
| --- | --- | --- | --- |
| Request Tracker (§3.1) | Tracks per-request buffer tokens, consumption rate, timestamps | `scheduler.py` `offload_request_buffer_tokens / _output_speeds / _rebuffer_times` (l.941-1031); `_on_kv_offload_tokens_produced` hook from `scheduler_output_processor_mixin.py` | Present. Per-request rate comes from `output_speed` (request) → `custom_params` (`tokenizer_manager.py`) or `--kv-offload-default-output-speed`. |
| Virtual buffer decay (§3.1, §4.2) | Buffer drains at user rate `r_i` in wall-clock time | `_decay_kv_offload_request_buffers` (l.986) | **Deviation.** Since commit `15839d0` ("make deterministic") the decay is tick-based: `seconds_per_tick = interval / interval = 1.0`, i.e. every scheduler tick drains `output_speed` tokens (one tick ≈ one decode step ≈ 20–60 ms). Buffers therefore go strongly negative almost immediately. Must be verified at runtime (Stage 5). |
| Buffer-aware utility `U_i = v_i·t − γ·φ(b)` with `φ(b)=e^{-b}` (§3.3, §4.2.2) | Exponential stall penalty, greedy + adjacent-swap local search | `PaperV1OffloadReschedulePolicy` (`schedule_policy.py` l.150-470) | **Re-formulated.** Code uses `token_value = α(1.5·1/(1+ibt) + 0.6·(#out+1) + 0.2/len(prompt) + 0.02·wait_ticks + 0.1·(max(-b,0)+rebuffer))`, minus `load_cost`, `recompute_cost`, linear `buffer_penalty = max(-(b − interval_s·r), 0)`, plus `evict_cost` for running reqs. Greedy sort + adjacent-swap local search with 0.985^pos discount exists. No exponential φ. |
| Working-set determination `W_static=⌊M/β⌋`, admission `b ≥ μ·r·(τ_evict+τ_load+τ_sched)` (§4.2.1) | Explicit working-set size & buffer-based admission | — | **Not implemented as described.** Admission/preemption is delegated to SGLang's existing priority preemption (`PrefillAdder.preempt_to_schedule`, `schedule_policy.py` l.1230) with `--priority-scheduling-preemption-threshold`. |
| Buffer conservativeness μ (§4.2.1, Fig. 23) | Safety factor | `--kv-offload-buffer-conservativeness` → stored in policy (`self.buffer_conservativeness`) and snapshot | **Has no effect**: value is stored but never used in `_estimate_terms`. Fig. 23 ablation cannot be reproduced through this flag. |
| Reschedule interval Δt (§4.2.1, Fig. 22; 0.5–1.5 s) | Time-sliced rescheduling | `--kv-offload-reschedule-interval` (default 5000) used as **ticks** in gating, and as **seconds** in `predicted_buffer = b − interval·r` | Unit mismatch; help text says seconds. |
| Recompute vs. load decision (§4.2.3) | `recompute if t_IO > t_recompute` | `load_cost` vs `recompute_cost` in objective; actual resume path = HiRadix prefix match (GPU hit / host hit / uncached → recompute) | Partially: cost terms influence priority; actual recompute happens only for the un-synced tail. |
| Schedulability fallback to FCFS (§4.3) | If Σr_i > Γ degrade to FCFS | — | Not found in code. |
| Preemption (§4, Fig. 6/7) | Evict running req KV to CPU, serve others from buffer | Priority from policy → `req.priority`; `PrefillAdder.preempt_to_schedule` → `ScheduleBatch.release_req` → `release_kv_cache(req, tree_cache, is_insert=False)`; `paper_v1` forces `enable_priority_scheduling/preemption=True` (scheduler.py l.915) | Present (via SGLang retract path). Preempted request goes back to waiting queue and is resumed by prefix match. |
| Write-through (§5.1) | Continuously sync generated KV to host | **[correction 2026-12-05: only active with `SGLANG_ENABLE_SYNC_CACHE=1`, which the README and our Stage 4/HPC runs did not set; see `p0_preemption_mechanism.md` §2.7]** `SyncCache` (`mem_cache/sync_cache.py`) forces `hicache_write_policy=write_through`; `sync_batch()` called every step (scheduler.py l.2275) inserts unfinished requests into the HiRadix tree; HiRadix write-through copies new nodes to host | Present. Sync granularity: prefill ≥ chunked_prefill_size (2048) tokens; decode every 512 steps or ≥ 512 unsynced tokens. |
| Synchronous chunked writing sized to next iteration time (§5.2) | Pre-iteration estimation of compute time, sized writes, priority by buffer | `cache_controller.py` write queues + `get_writing_workload` / `get_write_through_backlog` throughput feedback | **Simplified**: chunking is by sync thresholds (512 tokens), not by estimated compute duration; no buffer-priority write ordering found. |
| Load-evict overlap (§5.3) | Concurrent chunked load & evict | HiCache `cache_controller` separate load/write CUDA streams + threads (upstream SGLang HiCache) | Present only as upstream HiCache's stream overlap. `SyncCache.evict_device()` (request-level proactive eviction) exists but **has no callers**. |
| Emergency eviction | — | `--kv-offload-enable-emergency-eviction` etc. | Flags only, no implementation (tech report §6). |
| Andes baseline (§7.1.4) | Recompute-based Andes in SGLang | — | **Not released** (README). Not reproduced. |

Other observations:
- `PaperV1OffloadReschedulePolicy.compute()` appends the whole candidate map to `candidate_map.jsonl` in the server CWD on **every** reschedule (debug I/O left in the hot path). Must be accounted for (disk growth, small overhead).
- Also `memory_pool_host.py` assert "host pool must be larger than device pool" is commented out.

## 2. Evaluation methodology

| Paper item | Paper | Official tooling | Our handling |
| --- | --- | --- | --- |
| Workload lengths (§7.3) | "Input/output lengths follow normal distributions", 4090: mean input 512 (S) / 1024 (L), mean output 1024 (S) / 2048 (L) | `bench_serving --dataset-name random --random-range-ratio 0.2`: **uniform integer in [0.2·L, L]** (`benchmark/datasets/common.py:56`) → mean 0.6·L, not normal | Mismatch. We build a reproducible paper-style generator (normal, mean = paper value) and keep the official random sampler as a secondary check. Documented in Stage 3. |
| Burst | b requests at t=0 | `--request-rate inf` | Same. |
| Poisson λ | 2 / 4 req/s (4090) | `--request-rate λ` (exponential inter-arrivals) | Same; #requests not given in paper → chosen in Stage 3 and identical across systems. |
| Effective throughput (§7.1.3) | Token weight 1 if client buffer < 10 % of response length, linear decay to 0 between 10–20 %, 0 above 20 %; buffer drains at user rate | `plot_service_metrics_timeline.py` computes `valid_throughput_tps` = tokens actually consumed per second (min(buffer, r·dt)) — **a different metric**; `bench_analysis.py` has no effective throughput | Implement §7.1.3 exactly from per-token timestamps; also report the repo's consumption-based metric. |
| Raw throughput | tokens/s | `bench_serving` `output_throughput` | Use as is. |
| TTFT mean / P99 | — | `bench_serving` (`mean_ttft_ms`, `p99_ttft_ms`) and per-request `ttfts` | Use as is. |
| Consumption rate | 20 tok/s (also 25, 30) | `--output-speed` in bench → request `custom_params.output_speed` | Same. |
| Baselines | SGLang, SGLang (chunked), Andes | README: baseline = same args without hicache/paper_v1; chunked = fixed `--chunked-prefill-size` | Need to check SGLang default `chunked_prefill_size` (it is auto-set > 0 in modern SGLang, so "SGLang" without chunking must disable it explicitly with `--chunked-prefill-size -1`). Stage 3. |
| Model / GPU | Llama3-8B on RTX 4090 (24 GB) | — | Llama-3-8B-Instruct weights (public re-upload if gated) on 48 GB RTX 4090 with KV budget capped to 24 GB-equivalent. |

## 3. Experiments in scope for the first round

| Paper artifact | Plan |
| --- | --- |
| Fig. 16 (4090 a/b: Burst 60 SL, Burst 80 LL) | In scope (Stage 4) |
| Fig. 17 (4090 c/d: Poisson 2, 4 SL) | In scope (Stage 4) |
| Fig. 18 token timelines + preemption visualisation | In scope (Stage 5) |
| Fig. 19 multi-rate, Fig. 20 rate 20/25/30, Table 2 ablation, Fig. 22/23 sensitivity, BurstGPT | Optional (Stage 6); Table 2 needs source-level switches not provided; Fig. 23 flag is a no-op in this code |
| H200 / A6000 / Ascend / 32B / production traces, Andes | Out of scope |

## 4. Risk list

1. Public code ≠ paper system (re-port, heuristic objective, tick-based decay). Results reproduce *this code*, not necessarily the paper's numbers.
2. Dependency stack is very new (torch 2.9.1, flashinfer 0.6.6, transformers 5.3) → install friction; needs driver ≥ 570 (`.34` has 580 ✓).
3. 48 GB card vs 24 GB in paper → must cap KV pool to keep memory pressure comparable; otherwise no preemption pressure.
4. Llama-3-8B gated on HF → use ungated public mirror of identical weights or Qwen2.5-7B (documented as adaptation).
5. Shared server: other tenants may start jobs on GPU0 or eat host RAM; host KV cache must stay modest.
6. Random workload length distribution differs from paper (uniform vs normal, mean 0.6·L).
7. `candidate_map.jsonl` debug writes may grow large over long runs.
8. Effective-throughput definition in repo tools differs from paper; we must implement §7.1.3.
