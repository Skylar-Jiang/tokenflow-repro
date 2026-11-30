# Controlled comparison design (Stage 3)

## Platform
- 10.137.144.34, physical GPU0 (RTX 4090 48 GB, AD102/sm_89, PCIe Gen4 x16), `CUDA_VISIBLE_DEVICES=0`.
  Another tenant keeps ~1.1 GiB of small processes on GPU0 (idle); nothing else ran on GPU0 during our runs
  (`gpustat_before/after.txt` in every run directory).
- Model: Meta-Llama-3-8B-Instruct, bf16, from ModelScope `LLM-Research` (SHA256-verified; identical hashes to the
  public HF re-upload). The paper evaluates "Llama3-8B" on RTX 4090; the exact checkpoint/precision is not stated,
  bf16 is the native precision.

## Emulating the paper's 24 GB RTX 4090
`scripts/calibrate_24gb.py` evaluates SGLang's own default-memory heuristic for a 24 GB card
(`gpu_mem=24564 MiB`): `mem_fraction_static=0.833`, `chunked_prefill_size=2048`, `cuda_graph_max_bs=24`.
With the measured weight footprint (14.98 GiB, `results/calib`) and 0.55 GiB CUDA context, the 24 GB card's
KV pool would be 4.544 GiB = **37,225 tokens** (128 KiB/token). Every system therefore runs with
`--max-total-tokens 37225 --cuda-graph-max-bs 24` (and `--mem-fraction-static 0.45`, which only caps the static
allocation on the shared 48 GB card). Device KV capacity, compute and memory bandwidth match a 24 GB 4090;
only the unused extra capacity differs.

## Systems (only scheduling-related args differ; `configs/systems.env`)
| | args |
| --- | --- |
| common | `--tp-size 1 --dtype bfloat16 --max-total-tokens 37225 --max-running-requests 128 --random-seed 2026 --disable-piecewise-cuda-graph --cuda-graph-max-bs 24` |
| A `sglang` | `--chunked-prefill-size -1` (chunked prefill **disabled**; server log confirms `chunked_prefill_size=-1`) |
| B `sglang_chunked` | `--chunked-prefill-size 2048` (= SGLang default on a 24 GB card) |
| C `tokenflow` | `--chunked-prefill-size 2048 --enable-hierarchical-cache --hicache-size 32 --kv-offload-policy paper_v1 --kv-offload-default-output-speed 20` (official defaults otherwise: reschedule interval 5000, α=β=γ=δ=1, conservativeness 2.0, local search on) |

Why A needs `-1`: in this SGLang version chunked prefill is enabled automatically (2048 on 24 GB, 4096 on 48 GB);
without the flag "SGLang" and "SGLang (chunked)" would be the same configuration.
Why C uses 2048: the upstream README launches TokenFlow without touching chunked prefill (→ SGLang default).
Implicit difference kept: C forces priority scheduling/preemption and write-through (inherent to TokenFlow).
Implicit difference removed: hierarchical cache disables piecewise CUDA graphs → disabled for all systems.
`--enable-metrics` is not used by any system (crash with priority scheduling, Stage 2).
Host KV pool 32 GiB ≥ the whole burst-long working set (80 × 3072 tokens × 128 KiB ≈ 30 GiB).

## Workload (`configs/workloads.env`, `scripts/bench_paper.py`)
Official `sglang.bench_serving --dataset-name random` (prompts = ShareGPT token sequences truncated/repeated to the
target length, `ignore_eos`, temperature 0, `--output-speed 20` sent as request `output_speed`). Lengths:
- **Paper**: "normal distributions", means 512/1024 (short) and 1024/2048 (long) on RTX 4090.
- **Official sampler** (`--random-range-ratio 0.2`): uniform integer in [0.2·L, L] → mean 0.6·L, not normal.
- **Ours (primary)**: `TF_LEN_DIST=paper_normal`: N(L, (0.1·L)²) clipped to [0.8·L, 1.2·L] (std not given in the
  paper; documented assumption). The official sampler remains available (`LEN_DIST=official`).
Request sequence: fixed seed 2026 → identical prompts, lengths and (for Poisson) arrival times for every system and
repetition. Warmup: 8 short requests with another seed, then `POST /flush_cache` so no radix prefix survives.
Every run starts a fresh server process.

| workload | arrivals | #req | mean in/out |
| --- | --- | --- | --- |
| burst_short (Fig.16 4090-a) | all at t=0 | 60 | 512 / 1024 |
| burst_long (Fig.16 4090-b) | all at t=0 | 80 | 1024 / 2048 |
| poisson2 (Fig.17 4090-c) | Poisson λ=2/s | N (pilot) | 512 / 1024 |
| poisson4 (Fig.17 4090-d) | Poisson λ=4/s | N (pilot) | 512 / 1024 |

## Metrics (`scripts/analyze_runs.py`)
Raw throughput, **effective throughput (§7.1.3 exactly)**: client consumes from the first token at r=20 tok/s,
pausing when empty; token j weight 1 if the buffer when it is generated is ≤10 % of the request's output length,
linear decay to 0 at 20 %, 0 above; sum of weights / duration. Also: TTFT mean/P50/P90/P99, completed/failed,
output tokens, ITL mean/P99, per-request generation rate and fraction of requests below 20 tok/s, client rebuffer
(stall) time and stall events, GPU memory peak, host memory and server RSS peak (1 Hz monitor). The repository's own
"valid throughput" (consumption-limited) is reported as `consumed_tput` for reference only.

## Pilot (Stage 3, executed 2026-11-30, 1 repetition, `results/pilot/`)
burst_short, Llama-3-8B, 24 GB-equivalent KV pool; all 60 requests succeeded in every system; no server errors.

| metric | SGLang | SGLang (chunked) | TokenFlow |
| --- | ---: | ---: | ---: |
| duration (s) | 67.97 | 68.03 | 56.75 |
| raw thpt (tok/s) | 915.8 | 915.0 | 1097.0 |
| effective thpt (tok/s, §7.1.3) | 256.8 | 260.0 | 338.9 |
| mean / P50 / P99 TTFT (s) | 15.27 / 23.12 / 46.82 | 14.56 / 23.28 / 47.08 | 12.64 / 2.45 / 29.29 |
| GPU mem peak (MiB) | 22831 | 22019 | 22075 |
| server RSS peak (MiB) | 8729 | 8503 | 35892 |

Only one non-empty `paper_v1` policy snapshot was written during the TokenFlow pilot (default interval 5000 ticks),
so the improvement may not come from the buffer-aware objective itself → Stage 4 adds a control
`hicache_only` (hierarchical cache, default scheduler) and Stage 5 traces the mechanism.

## Run protocol changes forced by the shared host (2026-11-30 23:00–23:47)
- The shared `/home` disk on .34 became saturated by other tenants (PSI io "full" ≈ 66–72 %, ~10 MB/s). Cold server
  starts took 20–25 min (weights *and* Python/CUDA imports), and two Poisson pilot runs failed/aborted on start-up
  (kept as `results/pilot/FAILED_slowdisk__*`, `ABORTED_slowstart__*`, no measurement data).
- Mitigations: model + ShareGPT copied to RAM (`/dev/shm/jlj_tokenflow`, 16 GB, SHA256-verified,
  `env/stage_to_shm.sh`); **one persistent server per system** (`scripts/server_ctl.sh`), with warmup +
  `POST /flush_cache` before every measured run (`EXTERNAL_SERVER_DIR` mode of `run_experiment.sh`, which also
  verifies the persistent server's argument list equals the run's argument list). The server log and the paper_v1
  `candidate_map.jsonl` are sliced per run.
- Poisson #requests: the paper does not state it. With measured capacity ~1.0–1.1k tok/s and demand 2–4 req/s × 1024
  tokens (2–4k tok/s), both rates saturate the server; we fix **N = 200** (100 s / 50 s of arrivals) for every system
  and repetition. A per-rate pilot could not be completed because of the disk problem above.
