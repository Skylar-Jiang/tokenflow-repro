# Stage 2 — small-model functional validation (executed 2026-11-30, 10.137.144.34 GPU0)

Model: `Qwen/Qwen2.5-0.5B-Instruct` (ModelScope, bf16). Server: `--mem-fraction-static 0.3 --max-total-tokens 8000`
(KV pool deliberately tiny), TokenFlow adds `--enable-hierarchical-cache --hicache-size 4 --kv-offload-policy paper_v1
--kv-offload-default-output-speed 20`. Raw data: `results/stage2/` (server logs gzipped).

## 1. Streaming requests (`scripts/stage2_stream_check.sh`)
| Mode | `/generate` stream | OpenAI `/v1/chat/completions` stream | `output_speed` accepted |
| --- | --- | --- | --- |
| SGLang | 64 tokens, 65 SSE events | 67 SSE events, finish=length | yes (no error) |
| TokenFlow | 64 tokens, 65 SSE events | 67 SSE events | yes; policy log + `candidate_map.jsonl` show `paper_v1` active |

The first TokenFlow policy snapshot already shows the tick-unit artifact: one running request with
`buffer_penalty = 101237` (buffer decayed to −1237 tokens after a few ms, minus `5000 × 20`).

## 2. Benchmark pipeline (`scripts/stage2_bench.sh`, official `bench_serving` via `bench_paper.py`)
Concurrency 1/4/8/16, 512→512 (paper-normal lengths), burst, output_speed 20. All 16+8 requests succeeded.

| run | tokens | raw tok/s | eff tok/s | mean TTFT s | P99 TTFT s | host RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SGLang n=16 | 8213 | 3720 | 589 | 0.47 | 1.20 | 4652 |
| TokenFlow n=16 | 8213 | 3718 | 589 | 0.47 | 1.21 | 8475 |

(Full table: `results/stage2/processed/run_metrics.csv`.) Identical within noise; TokenFlow holds +3.8 GiB host RSS (pinned 4 GiB pool).

## 3. Pressure test (`scripts/stage2_pressure.sh`, tracing client)
64 × (512→1024) burst, KV pool 8000 tokens (≈5 requests fit).

| run | raw tok/s | eff tok/s | mean TTFT s | P99 TTFT s | preempted req | policy snapshots non-empty | prefill cached tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SGLang | 3016 | 477 | 8.89 | 17.97 | 13 | – | 240 |
| TokenFlow iv=5000 (default) | 3065 | 482 | 8.79 | 18.11 | 15 | 3 | 8069 |
| TokenFlow iv=1000 | 2916 | 459 | 9.43 | 19.24 | 17 | 11 | 9059 |
| TokenFlow iv=100 | 3128 | 499 | 8.58 | 18.37 | 16 | 114 | 8735 |

Interpretation (single repetition, so differences of a few % are noise):
- The small model generates ~440 tok/s per request vs a 20 tok/s consumer, and requests finish within seconds,
  so buffer-aware preemption has nothing to exploit; TokenFlow ≈ SGLang. This is NOT evidence that the mechanism
  is ineffective (task item 12); Stage 4/5 use Llama-3-8B with the 24 GB-equivalent KV budget.
- Preemptions (retractions) occur in both systems; in SGLang they are its own decode-OOM retractions.
- After preemption TokenFlow re-prefills with ~8–9k cached prefix tokens (vs 240 in SGLang): resumed requests
  reuse KV that was written through to / kept in the hierarchical cache instead of recomputing it.
- The policy is invoked every `interval` scheduler ticks; under load a tick is one forward pass, so the default
  5000 ticks yields only a handful of decisions per run.

## Problems found and fixed in this stage
1. `--enable-metrics` + priority scheduling (forced on by `paper_v1`) → scheduler crash
   `ValueError: Incorrect label names` in `metrics_collector._log_gauge_queue_count`. Fix: do not pass `--enable-metrics`
   for any system (failed runs kept in `.34:results/stage2/raw_failed_enable_metrics`).
2. `bench_serving --save-request-outputs` never wrote the file (`.tmp` suffix bug). Fixed in commit `5b308c95e`
   (benchmark tool only).
3. Warning `Fail to load tokenizer config ... Qwen2.5-0.5B-Instruct is not a local folder` from bench_serving's model
   name lookup is harmless (tokenizer passed via `--tokenizer`).
