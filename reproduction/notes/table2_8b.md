# Table 2 ablation on Llama-3-8B (RTX 4090, lab GPU1) — clean run, 2026-12-05

## Setup (formal run)
| item | value |
| --- | --- |
| model | Meta-Llama-3-8B-Instruct, BF16 |
| GPU | lab server 10.137.144.34, GPU1 = RTX 4090 48 GB, **PCIe Gen4 x4**; KV pool capped to the 24 GB-card equivalent: `--max-total-tokens 37225`, `--mem-fraction-static 0.45` |
| host cache | HiCache 20 GB (`--hicache-size 20`), chunked prefill 2048 |
| workload | `burst_long`: 80 requests at t=0, input 1024 / output 2048 (paper normal length distribution, range 0.2), 20 tok/s playback, seed 2026 |
| reps | 3 per system (r0–r2); runs with any foreign GPU1 process are labelled *shared* and excluded from the clean table |
| code | Track A branch `repro/track-a-4090` (scheduler `src_commit 4c105892f` in `meta.json`); Track B trees built unmodified by `env/build_trackb_adapted.sh` (`prepare_adaptation.py` + `prepare_ablation.py`) |
| raw data | `D:\2026fall\os\paper\data_raw_track_a\table2_clean_1205.tgz`, sha256 `4e1b135b…fa32df`; compact copy `results/table2_clean/runs/` |
| script | `scripts/track_a_clean_rerun.sh` step 1; tables by `scripts/track_a_tables.py` |

Systems (functions in `configs/systems.env`):
- `tokenflow_trackb` = **full**: Track B paper-adapted TokenFlow (wall-clock buffer drain, `cache_preempted` insert, SyncCache, HiCache write-through, overlapped KV I/O), `paper_v1`, Δt 1 s.
- `t2_nooffload` = full without HiCache (no host KV tier).
- `t2_nowritethrough` = full with `SGLANG_REPRO_WRITE_BACK=1`.
- `t2_nooverlap` = full with `SGLANG_REPRO_SERIAL_KV_IO=1`.
- references: official `tokenflow` (README config + HiCache) and `sglang_chunked`.

## Result (clean runs only)
| system | clean reps | completion (s) | Δ vs full | eff. thpt (tok/s) | mean TTFT (s) | mean rebuffer (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full (`tokenflow_trackb`) | 1 (+2 shared) | 253.3 | — | 255.0 | 67.9 | 29.8 |
| w/o offload | 3 | 250.2 ± 0.7 | −1.2 % | 256.5 | 66.3 | 29.6 |
| w/o write-through | 3 | 254.7 ± 3.0 | +0.6 % | 254.7 | 67.0 | 30.0 |
| w/o overlap | 3 | 253.2 ± 0.2 | −0.0 % | 255.6 | 67.7 | 29.9 |
| official TokenFlow | 3 | 256.8 ± 2.6 | +1.4 % | 258.9 | 66.4 | 32.9 |
| SGLang (chunked) | 3 | 257.1 ± 0.0 | +1.5 % | 242.5 | 78.1 | 22.3 |

All three full runs, including the two shared ones: 263.0 ± 8.7 s. The shared runs (r1: 1.3 GB, r2: up to 18.5 GB
foreign process on GPU1 around 11:40–11:50) are 12–17 s slower. Two extra clean reps (r3, r4) are queued
(`scripts/track_a_clean_fixup.sh`).

Paper Table 2 (completion time): full 66 s, w/o offload 127 s (+92 %), w/o write-through 83 s (+26 %),
w/o overlap 74 s (+12 %).

## Reading
1. **The paper's ablation gaps are not reproduced in this setting.** All four variants are within ±1.5 %. That is
   inside the run-to-run spread (up to 3 s). Official TokenFlow and SGLang finish at the same time too. TokenFlow's
   gain over SGLang is in effective throughput (+6.8 %, earlier first tokens: p50 TTFT 56 s vs 89 s), not in
   completion time.
2. **The host tier is used, but it saves little time.** `#cached-token` in the server logs (3 reps + warmups per server):
   - With HiCache (full, w/o write-through, w/o overlap): 115 prefills reused > 100 cached tokens, about 181 k tokens
     in total.
   - Without HiCache: 16 prefills, 15 k tokens.
   - Every system has about 36 decode retractions per run.

   So offload saves roughly 55 k prefill tokens per run. On a 4090 that is a few seconds of prefill out of a 250 s
   run that is bound by decode and playback.
3. **The write-back and serial-I/O switches do not remove the benefit.** Both variants reuse the same 181 k tokens as
   full. With write-back, retracted KV still reaches host on eviction. With serial I/O, the transfers are small enough
   that losing overlap costs nothing measurable, even on PCIe x4.
4. **Why the paper's gaps are so large is not clear from our data.** Possibilities: a higher-pressure regime (the
   paper's 66 s completion for an 80 × 2048-token burst at 20 tok/s needs more than our ~650 tok/s raw throughput),
   different length or arrival settings, or a different KV budget. The completion time we measure is long because
   80 × 2048 tokens at ~650 tok/s already takes ~250 s.
5. **The earlier overnight numbers are wrong.** There, w/o offload +14 % and w/o write-through +14.9 %, but those runs
   shared GPU1 with another tenant's process. They should not be cited.

## Status / next
- r3/r4 of the full system queued after the clean chain (results appended here).
- To probe the regime: a higher-pressure variant (smaller KV pool or more requests) where retraction volume rises.
- A true x16, 24 GB GPU would remove the x4 PCIe caveat for the I/O-sensitive variants.
