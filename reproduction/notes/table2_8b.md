# Table 2 ablation on Llama-3-8B (RTX 4090) — lab GPU1 (x4) and dedicated Paratera 4090 (x16), 2026-12-05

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
foreign process on GPU1 around 11:40–11:50) are 12–17 s slower. The planned extra lab reps could not run (see the
dedicated-GPU section below, which replaces them).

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

## Confirmation on a dedicated, true 24 GB RTX 4090 with PCIe Gen4 x16 (Paratera, job 1925389)
The extra lab reps (r3/r4) never ran: another tenant took ~20 GB of GPU1 from ~15:00. The whole table was instead
repeated on an exclusive card.

| item | value |
| --- | --- |
| hardware | RTX 4090 24,564 MiB, PCIe Gen4 x16 (from `nvidia-smi`), node exclusive to the job; 0 foreign MiB in every run |
| config | KV pool 37,215 tokens (`MEM_FRAC=0.875`, cap), HiCache 20 GB; everything else as above |
| code | `366f866bf` (`REPRO_SRC_COMMIT`); Track B trees rebuilt from it with the unmodified scripts |
| job | Slurm 1925389, 1 h 52 min, ≈ 4.70 CNY; script `env/hpc/track_a_hpc_job.sh MODE=t2` |
| data | raw `data_raw_track_a\hpc_trackA_1205.tgz` (sha256 `e627abc9…402df7`); compact `results/hpc_t2/` |

| system | reps | completion (s) | Δ vs full | eff. thpt | mean TTFT (s) | reuse > 100 cached tok (3 reps) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| full (`tokenflow_trackb`) | 3 | 265.9 ± 3.8 | — | 251.6 | 70.4 | 112 prefills, 177 k tok |
| w/o offload | 3 | 258.3 ± 2.7 | −2.8 % | 253.5 | 67.1 | 16 prefills, 15 k tok |
| w/o write-through | 3 | 262.4 ± 3.6 | −1.3 % | 256.3 | 69.5 | 115 prefills, 180 k tok |
| w/o overlap | 3 | 254.8 ± 1.8 | −4.1 % | 254.5 | 68.2 | 114 prefills, 180 k tok |
| official TokenFlow | 3 | 257.9 ± 3.1 | −3.0 % | 261.9 | 67.4 | 112 prefills, 117 k tok |
| SGLang (chunked) | 3 | 261.8 ± 0.0 | −1.5 % | 241.2 | 79.5 | 6 prefills, 4 k tok |

Readings:
- The same picture as on lab GPU1 (PCIe x4). Removing offload, write-through or overlap does **not** make the system
  slower; every variant is within −4 %…+0 % of full. So the x4 link was not what hid the paper's effect.
- Sizing the noise: the identical full configuration on a server that first ran `burst_short` (Δt-1 s block in
  `results/hpc_p2`, job 1925390) finished `burst_long` in 251.0 ± 1.1 s, against 265.9 s here. Differences between
  server instances are therefore up to ~6 %, larger than any ablation gap. Single-digit percentages in this table are
  not meaningful.
- Conclusion for the report: on Llama-3-8B and one 4090, with the README configuration and Track B's ablation
  switches, Table 2 is not reproduced. The host KV tier is exercised (about 60 k reused tokens per run, ~36
  retractions per run), but recompute is cheap enough at this scale that avoiding it does not change completion time.

## Next
- A higher-pressure variant (smaller KV pool or more requests), where retraction volume and recompute cost rise.
- Ask Track B whether her 0.5B Table 2 runs show the gap; if so, the regime (model size vs. PCIe bandwidth) is the
  likely explanation.
