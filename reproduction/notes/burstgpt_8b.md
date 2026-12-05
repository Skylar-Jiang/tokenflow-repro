# BurstGPT high-load replay on Llama-3-8B (paper Fig. 12–15 adaptation, P0 of the final round, 2026-12-05/06)

Model Llama-3-8B-Instruct BF16; RTX 4090 24 564 MiB, PCIe x16, dedicated (Paratera `gpu_4090`, exclusive node GPU);
`MEM_FRAC 0.875`, KV pool **37 215 tokens** (checked by a guard in every block), HiCache 20 GB host tier for TokenFlow;
`max-running 128`, chunked prefill 2048 (except plain `sglang`), seed 2026, client playback 20 tok/s.
Code: `repro/track-a-4090` (scripts `REPRO_SRC_COMMIT` 2673aa3bb; server code = official TokenFlow 2f2ec646a + our
bench-only fixes). Andes v2 = Track B `10-andes.patch` (commit 122f7c1) applied unmodified to clean 2f2ec646a.
No GPU sharing: `gpu_foreign.log` max = 0 MiB in all 30 runs. No trace hooks in any performance run.

## 1. Workload: windows, fixtures, load calibration
- Trace: `BurstGPT_1.csv` (HPMLL/BurstGPT release v1.1, 52 283 111 bytes,
  sha256 `4bb37836…e12122`). Track B's tools (commit 8070c0f, `trackb_tools/burstgpt/`) used **unmodified**:
  window search, `prepare.py` fixture builder (Llama-3 tokenizer), `replay.py` (open-loop arrivals at trace times,
  streaming, per-token timestamps).
- Two high-load windows chosen by her window search on the full trace:
  - **Window A** (start 1 998 000 s): few, very long answers (prompt mean 891, output mean 2 117 tokens).
    The 180 s prefix holds 61 requests = ~184 k tokens of KV demand, ~5× the 37 k pool.
  - **Window B** (start 1 973 400 s): many short answers at ~2.5 req/s (prompt mean 834, output mean 382 tokens);
    the 180 s prefix holds 448 requests.
- Formal fixtures: the **180 s prefixes at original trace timing (compression 1×)**, `winA_p180`
  (sha256 a092730bb4624473…) and `winB_p180` (398c94205a062ddb…). No compression factor from the 0.5B track was
  reused.
- Calibration (job 1926133, one rep of `sglang_chunked` and `tokenflow` per prefix): 1× already keeps the KV pool at
  90–98 % with a waiting queue, so no time compression was applied. **Caveat found afterwards:** that calibration job
  ran on a node whose GPU decoded at half speed (324 vs 644 tok/s at 12 running requests, ITL 45–57 ms vs 22–30 ms in
  the formal runs, same args, same KV pool, no foreign process). Its absolute numbers (e.g. TTFT p50 62 s) are not
  comparable with the formal runs and are kept only as calibration evidence (`results/hpc_burst_calib/`). The formal
  runs are still under real contention (below), so the 1× choice stands.

## 2. Systems
| label | configuration |
| --- | --- |
| sglang | official SGLang path, no chunked prefill |
| sglang_chunked | + chunked prefill 2048 (baseline for the deltas) |
| sglang_priority | + priority scheduling (TokenFlow's priority assignment), no offload, no `paper_v1` |
| tokenflow | official TokenFlow README configuration (`--kv-offload-policy paper_v1`, HiCache 20 GB) |
| andes2 | Track B Andes port v2 on the official tree (resource-aware victim selection, slot-saturation trigger) |

## 3. Results (3 reps each, 180 s prefixes at 1×)
Effective throughput = paper §7.1.3 definition (tokens weighted by client buffer state, 20 tok/s playback).
`decode retr.` = KV-exhaustion retractions from the server log; `prio. preempt` = per-request requeues reported by the
server minus decode retractions. Waiting/running/KV timelines: `results/hpc_burst/analysis/timeline_*.png|csv`.

**Window A (long answers, 61 requests)**
| system | eff. tok/s (±sd) | vs chunked | raw tok/s | TTFT mean / p50 / p99 (s) | rebuffer mean (s) | stalled req | decode retr. | prio. preempt | waiting max | KV max |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sglang | 144.0 ± 1.1 | −5.8 % | 539.6 | 10.1 / 1.0 / 36.2 | 0.05 | 4 | 3.0 | 0 | 9 | 0.89 |
| sglang_chunked | 152.9 ± 1.2 | 0 | 546.0 | 8.1 / 0.7 / 33.7 | 0.21 | 27 | 6.3 | 0 | 9 | 0.88 |
| sglang_priority | 171.5 ± 1.2 | +12.1 % | 548.2 | 4.3 / 0.6 / 27.8 | 1.10 | 38 | 15.3 | 0 | 9 | 0.92 |
| **tokenflow** | **172.4 ± 1.4** | **+12.7 %** | 541.8 | 3.9 / 0.7 / 27.7 | 1.65 | 40 | 17.3 | **0** | 10 | 0.93 |
| andes2 | 173.8 ± 1.1 | +13.6 % | 544.7 | 3.7 / 0.7 / 32.9 | 1.46 | 42 | 15.3 | 0 | 10 | 0.92 |

**Window B (many short answers, 448 requests)**
| system | eff. tok/s (±sd) | vs chunked | raw tok/s | TTFT mean / p50 / p99 (s) | rebuffer mean (s) | stalled req | decode retr. | prio. preempt | waiting max | KV max |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sglang | 296.3 ± 0.7 | +0.5 % | 828.2 | 3.6 / 1.7 / 14.8 | 0.17 | 68 | 5.3 | 0 | 37 | 0.97 |
| sglang_chunked | 295.0 ± 1.7 | 0 | 826.2 | 3.4 / 1.5 / 14.8 | 0.39 | 205 | 6.3 | 0 | 35 | 0.98 |
| sglang_priority | 297.5 ± 2.6 | +0.9 % | 827.2 | 3.4 / 1.5 / 14.7 | 0.41 | 217 | 8.3 | 0 | 34 | 0.97 |
| **tokenflow** | **313.4 ± 1.6** | **+6.3 %** | 818.1 | 4.1 / 1.9 / 16.1 | 0.53 | 228 | 9.7 | **0** | 42 | 0.98 |
| andes2 | 321.5 ± 4.6 | +9.0 % | 839.4 | 3.9 / 1.2 / 30.0 | 0.54 | 232 | 8.7 | 1.7 | 46 | 0.98 |

One request of `sglang_chunked` winB rep 2 failed with a client transport error (0 tokens, server healthy); the run
is kept (447/448) and the failure counted.

**Same-node control** (job 1926602, node `wqd10nba07g2`, 1 rep each, tag `samenode`; KV 37 215, no foreign GPU use)
| window | system | eff. tok/s | vs chunked | raw tok/s | TTFT mean / p99 (s) | rebuffer mean (s) | decode retr. | prio. preempt |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| A | sglang_chunked | 154.5 | 0 | 549.1 | 8.3 / 34.3 | 0.18 | 7 | 0 |
| A | sglang_priority | 171.5 | +11.0 % | 544.0 | 4.3 / 27.4 | 1.31 | 17 | 0 |
| A | tokenflow | 168.9 | +9.3 % | 536.0 | 4.4 / 29.5 | 1.46 | 15 | 0 |
| B | sglang_chunked | 316.3 | 0 | 824.8 | 3.8 / 16.3 | 0.42 | 5 | 0 |
| B | sglang_priority | 317.0 | +0.3 % | 820.8 | 4.0 / 16.5 | 0.45 | 9 | 0 |
| B | tokenflow | 367.6 | +16.2 % | 797.7 | 5.5 / 18.7 | 0.51 | 6 | 0 |

The control keeps every ordering of the formal matrix (A: priority-only ≥ TokenFlow ≫ chunked; B: TokenFlow ≫
priority-only ≈ chunked; zero priority preemptions by TokenFlow). The window-B magnitudes are node-sensitive: the
same `sglang_chunked` configuration gives 295.0 ± 1.7 on `wqd10nba06g2` and 316.3 on `wqd10nba07g2` (+7 %), with
equal raw throughput. Cross-node differences on window B below ~7 % are therefore not interpretable; the reported
window-B TokenFlow gain is **+6 % (cross-node) to +16 % (same node)**.

## 4. Reading
1. **Real contention is present at 1×.** KV usage reaches 0.88–0.98 in every system, the scheduler queue holds up to
   9–10 (A) and 34–46 (B) waiting requests, and every system retracts running requests on KV exhaustion (3–17 per
   run). This is the regime of paper Fig. 12–15.
2. **TokenFlow beats chunked SGLang on both windows (+12.7 % A, +6.3 % B; same-node control +9.3 % / +16.2 %)**, the same direction as the paper, at a
   smaller magnitude. Raw throughput is unchanged or slightly lower (−0.8 % A, −1.0 % B): the gain is in *when*
   tokens are delivered, not how many.
3. **On window A the gain is entirely priority scheduling.** `sglang_priority` (no offload, no buffer policy) is
   within 0.5 % of TokenFlow (171.5 vs 172.4, inside one sd), with the same TTFT. This matches the Stage 4 finding
   on the synthetic bursts.
4. **On window B TokenFlow is clearly above priority-only** (+5 % cross-node, +16 % on the same node), while
   priority-only gives nothing over chunked SGLang. TTFT and rebuffering are slightly *worse* and raw throughput is
   1.0–3.3 % lower, so the gain comes from the order in which decode slots go to streams (TokenFlow's priorities favour
   streams whose client buffers are low), not from faster first tokens. This is the first workload in our 8B
   runs where TokenFlow's buffer-aware priorities, and not priority scheduling as such, carry the gain.
5. **TokenFlow made zero priority preemptions in all 6 runs** although the queue was long and KV was full. All its
   requeues are ordinary decode retractions (more than chunked SGLang: 17 vs 6 on A). This confirms issues I1/I2 on a
   public trace: the official `paper_v1` never preempts by buffer, and admission under memory pressure does not
   try preemption.
6. **Track B's Andes v2 port is the best system in the cross-node matrix** (+13.6 % A, +9.0 % B, i.e. +0.8 % and
   +2.6 % over TokenFlow on the same node as TokenFlow; not in the same-node control),
   and it is the only system that preempts by priority on window B (5 preemptions in 3 runs). Its winB spread is the
   largest (sd 4.6) and its TTFT p99 is the worst (30 s): it trades tail TTFT for buffer-aware decode ordering.
7. Paper claims not reproduced at this scale: the large TTFT and rebuffering reductions of Fig. 13–15. TokenFlow's
   mean TTFT drops only on window A (8.1 → 3.9 s, as priority-only does), and rebuffering is *higher* than chunked
   SGLang on both windows.

## 5. Validity notes
- Systems ran in two jobs on two nodes. TokenFlow and Andes v2 ran on `wqd10naf05g3`, the three SGLang variants on
  `wqd10nba06g2`, both full 24 GB 4090s with KV 37 215. Decode speed at 12 running requests: 640.4–640.7 vs
  644.4–644.9 tok/s (−0.6 %). TokenFlow vs Andes v2 is a same-node comparison; TokenFlow vs the SGLang variants is
  cross-node and was checked by the same-node control (orderings hold, window-B magnitudes differ, see §3).
- Invalid or cancelled attempts are kept outside the formal set, with the reason recorded:
  - `hpc_calib_INVALID_job1926086`: a leftover server answered on the port.
  - `hpc_burst_CANCELLED_1926254_5`: two jobs on the same node and port.
  - `hpc_burst_INVALID_kv31819_1926271`: a 23 GB node.
  - Job 1926609: a 23 GB node; the KV guard aborted it before any run.
- Fixture sha256, schedule sha256, server args, node, GPU name and KV pool are recorded in each run's `meta.json`.

## 6. Files
- `results/hpc_burst/runs/`: compacted runs, 30 formal + 6 same-node control; per-token timing, server-log segment, monitor, meta.
- `results/hpc_burst/analysis/`: `summary.md|csv`, `run_metrics.csv`, `request_metrics.csv`, `timeline_*`.
- `results/hpc_burst_calib/`: calibration runs and the Andes v2 directed check.
- Scripts: `scripts/burstgpt_block.sh` (server + replay + monitors) and `scripts/burstgpt_analyze.py`;
  job driver `env/hpc/track_a_hpc_final.sh` (MODE=burst).
- Raw originals: `data_raw_track_a/` outside Git, with SHA256 (see `results/RAW_DATA_LOCATION.md`).
