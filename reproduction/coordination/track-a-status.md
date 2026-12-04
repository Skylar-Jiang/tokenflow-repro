# Track A status (RTX 4090, native Linux, Llama-3-8B-Instruct BF16)

Owner: Track A. Branch: `repro/track-a-4090` (never force-pushed; `main` untouched).
Track B (RTX 5060 Laptop / WSL2 / Qwen2.5-0.5B) works on `repro/track-b-development`.
This file is edited by Track A only; Track B keeps its own file in this directory.
Last update: 2026-12-05.

## Rules followed
- 8B / RTX 4090 results are never mixed with 0.5B / WSL2 results; every table states model, GPU, KV budget.
- Official TokenFlow (`--kv-offload-policy paper_v1`, README configuration) and modified variants are labelled separately.
- Trace hooks (`SGLANG_REPRO_TRACE_FILE`) only in mechanism runs, never in performance runs.
- Track B code is used unmodified (scripts copied from `integration/rtx5060-full-20261203/`), never re-implemented.

## Completed
| Task | Result | Location | Commit |
| --- | --- | --- | --- |
| Fig. 16/17 matrix, 8B, lab (24 GB-equivalent) + HPC (true 24 GB) | burst +10…32 % eff. thpt, Poisson ≈ 0; priority scheduling alone reproduces the gain | `notes/stage4_*.md`, `results/stage4`, `results/hpc4090` | `662873363` |
| Fig. 18 traces, ablations, Fig. 19/20 | see notes | `notes/stage5_mechanism.md`, `notes/stage6_results.md` | earlier |
| **P0 buffer-aware preemption check (Fig. 6-style)**, 8 systems × 3 caps × 3 reps = 72 runs | **official TokenFlow never preempts by buffer** (0 preemptions in all official/variant runs); diagnostic buffer priority reproduces Fig. 6 (8 preemptions/run, victims 18 s buffer, 0 rebuffered, late TTFT 13.8 → 0.9 s); memory-path admission never tries preemption | `notes/p0_preemption_mechanism.md`, `results/p0_fig6/` | see git log |

## Current task
P0 — Table 2 ablation on 8B (long burst, 80 × 1024/2048, 20 tok/s), running on lab GPU1 (PCIe x4):
`tokenflow_trackb` (full), `t2_nooffload`, `t2_nowritethrough`, `t2_nooverlap`, plus official `tokenflow` and
`sglang_chunked` as references, 3 reps each. Uses Track B's adaptation + host-eviction fix (unmodified scripts).
Results → `notes/table2_8b.md`.

## Queued on the lab server (GPU1, started 2026-12-05 01:58, `scripts/track_a_overnight.sh`, log `logs/overnight_1205.log`)
1. Table 2 (running) → 2. P1 Andes + same-GPU SGLang/TokenFlow references, 4 workloads × 3 reps →
3. Andes on the Fig. 6 harness → 4. P2 Fig. 19 mixed rates (3 systems × 3 reps) → 5. Fig. 22 Δt 0.5/1/1.5 s and
Fig. 23 conservativeness 1/2/20 (Track B paper-buffer TokenFlow, burst short/long × 3 reps) → 6. Track B
hysteresis / aging / combined on 8B. Guards: GPU1 ≥ 26 GB free to start, host ≥ 25 GB available per run; all servers
stopped and `/dev/shm` copies removed at the end. Results: `results/table2_gpu1`, `results/p2_gpu1`, `results/fig6_v2`.

## Findings that affect both tracks
1. `SyncCache` is only active with `SGLANG_ENABLE_SYNC_CACHE=1`. Track A's earlier "official" runs (Stage 4, HPC)
   followed the README and ran **without** it; Track B sets it everywhere. Report which mode each number uses.
2. Official policy objective ranks large-buffer requests highest → no buffer-driven preemption (issue I1).
3. Preemption is only attempted at the request-count limit, never on KV-memory exhaustion (issue I2).
4. Buffer decay / reschedule gate in scheduler ticks (47 ticks/s loaded, up to 58 k/s idle) (I3, I4).
Full list with line numbers: `notes/p0_preemption_mechanism.md` §4 (I1–I9).

## Reusable for Track B
- `scripts/fig6_client.py`, `fig6_mechanism.sh`, `fig6_analyze.py`: two-phase Fig. 6 workload with client playback
  buffer, rebuffering per victim, preempt/retract/blocked-admission counts. Works with any system function:
  `SYSTEMS="label=<system_fn>" CAPS="count memtight" bash reproduction/scripts/fig6_mechanism.sh`.
- Trace events (env-gated, commit `bc65ffaf3`): `retract`, `batch_full` (preemption attempts + outcome),
  `admit_stop` (NO_TOKEN/OTHER), `buffer` (server buffer + priorities every 10 ticks).
- `env/build_trackb_adapted.sh`: builds Track B's adapted + ablation trees from any checkout.

## Needs from Track B
1. A policy patch addressing I1 + I2 (+ I5, I6), behind an env flag, so Track A can run it on 8B with the Fig. 6
   harness and then on the Fig. 16/17 workloads. Track A will not write its own policy (diagnostic switch only).
2. The Andes adapter as a self-contained patch/system function (currently `source/andes-adapter.diff` has bare file
   names and no launcher entry) — needed for P1.
3. The BurstGPT replay tool + trace slice to use for the high-load replay (P1).

## Patches needed for later experiments
| experiment | patch | status |
| --- | --- | --- |
| Table 2 | Track B `prepare_adaptation.py` + `prepare_ablation.py` (env `SGLANG_REPRO_WRITE_BACK`, `SGLANG_REPRO_SERIAL_KV_IO`) | applied unmodified, running |
| Andes (P1) | `integration/.../source/andes-adapter.diff` | waiting for launcher-ready version |
| Fixed buffer-aware policy | to be provided by Track B | open |

## Blockers
- Paratera HPC (true 24 GB, x16) token expired; only the account owner can log in again. Lab GPU0 (x16) busy with
  another tenant, so I/O-sensitive runs currently use GPU1 (x4).

## Next
Table 2 analysis → P1 (Andes on 8B when patch ready; BurstGPT high-load replay) → P2 (Fig. 19/22/23 on 8B).
