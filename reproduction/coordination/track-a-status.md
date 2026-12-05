# Track A status (RTX 4090, native Linux, Llama-3-8B-Instruct BF16)

Owner: Track A. Branch: `repro/track-a-4090` (never force-pushed; `main` untouched).
Track B (RTX 5060 Laptop / WSL2 / Qwen2.5-0.5B) works on `repro/track-b-development`.
This file is edited by Track A only; Track B keeps its own file in this directory.
Last update: 2026-12-05 22:00.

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
| **Table 2 ablation, 8B, clean** (GPU1 x4, KV 37225, 3 reps) | **not reproduced**: full / w/o offload / w/o write-through / w/o overlap all within ±1.5 % (253 / 250 / 255 / 253 s; paper 66 / 127 / 83 / 74 s). Host tier is used (~60 k reused tokens/run) but saves only seconds; write-back and serial-I/O switches keep the reuse. Overnight +14 % gaps were GPU-sharing artefacts | `notes/table2_8b.md`, `results/table2_clean/` | see git log |
| **Table 2 on dedicated 24 GB x16 4090** (Paratera job 1925389) | confirms lab: all ablations within −4…0 % of full (266 / 258 / 262 / 255 s); server-to-server spread ~6 % | `notes/table2_8b.md`, `results/hpc_t2/` | see git log |
| **P1 Andes on 8B** (HPC, 4 workloads × 3) | eff. vs SGLang: burst short +26 %, burst long +2 %, Poisson ≈ 0; official TokenFlow is 2.5–6.5 % above Andes everywhere | `notes/p1p2_8b.md`, `results/hpc_p2/` | see git log |
| **P2 Fig. 19 / 22 / 23 on 8B** | mixed rates: TF +27 % eff., no rate-aware differentiation; Δt 0.5–1.5 s flat; cons 20 −2…3 % | `notes/p1p2_8b.md`, `results/hpc_p2/`, `results/p2_clean/` | see git log |
| **P0 buffer-aware preemption check (Fig. 6-style)**, 8 systems × 3 caps × 3 reps = 72 runs | **official TokenFlow never preempts by buffer** (0 preemptions in all official/variant runs); diagnostic buffer priority reproduces Fig. 6 (8 preemptions/run, victims 18 s buffer, 0 rebuffered, late TTFT 13.8 → 0.9 s); memory-path admission never tries preemption | `notes/p0_preemption_mechanism.md`, `results/p0_fig6/` | see git log |

## Current task
None running. Open items: BurstGPT high-load replay (needs Track B's tool); clean cons-2 burst-long point; clean
baseline for the Track B extensions on the same platform; optional higher-pressure Table 2 variant.
HPC spend this round: jobs 1925389 + 1925390 ≈ 11.05 CNY (recorded in the shared HPC ledger `research-competitions/hpc/jobs.tsv`).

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
2. (resolved) Andes: `prepare_andes.py` builds a working tree; used unmodified.
3. The BurstGPT replay tool + trace slice to use for the high-load replay (P1).

## Patches needed for later experiments
| experiment | patch | status |
| --- | --- | --- |
| Table 2 | Track B `prepare_adaptation.py` + `prepare_ablation.py` (env `SGLANG_REPRO_WRITE_BACK`, `SGLANG_REPRO_SERIAL_KV_IO`) | applied unmodified, done |
| Andes (P1) | Track B `prepare_andes.py` + `andes_adapter.py` (built by `env/build_trackb_adapted.sh`, unmodified) | applied, `system_andes`; Fig. 6 harness done, 4-workload matrix running |
| Fixed buffer-aware policy | to be provided by Track B | open |

## Blockers
- Paratera HPC (true 24 GB, x16) token expired; only the account owner can log in again. Lab GPU0 (x16) busy with
  another tenant, so I/O-sensitive runs currently use GPU1 (x4).
- GPU1 is not exclusive either: foreign processes appear without notice (overnight until 07:13, 11:40–11:50). A
  dedicated 24 GB x16 GPU would remove both caveats.

## Next
Analyse clean Andes matrix, Fig. 19, Fig. 22/23 → P1 BurstGPT replay (needs Track B tool) → higher-pressure Table 2 variant.
