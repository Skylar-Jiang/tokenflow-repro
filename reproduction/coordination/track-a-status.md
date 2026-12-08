# Track A status (RTX 4090, native Linux, Llama-3-8B-Instruct BF16)

Owner: Track A. Branch: `repro/track-a-4090` (never force-pushed; `main` untouched).
Track B (RTX 5060 Laptop / WSL2 / Qwen2.5-0.5B) works on `repro/track-b-development`.
This file is edited by Track A only; Track B keeps its own file in this directory.
Last update: 2026-12-08 02:10 (round 3 in progress; overnight job queue submitted).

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
| **P0 BurstGPT high-load replay on 8B** (paper Fig. 12–15 adaptation; Track B tools 8070c0f unmodified), 2 windows × 5 systems × 3 reps on dedicated HPC 4090s + same-node control | KV 88–98 %, queue up to 46. TokenFlow vs chunked SGLang: window A (long answers) **+12.7 %** eff., all of it from priority scheduling (priority-only +12.1 %); window B (many short answers) **+6 %…+16 %** (node-dependent), priority-only +0…1 %, i.e. buffer-aware priorities matter here. TokenFlow: **0 priority preemptions**; TTFT/rebuffering gains of Fig. 13–15 not reproduced. Andes v2 +13.6 % / +9.0 % | `notes/burstgpt_8b.md`, `results/hpc_burst/` | see git log |
| **P1 gaps** (HPC, 3 reps) | clean Fig. 23: cons 2 −0.7…−1.5 %, cons 20 −2.9…−3.5 %; hyst150 / aging4 / combined (old `policy_ext`) within ±1.2 % of the same-platform baseline (no effect, policy never preempts); Andes v2 vs TokenFlow (same node) −2.4 % / −0.1 % | `notes/p1p2_8b.md` §5, `results/hpc_p2/` | see git log |

## Round 3 (from 2026-12-07): Track A completes all remaining 4090 work independently
Instruction: Track B gets no new tasks; Track A reuses her delivered work (wall-clock buffer, `cache_preempted` insert,
host-pool fix, Andes v2, BurstGPT tools, Table 2 switches) without modifying her branch, and implements the scheduler
fix itself. Living task list and coverage matrix: `notes/r3_coverage.md`; results: `notes/r3_results.md`; fix design,
source diff and mechanism status: `notes/tf_fix_design.md`.

| Item | State |
| --- | --- |
| Fixed TokenFlow (`SGLANG_TF_FIX`, env-gated, official tree untouched on HPC; 22 CPU tests) | done; I11 leak fixed in `75c994771`; deployed blob-verified as `tffix_75c994771` (earlier trees = pre-I11) |
| Fig. 6 harness, memtight, same node | **done**: late TTFT 10.4 s (SGLang) / 9.3 s (priority) → **1.4 s**; victims resumed in time 15.7/16; KV reuse median 96.5 %; 0/72 victim outputs changed; I2 (memory-path preemption) is the decisive fix |
| Fig. 6 count / mem caps (pre-I11) | **done**: count late TTFT 10.6 → 0.76 s, all victims resumed in time; mem cap does not discriminate (all 0.36–0.38 s) |
| Fig. 6 v3 on corrected tree + Table 2 ablation on memtight | running (job 1937671) |
| §5 nsys profiling | **done**: copies 99 % physically overlapped, ≈ 22 GB/s, write-through 4.3× write-back volume; Table 2 "w/o overlap" switch does not remove overlap; upstream write_back is a no-op under SyncCache |
| Fig. 2 micro-benchmark | **done** (2 × 8 × 3): TTFT 0.4 → 37 s, ~2× reading speed, 46–63 % unread at finish |
| 20-min BurstGPT window B, 4 systems | **done**: official TF +5.1 % eff., 0 proactive preemptions; Andes +10.5 %, P99 TTFT +54 % |
| Table 1 formal: chunked + official (1937431); chunked + fix + h05 / sync / hs on corrected tree (1937714) | running / queued |
| BurstGPT A/B 180 s + Fig. 19 mixed rates: official (1937483), fix + innovations (1937691) | running |
| §7.6 overhead (timers on / off) | **done**: policy 1.49 ms / busy iteration official (6.7 % of a step), 0.46 ms fix (2.2 %) |
| Table 2 ablation on the fix (1937695), Fig. 22/23 μ and Δt sweep (1937697), Fig. 20 rates 25/30 (1937698), fix re-profile (1937699) | running / queued |
| Innovation calibration (memtight) | **done**: hysteresis −67 % preemptions at equal TTFT; combined variant rejected; sync-evict −65 % late TTFT. Frozen: h05, sync, hs |
| Innovation formal | folded into 1937714 (Table 1) and 1937691 (BurstGPT); 1937569 cancelled (pre-I11 tree) |
| QoS Eq. 1–2 with sensitivity grid | **done** (`scripts/qos_eq12.py`): ranking depends on λ, μ |
| Andes v2 ping-pong | **analysed**: 10 preemptions / 4.7 s, 17.2 k tokens recomputed, 9/10 preemptors were earlier victims |

Incidents (all recorded with cause and fix in `notes/tf_fix_design.md` §7): fix tree `72f7d1800` crashed at the first
victim resume (trace code truth-tested a tensor) → job 1937312 cancelled, its `tf_fix*` runs marked invalid on HPC;
job 1937394 failed at start (list parameter quoting). **I11:** KV-accounting leak on the memory preemption path
(server abort `memory leak detected`, jobs 1937411 and 1937620) → prefix lock fix `75c994771`; jobs on the old tree
cancelled and resubmitted, their HPC dirs marked `INVALID_preI11.txt`. Job 1937670 landed on a 23 GB node (KV guard
aborted every block) → cancelled, resubmitted with `--exclude` of both 23 GB nodes.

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

## Needs from Track B (superseded in round 3: Track B gets no new tasks; items 1 and 6 are now done by Track A)
1. A policy patch addressing I1 + I2 (+ I5, I6), behind an env flag, so Track A can run it on 8B with the Fig. 6
   harness and then on the Fig. 16/17 workloads. Track A will not write its own policy (diagnostic switch only).
2. (resolved) Andes: `prepare_andes.py` builds a working tree; used unmodified.
3. (resolved) BurstGPT replay tool (8070c0f): used unmodified with fixtures built by her `prepare.py`.
4. **Andes v2 (`10-andes.patch`, 122f7c1) ping-pong on 8B:** in the directed check (`max-running 4`) the urgent request
   enters in 0.11 s, but then victims cascade warm-3 → warm-2 → warm-1 → warm-0 → warm-2 … every ~0.5 s (10
   `andes_preempt` events, each recomputing ~1 700 tokens; her 5060 run had 2). A re-admitted incumbent can be
   chosen as the next victim immediately; some hysteresis / victim-cooldown is needed. Evidence:
   `results/hpc_burst_calib/runs/andes2_directed/`.
5. Her new `20-innovation.patch` (`SGLANG_TB_*` env) is a different implementation from the old `policy_ext`
   (`SGLANG_REPRO_HYSTERESIS_MS` / `AGING_S`) that all our 8B extension runs used. Not run on 8B yet.
6. Still open: an I1/I2 policy fix (no patch in her branch touches the `paper_v1` objective or memory-path
   preemption), so the P2 Fig. 6 verification could not be done.

## Patches needed for later experiments
| experiment | patch | status |
| --- | --- | --- |
| Table 2 | Track B `prepare_adaptation.py` + `prepare_ablation.py` (env `SGLANG_REPRO_WRITE_BACK`, `SGLANG_REPRO_SERIAL_KV_IO`) | applied unmodified, done |
| Andes (P1) | Track B `prepare_andes.py` + `andes_adapter.py` (built by `env/build_trackb_adapted.sh`, unmodified) | applied, `system_andes`; Fig. 6 harness done, 4-workload matrix running |
| Andes v2 | Track B `10-andes.patch` (122f7c1) on clean 2f2ec646a, unmodified; plus our bench-only fix 5b308c95e on `bench_serving.py` (client output saving) | done (`system_andes2`) |
| BurstGPT | Track B `trackb_tools/burstgpt` (8070c0f), unmodified | done |
| Fixed buffer-aware policy | implemented by Track A in round 3 (`python/sglang/srt/tokenflow_fix.py`), reusing Track B's wall-clock buffer semantics and `cache_preempted` insert | done |

## Blockers
None. HPC pitfalls met in the final round (all handled and recorded in the notes):
- Two `gpu_4090` jobs can land on one node, so each job derives its own server port.
- Nodes `wqd10nae09g3` and `wqd10naf06g3` expose a 23 028-MiB 4090 (KV 31 819). A KV-pool guard aborts such runs,
  and the nodes are excluded.
- One job's node decoded at half speed (calibration job 1926133). Its data is used for calibration only.
- Effective throughput on BurstGPT window B differs by ~7 % between nodes for the same config, so compare on one node.

## Final batch (2026-12-08) — round 3 complete
All round-3 jobs are finished and no GPU job is left.
- Results: `notes/r3_results.md` §16–22; coverage: `notes/r3_coverage.md`; README §2b.
- Run validity and raw checksums: `results/r3_audit/`.
- New in the final batch:
  - Fig. 18/22/23 timelines;
  - load–evict overlap measured (≈ 5 % of load time) and a verified serial switch;
  - QoS trade-off;
  - window B on one node (fix +35.8 %, sync +54.5 %);
  - 20-min BurstGPT with the fix (fix +20.2 %, sync +35.8 %, stable);
  - Table 2 on the fix, complete (w/o offload −45/−48 %, w/o overlap ±3 %, write-back +50/+4 %);
  - write-back crash: I13 a/b root cause plus guard c.
- Cost: final batch 4.02 GPU-h ≈ 10.1 CNY; round 3 in total 27.7 GPU-h ≈ 70 CNY.

## Next
Nothing scheduled. Possible follow-ups:
- root cause of the second stale-host-leaf source in the official HiCache;
- repeated 20-min replays (one each so far).
