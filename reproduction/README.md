# TokenFlow (EuroSys '26) — course reproduction

Reproduction of *TokenFlow: Responsive LLM Text Streaming Serving under Request Burst via Preemptive Scheduling*
using the authors' official code (`SJTU-RTEAS/TokenFlow`, branch `tokenflow`, commit `2f2ec646a`). Everything here
lives on the branches `repro/os-course-2026fall` / `repro/track-a-4090` of the private team repo; nothing was pushed upstream.

## 1. What was done (status)

| Paper item | Status | Where |
| --- | --- | --- |
| §3–6 mechanisms ↔ code mapping, deviations | done | `notes/paper_mapping.md`, `notes/os_concepts.md` |
| Env + official install, CUDA/FlashInfer/sgl-kernel checks, `paper_v1` flags | done | `notes/environment.md`, `env/`, `logs/install/` |
| Small-model functional test (Qwen2.5-0.5B), streaming + benchmark pipeline | done | `notes/stage2_small_model.md`, `results/stage2/` |
| Controlled pipeline (A SGLang / B SGLang-chunked / C TokenFlow + controls), §7.1.3 effective throughput | done | `notes/experiment_design.md`, `scripts/` |
| **Fig. 16** RTX 4090 burst (60×512/1024, 80×1024/2048), 3 reps | done | `notes/stage4_results.md`, `results/stage4/` |
| **Fig. 17** RTX 4090 Poisson λ=2, 4 (N=200), 3 reps | done | same |
| **Fig. 18** token timelines + preemption / KV-migration evidence | done (traced runs) | `notes/stage5_mechanism.md`, `results/stage5/figs/` |
| Ablation: where does the gain come from? (priority sched. ± preemption, HiCache, active policy) | done (extra, 3 reps) | `notes/stage6_results.md` |
| Fig. 20 (20/25/30 tok/s), 3 reps | done: +32.0 / +15.7 / +22.8 % eff. thpt (paper ≈ +50 %) | `notes/stage6_results.md` |
| Fig. 19 multi-rate (40 % 15 tok/s, 60 % 20 tok/s) | done (1 rep earlier; 3 reps on dedicated 24 GB 4090): TokenFlow +27 % eff., no per-rate differentiation | `notes/p1p2_8b.md` |
| Wall-clock buffer-decay variant (our labelled modification), 3 reps | done: same as official TokenFlow | same |
| Table 2 ablation (w/o offload / write-through / overlap) | **not reproduced on 8B** (Track B switches; lab GPU1 x4 and dedicated Paratera 4090 x16): all variants within ±1.5 % of full; paper +92/+26/+12 % | `notes/table2_8b.md` |
| Fig. 22/23 (Δt, buffer conservativeness) | **partly**: Δt via interval 5000 vs 50 ticks; conservativeness flag is a **no-op** in this code | `notes/stage5_mechanism.md` |
| Andes baseline (Track B port, unmodified) | done on 8B, 4 workloads × 3: TokenFlow 2.5–6.5 % above Andes v1. Andes v2 (`10-andes.patch`): −2.4 % / −0.1 % vs TokenFlow on burst short/long (same node), +0.8 % / +2.6 % on BurstGPT; directed check shows a preemption ping-pong (10 preemptions) | `notes/p1p2_8b.md` §1, §5 |
| Fig. 22 Δt / Fig. 23 conservativeness (Track B TokenFlow) | done (HPC, clean): Δt 0.5–1.5 s flat; cons 2 −0.7…−1.5 %, cons 20 −2.9…−3.5 % eff. | `notes/p1p2_8b.md` §3, §5 |
| Track B extensions (hysteresis 150 ms / aging 4 s / combined, old `policy_ext`) | done (HPC, same-platform baseline): all within ±1.2 %, no effect, because the policy never preempts by buffer. Her newer `20-innovation.patch` not run | `notes/p1p2_8b.md` §5 |
| **Fig. 12–15 adaptation: BurstGPT public trace** (2 high-load 180 s windows at original timing, 5 systems × 3 reps, dedicated 24 GB 4090, + same-node control) | done: KV 88–98 %, real queueing. TokenFlow vs chunked SGLang +12.7 % eff. (long-answer window A; priority-only gives the same) and +6…16 % (short-answer window B; priority-only ≈ 0, so the buffer-aware priorities carry it); 0 buffer-driven preemptions; TTFT/rebuffering gains of the paper **not reproduced** | `notes/burstgpt_8b.md`, `results/hpc_burst/` |
| H200/A6000/Ascend, 32B, production traces | **not done** (hardware / traces not available) | – |
| Buffer-aware policy fix for I1/I2 (P2) | **done in round 3 (Track A): Fixed TokenFlow** (I1–I13, each with a switch, tests, diff record) | `notes/tf_fix_design.md`, §2b below |
| Table 2 on the fixed system (same node, incl. a verified load–evict-overlap switch and write-back) | done in round 3 | `notes/r3_results.md` §21 |
| **P0: buffer-aware proactive preemption (Fig. 6-style), 72 traced runs** | done: official TokenFlow never preempts by buffer (objective sign + preemption only at the request-count limit); a diagnostic buffer priority reproduces Fig. 6 | `notes/p0_preemption_mechanism.md`, `results/p0_fig6/` |
| True 24 GB RTX 4090 (Paratera HPC) replication, SGLang vs TokenFlow, 4 workloads × 3 reps | done (48 runs incl. ablation + chunked baseline): burst +13.4 % / +12.2 % eff. thpt, Poisson ≈ 0; SGLang + priority scheduling alone again matches TokenFlow | `notes/stage4_hpc4090.md` |

## 2. Key results (Llama-3-8B-Instruct bf16, RTX 4090 with a 24 GB-card KV budget, 20 tok/s, 3 reps)

| workload | TokenFlow vs SGLang: effective thpt | raw thpt | mean TTFT | P99 TTFT |
| --- | ---: | ---: | ---: | ---: |
| Burst short (60) | **+32.0 %** | +20.1 % | −17.5 % | **−37.6 %** |
| Burst long (80) | **+10.3 %** | +2.3 % | −18.7 % | **−20.7 %** |
| Poisson λ=2 (200) | −0.2 % | −0.3 % | +6.6 % | +16.3 % |
| Poisson λ=4 (200) | +2.3 % | +1.2 % | +2.0 % | +6.4 % |

Paper (RTX 4090): up to +52.9 % effective throughput / −80.2 % P99 TTFT under bursts, +82.5 % effective
throughput under Poisson. → **Burst trend reproduced (smaller magnitude), Poisson gain not reproduced.**

**Ablation (main finding):** plain SGLang with `--enable-priority-scheduling` (no HiCache, no `paper_v1`) gives the
same burst gains (+32.2 % / +12.7 % effective throughput) as TokenFlow; with priority *preemption* disabled the gain
vanishes (+1.3 %); HiCache alone gives none. The effective mechanism is the per-step `batch_is_full` reset of
SGLang's priority-preemption mode (force-enabled by `paper_v1`), which retries prefill admission every iteration. In the released
code the `paper_v1` policy almost never acts under load (reschedule gate = 5000 scheduler ticks; buffer decays
1 s per tick), and all observed preemptions are SGLang memory-pressure retractions. Hierarchical KV migration
(write-through, GPU→CPU demotion, CPU→GPU load-back on resume) does happen and is traced.

## 2b. Round 3 (2026-12-06 … 12-08): Fixed TokenFlow and independent completion on dedicated RTX 4090 (Paratera)

Everything below is a **labelled modification** (`SGLANG_TF_FIX=1`, immutable trees `tffix_<commit>`), compared on the
same node with SGLang-chunked. The official code stays the unmodified baseline. Details: `notes/r3_results.md`;
coverage: `notes/r3_coverage.md`; design and incidents (I11–I13): `notes/tf_fix_design.md`.

| workload (3 reps unless noted) | SGLang-chunked eff. tok/s | official TokenFlow | Fixed TokenFlow | + sync-evict |
|---|---|---|---|---|
| burst_short (60 × 512/1024) | 267 | +28 % | +139 % (TTFT −70 %) | +220 % |
| burst_long (80 × 1024/2048) | 241 | +10 % | +153 % (TTFT −77 %) | +164 % |
| Poisson λ = 2 / 4 (200) | 404 / 432 | +7 % / +1 % | +74 % / +69 % | +126 % / +134 % |
| BurstGPT window B, 180 s | 298 | +1.7 % | +35.8 % (P99 TTFT 14.8 → 7.2 s) | +54.5 % |
| BurstGPT window B, 20 min (1 replay each) | 256 | +17.6 % | +20.2 % (P99 TTFT 15.1 → 8.4 s) | +35.8 % |

What holds and what does not:
- **Fig. 6 / Fig. 18 mechanism reproduced with the fix**: buffer-aware preemption of large-buffer requests, resume
  from host KV, late burst admitted in ~1 s instead of ~10 s. The official code never preempts on buffer.
- **Rebuffering is the price.** Total stall time rises 1.1–9× (window B 1.1×, burst_short 9×) and more requests stall. With the paper's QoS (Eq. 2)
  the fix wins while a stall costs at most about the reading rate, and loses when stalls weigh ≥ 5×
  (`r3_results.md` §19). We do not claim a uniform QoS win.
- **Sync-evict** (our innovation) works because HiCache write-through keeps freed KV locked: without it, 95 % of the
  fix's memory-path preemptions admit nobody. Hysteresis helps only on light bursty traffic; the other variants had
  no effect.
- **Table 2 on the fix**: w/o offload −45 / −48 % (sign as in the paper); w/o load–evict overlap −2 / +3 % (switch
  verified with Nsight: overlap 10.5 → 0 ms, but there is only ~5 % of load time to save); write-back beats
  write-through (+50 % / +4 %), the opposite of the paper.
- **Reliability**:
  - Pre-I12 crashed runs are kept and marked invalid.
  - The write-back crash in the official `hiradix_cache.py` is partly root-caused (I13 a/b) and otherwise guarded
    (I13 c, fires about once per 3 runs).
  - Client-side disconnects: 3 in about 14,700 requests of the final BurstGPT runs, one of them in the baseline.
- **Fixed TokenFlow varies across nodes** (window B 365–450 tok/s, while chunked stays at 296–298), so every claim
  uses same-node comparisons.
- Round 3 used 27.7 GPU-h (≈ 70 CNY) on dedicated 24 GB RTX 4090s. Raw-data checksums: `results/r3_audit/r3_raw_sha256.txt`
  (raw data outside Git, `data_raw_track_a/`); run validity: `results/r3_audit/r3_audit_summary.md`.

## 3. Reproduce from scratch

Hardware assumed: one NVIDIA GPU with ≥ 24 GB, driver ≥ 570, ~40 GB free host RAM for the TokenFlow host pool,
~40 GB disk. All commands from the repository root on Linux.

```bash
# 0) environment (conda env 'tokenflow', Python 3.11, editable install of this tree)
bash reproduction/env/install_env.sh "$PWD" tokenflow
CUDA_VISIBLE_DEVICES=0 bash reproduction/env/check_env.sh
# 1) assets (model from ModelScope with SHA256 check; ShareGPT from hf-mirror)
export REPRO_ROOT=$(dirname "$PWD")     # expects $REPRO_ROOT/TokenFlow = this repo
bash reproduction/env/download_modelscope.sh LLM-Research/Meta-Llama-3-8B-Instruct $REPRO_ROOT/models/Meta-Llama-3-8B-Instruct
bash reproduction/env/download_assets.sh --sharegpt $REPRO_ROOT/data/ShareGPT_V3_unfiltered_cleaned_split.json
# 2) 24 GB-card KV budget (prints max_total_tokens; we used 37225)
python reproduction/scripts/calibrate_24gb.py $REPRO_ROOT/models/Meta-Llama-3-8B-Instruct 14.98 0.55
# 3) Stage-4 matrix (4 workloads × systems × 3 reps; ~3 h). On a 24 GB card set MEM_FRAC=0.833.
POISSON_N=200 SYSTEMS="sglang tokenflow sglang_chunked hicache_only" bash reproduction/scripts/stage4_run_all.sh
#    ablation systems:
POISSON_N=200 SYSTEMS="sglang_priority hicache_priority tokenflow_iv50" bash reproduction/scripts/stage4_run_all.sh
# 4) traces (Stage 5) and extensions (Stage 6)
bash reproduction/scripts/stage5_trace.sh
bash reproduction/scripts/stage6_extensions.sh
# 5) analysis + figures
python reproduction/scripts/analyze_runs.py --raw-dir $REPRO_ROOT/results/raw --out-dir reproduction/results/stage4/processed
python reproduction/scripts/summarize.py --metrics-csv reproduction/results/stage4/processed/run_metrics.csv --out-dir reproduction/results/stage4/processed
python reproduction/scripts/plot_results.py compare --metrics-csv reproduction/results/stage4/processed/run_metrics.csv --workloads burst_short burst_long --out fig16.png
```
Every run writes `meta.json` (all server/bench arguments, seed, model path, source commit), `requests.jsonl`
(per-request token timestamps), `summary.jsonl`, `monitor.csv` (1 Hz GPU/host memory), `gpu_foreign.log`
(other tenants' GPU memory), server log slice and the `paper_v1` policy dump. The analysis can be rerun directly
from the compact copies in Git (`results/stage4/runs/`), verified identical to the full raw data.

## 4. Layout
`configs/` (common / systems / workloads) · `scripts/` (runner, persistent server control, bench wrapper,
tracing client, analysis, plots) · `env/` (install, checks, downloads, HPC scripts) · `notes/` (all findings) ·
`results/` (compact raw, processed CSV, figures) · `logs/install/`. Upstream source changes: `notes/code_changes.md`.

## 5. Resources used
See `notes/resources.md`.
