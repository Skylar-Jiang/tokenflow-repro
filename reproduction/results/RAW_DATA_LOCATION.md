# Full raw data location (not in this Git branch)

Git contains compact copies of every run (`results/<stage>/runs/*/requests.compact.jsonl.gz`, `summary.compact.json`,
meta, monitor, logs). The compact copies drop only generated text and duplicated per-request arrays; all timing data
needed by `scripts/analyze_runs.py` is kept (verified: recomputed metrics are identical for all 48 Stage-4 runs).
Compact copies: `results/stage4/runs/` (90 runs), `results/stage5/runs/`, `results/stage6/runs/` (26 runs).

Full originals (with generated text):
- **Private GitHub archive** `https://github.com/Skylar-Jiang/tokenflow-repro-archive` (pushed and verified
  2026-12-01 by a fresh clone: all SHA256 sums pass, tree byte-identical to the former local copy):
  - `data_raw/final/{raw,raw_ext,processed,processed_ext,figures}` — Stage 4 + ablation + Stage 6
    (SHA256: `data_raw/SHA256SUMS_final.txt`)
  - `data_raw/stage5_raw/` — Stage-5 traces (SHA256: `data_raw/SHA256SUMS_stage5.txt`)
  - `data_raw/stage4_raw_contaminated_gpu_shared_20261201/` — discarded runs (kept for transparency)
  - `hpc_relay_scripts/` — helper scripts used to stage files to the Paratera HPC
  The former local copy `D:\2026fall\os\paper\data_raw\` was deleted after verification.
- lab server 10.137.144.34: `~/tokenflow-repro/results/raw`, `results/stage5`, `results/raw_ext`
