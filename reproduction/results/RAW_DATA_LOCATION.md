# Full raw data location (not in Git)

Git contains compact copies of every run (`results/<stage>/runs/*/requests.compact.jsonl.gz`, `summary.compact.json`,
meta, monitor, logs). The compact copies drop only generated text and duplicated per-request arrays; all timing data
needed by `scripts/analyze_runs.py` is kept (verified: recomputed metrics are identical for all 48 Stage-4 runs).

Full originals (with generated text):
- this PC: `D:\2026fall\os\paper\data_raw\stage4_raw\` and `...\stage4_raw_contaminated_gpu_shared_20261201\`
  (SHA256 of every requests.jsonl / summary.jsonl: `D:\2026fall\os\paper\data_raw\SHA256SUMS_stage4.txt`)
- lab server 10.137.144.34: `~/tokenflow-repro/results/raw`, `results/stage5`, `results/raw_ext`
- Stage 5 traces: `D:\2026fall\os\paper\data_raw\stage5_raw\` (SHA256: `data_raw\SHA256SUMS_stage5.txt`)
