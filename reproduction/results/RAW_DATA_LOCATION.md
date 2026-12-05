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

Track A final round (2026-12-05/06), full originals outside Git in `D:\2026fall\os\paper\data_raw_track_a\`
(SHA256 in `SHA256SUMS.txt` there; copies also remain on the Paratera HPC under `/data/run01/scxn595/tokenflow-repro/`):
| archive | content | sha256 |
| --- | --- | --- |
| `table2_clean_1205.tgz` | lab Table 2 clean runs | `4e1b135b…` |
| `hpc_trackA_1205.tgz` | HPC Table 2 + Andes v1 / Fig. 19 / Δt (jobs 1925389/1925390) | `e627abc9…` |
| `lab_p2_clean_1205.tgz` | lab conservativeness runs | `28d05463…` |
| `hpc_burst_calib_1205.tgz` | BurstGPT calibration + Andes v2 directed (job 1926133) and invalid job 1926086 | `27ac777d…` |
| `p1_1206.tgz` | `results/hpc_p2` incl. cons2/cons20/hyst150/aging4/combined/andes2 (job 1926088) | `f5b6aaff…` |
| `burst_1206.tgz` | BurstGPT formal matrix, 30 runs (jobs 1926263/1926279) | `63c7ad3f…` |
| `ctl_1206.tgz` | same-node BurstGPT control (1926602) + Andes v2 benchfix/pair (1926633) | `6153080d…` |
