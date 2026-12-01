# Resources used (2026-11-30 → 2026-12-01)

## Shared lab server 10.137.144.34 (free)
| period (CST) | what | GPU | GPU memory | host memory |
| --- | --- | --- | --- | --- |
| 11-30 22:14–22:43 | env check, Stage 2 (Qwen2.5-0.5B) | GPU0 | ≤ 3 GB | ≤ 8.5 GB RSS (4 GiB pinned pool) |
| 22:45–23:20 | calibration + Stage 3 pilot | GPU0 | ≤ 23 GB | ≤ 36 GB RSS (32 GiB pinned) |
| 23:20–23:47 | aborted Poisson pilots (disk contention) | GPU0 | – | – |
| 23:47–00:57 | first Stage-4 attempt — **discarded** (shared GPU0 with another training job) | GPU0 | ≤ 36 GB | ≤ 9 GB |
| 12-01 02:23–08:50 | Stage 4 (48 runs), Stage 5 traces (6), ablation (42), extensions (26) | GPU0 | 22–36 GB of 48 GB (KV pool fixed at 37,225 tokens) | ≤ 36 GB RSS + up to 27 GB in `/dev/shm` (model + env copies; removed 08:55) |

≈ 8.7 GPU-hours on GPU0 in total. During all kept runs no foreign GPU process was present, except 2 flagged
ablation runs. All servers stopped and `/dev/shm/jlj_tokenflow` deleted at 08:55; ~18 GB remains on disk in
`~/tokenflow-repro` (env, model, results) — can be deleted when no longer needed.

## Personal HPC (Paratera BSCC-N56R5, RTX 4090 24 GB, 2.52 CNY/card-h)
| job | purpose | limit | max cost | actual |
| --- | --- | --- | --- | --- |
| 1903402 | setup (failed: compute nodes have no internet) | 1:30 | 3.78 | 00:03:03 → 0.13 CNY |
| 1903726 | env check / real-24 GB calibration | 0:45 | 1.89 | **unknown**: papp_cloud token expired right after submission; bounded by the 45-min limit (≤ 1.89 CNY) |

Registered in `D:\research-competitions\hpc\jobs.tsv`. Staged on HPC (kept for a later true-24 GB run):
`/data/run01/scxn595/tokenflow-repro/` (model 15 GB, env tarball 12 GB, ShareGPT, source).
Learned: `/data/home/scxn595` has a 1 GB quota; GPU jobs get 6 CPU / 60 000 MB RAM and must not pass `--mem`;
compute nodes have no internet; the login node's internet is throttled (large downloads stall).

## This PC
`D:\2026fall\os\paper\data_raw\` (≈ 0.9 GB full raw results), `D:\2026fall\os\paper\hpc_stage\` (≈ 28 GB: model,
env tarball, ShareGPT — only needed for the HPC upload, can be deleted).
