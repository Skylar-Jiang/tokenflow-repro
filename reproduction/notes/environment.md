# Runtime environment (Stage 1)

Built 2026-11-30 on `10.137.144.34`, isolated conda env `~/miniconda3/envs/tokenflow` (no system CUDA,
no other env touched). Scripts: `reproduction/env/install_env.sh`, `check_env.sh`,
`download_modelscope.sh`, `download_assets.sh`. Logs: `reproduction/logs/install/`.

## Versions (from `logs/install/check_env.log`, full list in `env/pip_freeze.txt`)

| Component | Version | Note |
| --- | --- | --- |
| Python | 3.11.18 (conda-forge) | pyproject requires >= 3.10 |
| torch | 2.9.1+cu128 (CUDA 12.8, cuDNN 9.10.2) | pinned by pyproject |
| sglang | 0.5.10.dev0+tokenflow, **editable from the TokenFlow tree** (`.../TokenFlow/python/sglang`) | version string set via `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG` because the tarball has no `.git` |
| flashinfer_python / cubin | 0.6.6 | pinned |
| sglang-kernel | 0.4.0 | pinned; works on sm_89 (`rmsnorm` smoke ok) |
| transformers | 5.3.0 | pinned |
| triton | 3.5.1 | from torch |
| flash-attn-4 | 4.0.0b41 | pyproject only says `>=4.0.0b4`; latest beta resolved (not used by the flashinfer backend we run) |
| NVIDIA driver | 580.82.07 (CUDA 13.0 capable) | system, unchanged |

GPU check (CUDA_VISIBLE_DEVICES=0): RTX 4090 47.4 GiB, sm_89; bf16 4096² matmul 59 TFLOPS;
pinned H2D 19.0 GB/s, D2H 18.9 GB/s (PCIe Gen4 x16); pinned small tensor → CUDA ok.
`ulimit -l` = 16463380 KiB. HiCache uses pinned host memory; `--hicache-size 4` allocated without issue.

## Install deviations / problems and fixes

1. **GitHub unreachable from the lab server** (`git clone` timed out). Source shipped as `git archive` of
   the reproduction branch over SFTP; `REPRO_SRC_COMMIT` records the commit.
2. **pypi.org ~3 KB/s** from the lab network; Tsinghua mirror ~1.5 MB/s; Huawei Cloud mirror ~13 MB/s → used
   `PIP_INDEX_URL=https://repo.huaweicloud.com/repository/pypi/simple`.
3. README installs `python[all]`; `[all]` = diffusion + tracing extras, irrelevant for text serving → installed
   the base package only.
4. Anaconda `defaults` channel avoided (ToS prompt); env created from conda-forge.
5. Model download: hf-mirror LFS ≈ 0.3 MB/s; **ModelScope** `LLM-Research/Meta-Llama-3-8B-Instruct` ≈ 3–9 MB/s.
   ModelScope's SHA256 of all four safetensors shards equals the SHA256 published by the HF re-upload
   `NousResearch/Meta-Llama-3-8B-Instruct`; every downloaded file is verified against the ModelScope manifest
   (`models/<name>/SHA256_MANIFEST.txt`). Meta's own HF repo is gated (403) and masks its LFS hashes, so
   identity with Meta's HF copy cannot be checked directly; ModelScope `LLM-Research` is Meta's official mirror there.
6. ShareGPT (`ShareGPT_V3_unfiltered_cleaned_split.json`, 672,837,942 B,
   sha256 `35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4`) from hf-mirror; download stalled once and was resumed.

## Server-side checks

- `python -m sglang.launch_server --help` lists `--kv-offload-policy {default,paper_v1}` and all
  `--kv-offload-*` flags, `--enable-hierarchical-cache`, `--hicache-size`, `--hicache-write-policy`.
- With `--kv-offload-policy paper_v1` the log prints `[KV Offload Policy] ...` (when
  `SGLANG_KV_OFFLOAD_POLICY_DEBUG_LOG=1`), the host pool line `Allocating 4.00 GB host memory for hierarchical KV cache`,
  and `candidate_map.jsonl` is written into the server CWD → the paper_v1 path is really active.

## Implicit configuration differences discovered (TokenFlow vs plain SGLang)

| Setting | plain SGLang | TokenFlow (`--enable-hierarchical-cache --kv-offload-policy paper_v1`) | Our handling |
| --- | --- | --- | --- |
| piecewise CUDA graph (prefill) | enabled | **forced off** (`disable_piecewise_cuda_graph=True`) | disable for all systems (`--disable-piecewise-cuda-graph`) |
| decode CUDA graph | on | on | same |
| priority scheduling / preemption | off | forced on inside the scheduler (server_args still prints False) | inherent to TokenFlow |
| hicache write policy | n/a | `write_through` (HiCache default; SyncCache would force it but is off unless `SGLANG_ENABLE_SYNC_CACHE=1`, not set in our runs) | inherent |
| radix cache | on | on (required) | same |
| defaults on the 48 GB card | chunked_prefill 4096, cuda_graph_max_bs 32 | same | pin `--chunked-prefill-size 2048` (B, C) / `-1` (A) and `--cuda-graph-max-bs 24` = 24 GB-card defaults |

## Emulating the paper's 24 GB RTX 4090 on a 48 GB RTX 4090

`scripts/calibrate_24gb.py` runs SGLang's own memory heuristic for `gpu_mem=24564 MiB`: chunked_prefill 2048,
cuda_graph_max_bs 24, `mem_fraction_static=0.833`. The KV pool on a 24 GB card is then
`(24 GiB − ctx − weights) − 24 GiB·(1−0.833)`; we pass that token count as `--max-total-tokens` on the 48 GB card
(value recorded in `configs/common.env` / `notes/experiment_design.md`). Compute/bandwidth are the same AD102 chip;
only capacity differs.
