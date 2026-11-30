# Hardware inventory (surveyed 2026-11-30)

## Summary / decision

| Resource | GPU | Status | Role in this reproduction |
| --- | --- | --- | --- |
| Lab server `10.137.144.34` (shared) | 2× RTX 4090 **48 GB** variant (AD102, sm_89) | GPU0 idle (≈0.4–0.5 GB used by another user's process, 0 % util, PCIe Gen4 **x16**); GPU1 busy (jlj's other project, PCIe x4) | **Main platform.** GPU0 only (`CUDA_VISIBLE_DEVICES=0`). Same architecture as paper's RTX 4090; KV budget is capped to emulate a 24 GB card (see below). |
| Lab server `10.137.144.107` (shared) | 2× RTX 3090 24 GB (sm_86) | GPU0 idle; disk `/data/code` 100 % full (9.7 GB free) | Not used (no disk room for a ~20 GB environment + model). |
| Local laptop | RTX 4060 Laptop 8 GB (WDDM, also drives the display) | Driver 552.46 (CUDA 12.4); 31.5 GB RAM; Intel Core Ultra 7 155H | CPU-only work: paper reading, analysis, plotting, Git. Too small / wrong driver for torch 2.9.1 cu128; not used for GPU runs. |
| Paratera HPC `scxn595@bscc-n56r5` (personal, **billed**) | RTX 4090 24 GB (`gpu_4090`, 2.52 CNY/card-h), RTX 5090 (`gpu_5090`, 3.60 CNY/card-h) | Reachable; at probe time 2 free 4090 cards, 0 free 5090; no jobs of ours queued | Reserve only. Not used unless the shared 4090 becomes unavailable or a true-24 GB confirmation run is explicitly approved. |

## 10.137.144.34 (main)

- Hostname `ubuntu-System-Product-Name`, Ubuntu 22.04.5, CPU Intel i9-14900KF (32 threads, 1 socket, 1 NUMA node).
- RAM 125 GiB total, ≈105 GiB available at probe time (18 GiB used by others, 81 GiB page cache).
- Driver 580.82.07 (CUDA 13.0 capable) → can run torch 2.9.1+cu128 wheels.
- `nvidia-smi topo -m`: GPU0–GPU1 `PHB`, CPU affinity 0-31, NUMA 0.
- PCIe: GPU0 max Gen4 x16 (idle shows Gen1 due to power state); GPU1 Gen4 **x4** → GPU0 is the right card for KV offload experiments (PCIe bandwidth matters for TokenFlow).
- Memory: 49140 MiB per GPU. Paper RTX 4090 = 24 GiB. To emulate the paper's KV-cache budget we will set
  `--mem-fraction-static` so that weights + KV pool ≈ what a 24 GB card would hold (decided in Stage 2/3 and recorded in `configs/`).
- `ulimit -l` (memlock) = 16463380 KiB ≈ 15.7 GiB. Pinned host KV cache via `cudaHostAlloc` is not limited by RLIMIT_MEMLOCK, but `cudaHostRegister` paths may be; will be checked when allocating `--hicache-size`.
- Not in `docker` group → no Docker; use conda env under `~/miniconda3` (conda 26.1.1). Existing envs (asr-protocol-audit, gdmsr*, hccl-cross, kvcomp, legup124, url) are left untouched.
- System CUDA toolkits in `/usr/local/cuda-11.8`, `/usr/local/cuda-12.4` (not modified; pip wheels bring their own CUDA runtime).
- `gpustat` installed at `/usr/bin/gpustat`.
- Disk: `/home` 7.3 TB, 96 % used, 309 GB free → env (~15 GB) + one 8B model (~16 GB) fits; keep a single model at a time.
- Network: pypi.org, hf-mirror.com, huggingface.co reachable (HTTP 200).
- HF cache `~/.cache/huggingface`: only metadata (1.5 MB), no model weights cached.

## 10.137.144.107

- 2× RTX 3090 24 GB, NUMA-split (GPU0 node0, GPU1 node1, topology `SYS`), 251 GiB RAM, driver 580.178.04.
- `/data/code` 7.3 TB, 100 % used, **9.7 GB free** → unusable for this task.

## Shared-resource rules applied

- Run `gpustat` before every GPU session; use only GPU0 of `.34` via `CUDA_VISIBLE_DEVICES=0`.
- Stop the run if GPU0 gets another heavy tenant, or if memory growth would exceed the plan.
- Host KV cache (`--hicache-size`) starts small (≤ 8 GiB) and is raised only while `free -g` shows ample headroom; never exceed ~40 GiB on this shared host.
- All servers launched by this task are killed at the end of each session (PID files under `~/tokenflow-repro/run/`).
- No other users' files inspected; work only under `/home/jlj/tokenflow-repro`.
