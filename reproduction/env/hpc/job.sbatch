#!/bin/bash
# Generic single-RTX-4090 job for the TokenFlow reproduction (adapted from D:\research-competitions\hpc\gpu4090.sbatch).
# Memory: the cluster rejects explicit --mem; a gpu_4090 card comes with 6 CPU / 60000M RAM (observed in sacct).
# Python: the lab server's working conda env shipped as a tarball (compute nodes have no internet, login node is
# throttled) -> $REPRO_ROOT/env ; sglang is imported from the uploaded TokenFlow source via PYTHONPATH.
#SBATCH --job-name=tokenflow-repro
#SBATCH --partition=gpu_4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export REPRO_ROOT=/data/run01/scxn595/tokenflow-repro
export ENV_PREFIX=$REPRO_ROOT/env PYTHONPATH=$REPRO_ROOT/TokenFlow/python
# FlashInfer / sgl-kernel / HiCache kernels are JIT-compiled with nvcc; the compute nodes have no CUDA toolkit, so a
# trimmed copy of the lab server's CUDA 12.4 (the toolkit used for the lab JIT builds) is shipped as cuda-12.4-min.
export CUDA_HOME=$REPRO_ROOT/cuda-12.4-min CUDA_PATH=$REPRO_ROOT/cuda-12.4-min
export PATH="$ENV_PREFIX/bin:$CUDA_HOME/bin:$PATH" HICACHE_SIZE_GB=${HICACHE_SIZE_GB:-32}
export RAW_DIR=${RAW_DIR:-$REPRO_ROOT/results/raw_hpc4090}
# no internet on compute nodes: the bench client would otherwise hang on Hugging Face Hub lookups
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
# True 24 GB RTX 4090: SGLang's own default for this card (measured in job 1903726): mem_fraction_static=0.847,
# KV pool 37,215 tokens (lab emulation used 37,225). GPU guard threshold lowered for a 24 GB card.
export MEM_FRAC=${MEM_FRAC:-0.847} MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-37215} GPU_MIN_FREE_START=${GPU_MIN_FREE_START:-20000}
printf 'job=%s node=%s start=%s cmd=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(date -Is)" "$*"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"; nvidia-smi -L
# Only one GPU visible to this job -> address it as index 0 for both nvidia-smi and CUDA; otherwise keep Slurm's id.
if [[ $(nvidia-smi -L | wc -l) -eq 1 ]]; then export GPU_ID=0; else export GPU_ID=${CUDA_VISIBLE_DEVICES:-0}; fi
echo "GPU_ID=$GPU_ID"
nvidia-smi --query-gpu=name,memory.total,memory.used,pcie.link.gen.max,pcie.link.width.max --format=csv
"$@"
rc=$?
printf 'job=%s end=%s rc=%s\n' "$SLURM_JOB_ID" "$(date -Is)" "$rc"
exit $rc
