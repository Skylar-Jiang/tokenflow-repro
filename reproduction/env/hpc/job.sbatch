#!/bin/bash
# Generic single-RTX-4090 job for the TokenFlow reproduction (adapted from D:\research-competitions\hpc\gpu4090.sbatch).
# Memory: 6 CPU x ~9.6 GB; TokenFlow's pinned host KV pool (24 GiB on HPC) + server + client must fit the cgroup.
#SBATCH --job-name=tokenflow-repro
#SBATCH --partition=gpu_4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=58000M
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export REPRO_ROOT=/data/home/scxn595/projects/tokenflow-repro ENV_PREFIX=/data/home/scxn595/projects/tokenflow-repro/venv
export PATH="$ENV_PREFIX/bin:$PATH" GPU_ID=${CUDA_VISIBLE_DEVICES:-0} HICACHE_SIZE_GB=${HICACHE_SIZE_GB:-24}
printf 'job=%s node=%s start=%s cmd=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(date -Is)" "$*"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
"$@"
rc=$?
printf 'job=%s end=%s rc=%s\n' "$SLURM_JOB_ID" "$(date -Is)" "$rc"
exit $rc
