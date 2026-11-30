#!/usr/bin/env bash
# Stage 2 small-model benchmark pipeline check (Qwen2.5-0.5B, low cost).
# KV pool capped at 8000 tokens so that 16 concurrent 512+512 requests create real memory pressure.
set -uo pipefail
R="${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow/reproduction"
export MODEL_NAME=Qwen2.5-0.5B-Instruct MODEL_PATH=${REPRO_ROOT:-$HOME/tokenflow-repro}/models/Qwen2.5-0.5B-Instruct
export MEM_FRAC=0.3 MAX_TOTAL_TOKENS=8000 HICACHE_SIZE_GB=4 MAX_RUNNING=64
export RAW_DIR=${REPRO_ROOT:-$HOME/tokenflow-repro}/results/stage2/raw RUN_PREFIX=stage2__ WARMUP_PROMPTS=4
for n in ${CONCS:-1 4 8 16}; do
  for s in ${SYSTEMS:-sglang tokenflow}; do
    NUM_PROMPTS=$n bash "$R/scripts/run_experiment.sh" "$s" mini_burst 0 "n$n" 2>&1 | tail -3
  done
done
