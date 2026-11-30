#!/usr/bin/env bash
# Stage 2 pressure test with the small model: 64 x (512 in, 1024 out) burst, KV pool capped at 8000 tokens
# (~5 concurrent requests fit), so scheduling/preemption decisions matter. Uses the tracing client to record
# per-request retractions (= preemptions) and cached tokens. Policy debug log on.
set -uo pipefail
R="${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow/reproduction"
export MODEL_NAME=Qwen2.5-0.5B-Instruct MODEL_PATH=${REPRO_ROOT:-$HOME/tokenflow-repro}/models/Qwen2.5-0.5B-Instruct
export MEM_FRAC=0.3 MAX_TOTAL_TOKENS=8000 HICACHE_SIZE_GB=4 MAX_RUNNING=64
export RAW_DIR=${REPRO_ROOT:-$HOME/tokenflow-repro}/results/stage2/raw RUN_PREFIX=stage2__ WARMUP_PROMPTS=4 CLIENT=trace
export SGLANG_KV_OFFLOAD_POLICY_DEBUG_LOG=1
bash "$R/scripts/run_experiment.sh" sglang mini_pressure 0 2>&1 | tail -2
for iv in ${INTERVALS:-5000 1000 100}; do
  TF_EXTRA_ARGS="--kv-offload-reschedule-interval $iv" bash "$R/scripts/run_experiment.sh" tokenflow mini_pressure 0 "iv$iv" 2>&1 | tail -2
done
