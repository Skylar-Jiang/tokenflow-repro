#!/usr/bin/env bash
# Stage 5: traced runs (debug instrumentation ON; NOT used for performance numbers).
# cfg = system:interval:workload
#   sglang / tokenflow (official defaults, interval 5000 ticks) / tokenflow interval 50 ticks (~1-2 s under load,
#   close to the paper's 0.5-1.5 s Δt), on burst_short (Fig.18) and poisson4 (to explain the Poisson result).
set -uo pipefail
R="${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow/reproduction"
export RAW_DIR=${REPRO_ROOT:-$HOME/tokenflow-repro}/results/stage5 RUN_PREFIX=trace__ CLIENT=trace POISSON_N=${POISSON_N:-200}
export SGLANG_KV_OFFLOAD_POLICY_DEBUG_LOG=1
for cfg in ${CFGS:-"sglang::burst_short" "tokenflow::burst_short" "tokenflow:50:burst_short" "sglang::poisson4" "tokenflow::poisson4" "hicache_only::burst_short"}; do
  IFS=: read -r s iv wl <<<"$cfg"
  tag=""; [[ -n "$iv" ]] && tag="iv$iv"
  RUN_ID="trace__${wl}__${s}__r0${tag:+__$tag}"
  export SGLANG_REPRO_TRACE_FILE="$RAW_DIR/$RUN_ID/trace.jsonl"
  TF_EXTRA_ARGS="${iv:+--kv-offload-reschedule-interval $iv}" bash "$R/scripts/run_experiment.sh" "$s" "$wl" 0 "$tag" 2>&1 | grep -v Killed | tail -1
done
echo "stage5 finished $(date -Is)"
