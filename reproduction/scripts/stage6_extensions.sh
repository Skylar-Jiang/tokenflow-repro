#!/usr/bin/env bash
# Stage 6 (optional extensions), persistent server per (system, config), memory-only GPU guard.
#  A. Fig.20: burst_short at 25 and 30 tok/s (sglang vs tokenflow), 3 reps each
#  B. Fig.19: mixed-rate burst_short (40% 15 tok/s, 60% 20 tok/s) with the tracing client, 1 rep each
#  C. variant: tokenflow_wallclock (wall-clock buffer decay, Δt = 1000 ms) on the 4 Stage-4 workloads, 3 reps
set -uo pipefail
R="${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow/reproduction"
export RAW_DIR=${RAW_DIR:-${REPRO_ROOT:-$HOME/tokenflow-repro}/results/raw_ext} RUN_PREFIX=""
unset SGLANG_REPRO_TRACE_FILE SGLANG_KV_OFFLOAD_POLICY_DEBUG_LOG
mkdir -p "$RAW_DIR/_servers"
run_block() {  # system tag "workloads" "reps" [extra env assignments...]
  local s=$1 tag=$2 wls=$3 reps=$4
  local free_mib; free_mib=$(nvidia-smi -i "${GPU_ID:-0}" --query-gpu=memory.free --format=csv,noheader,nounits)
  (( free_mib < ${GPU_MIN_FREE_START:-30000} )) && { echo "GPU free ${free_mib} MiB too low -> skip $s $tag"; return; }
  local SD="$RAW_DIR/_servers/${s}_${tag}_$(date +%H%M%S)"
  echo "[$(date -Is)] start server $s $tag"
  bash "$R/scripts/server_ctl.sh" start "$s" "$SD" || { bash "$R/scripts/server_ctl.sh" stop "$SD"; return; }
  for wl in $wls; do for rep in $reps; do
    free_mib=$(nvidia-smi -i "${GPU_ID:-0}" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free_mib < 4000 )) && { echo "headroom ${free_mib} MiB -> stop"; break 2; }
    EXTERNAL_SERVER_DIR="$SD" bash "$R/scripts/run_experiment.sh" "$s" "$wl" "$rep" "$tag" 2>&1 | tail -1
  done; done
  bash "$R/scripts/server_ctl.sh" stop "$SD"; gzip -f "$SD/server.log" 2>/dev/null
}
# 0. [priority] ablation of where the gain comes from (Stage-4 protocol, results in the Stage-4 raw dir)
( export RAW_DIR=${REPRO_ROOT:-$HOME/tokenflow-repro}/results/raw; POISSON_N=200 SYSTEMS="sglang_priority hicache_priority tokenflow_iv50"     bash "$R/scripts/stage4_run_all.sh" )
# A. output speed 25 / 30
for spd in 25 30; do
  for s in sglang tokenflow; do ( export OUTPUT_SPEED=$spd; run_block "$s" "spd$spd" "burst_short" "0 1 2" ); done
done
# B. mixed rates (tracing client; server default speed stays 20, per-request speeds 15/20)
for s in sglang tokenflow; do ( export CLIENT=trace MIXED_SPEEDS="15:0.4,20:0.6"; run_block "$s" "mixed15x20" "burst_short" "0" ); done
# C. wall-clock decay variant
( export POISSON_N=${POISSON_N:-200}; run_block tokenflow_wallclock "wallclock" "burst_short burst_long poisson2 poisson4" "0 1 2" )
echo "[$(date -Is)] stage6 finished"
