#!/usr/bin/env bash
# Track A on a dedicated, true 24 GB RTX 4090 (Paratera gpu_4090, PCIe x16), inside job.sbatch.
# Moves the runs the shared lab GPU1 could not do cleanly (foreign tenants, PCIe x4) to an exclusive card.
#   MODE=t2 : Table 2 ablation, burst_long, 6 systems x 3 reps
#   MODE=p2 : Andes on the 4 Stage-4 workloads (references from results/hpc4090) -> Fig. 19 mixed rates ->
#             Fig. 22 Δt 0.5 / 1 / 1.5 s on Track B TokenFlow (burst short + long)
# Resumable: every run has a DONE marker; a re-submitted job skips finished runs.
set -uo pipefail
cd "$REPRO_ROOT"
R=$REPRO_ROOT/TokenFlow/reproduction
log() { echo "[$(date -Is)] $*"; }
export TRACKB_SRC=$REPRO_ROOT/trackb_adapted/paper-ablation-source/python
export ANDES_SRC=$REPRO_ROOT/trackb_adapted/paper-andes-source/python
export HICACHE_SIZE_GB=20 POISSON_N=200
unset SGLANG_REPRO_TRACE_FILE SGLANG_KV_OFFLOAD_POLICY_DEBUG_LOG
nvcc --version | tail -1; free -g | head -2; cat TokenFlow/REPRO_SRC_COMMIT

run_block() {  # system tag "workloads" "reps"  (persistent server per block)
  local s=$1 tag=$2 wls=$3 reps=$4 todo=0 wl rep
  for wl in $wls; do for rep in $reps; do [[ -f "$RAW_DIR/${wl}__${s}__r${rep}__${tag}/DONE" ]] || todo=1; done; done
  (( todo )) || { log "skip $s $tag (done)"; return; }
  local SD="$RAW_DIR/_servers/${s}_${tag}_$(date +%H%M%S)"
  log "start server $s $tag"
  bash "$R/scripts/server_ctl.sh" start "$s" "$SD" || { bash "$R/scripts/server_ctl.sh" stop "$SD"; return; }
  grep -a -m1 "max_total_num_tokens" "$SD/server.log"
  for wl in $wls; do for rep in $reps; do
    log "$wl $s $tag r$rep"
    EXTERNAL_SERVER_DIR="$SD" bash "$R/scripts/run_experiment.sh" "$s" "$wl" "$rep" "$tag" 2>&1 | tail -1
  done; done
  bash "$R/scripts/server_ctl.sh" stop "$SD"; gzip -f "$SD/server.log" "$SD/candidate_map.jsonl" 2>/dev/null
}

case "${MODE:?MODE=t2|p2}" in
t2)
  export RAW_DIR=$REPRO_ROOT/results/hpc_t2
  WORKLOADS=burst_long SYSTEMS="tokenflow_trackb t2_nooffload t2_nowritethrough t2_nooverlap tokenflow sglang_chunked" \
    bash "$R/scripts/stage4_run_all.sh"
  ;;
p2)
  export RAW_DIR=$REPRO_ROOT/results/hpc_p2 RUN_PREFIX=""
  mkdir -p "$RAW_DIR/_servers"
  log "Andes, 4 workloads"
  SYSTEMS=andes bash "$R/scripts/stage4_run_all.sh"
  for s in sglang_chunked tokenflow tokenflow_trackb; do
    ( export CLIENT=trace MIXED_SPEEDS="15:0.4,20:0.6"; run_block "$s" "mixed15x20" "burst_short" "0 1 2" )
  done
  for iv in 1000 500 1500; do
    ( export TF_EXTRA_ARGS="--kv-offload-reschedule-interval $iv"; run_block tokenflow_trackb "dt$iv" "burst_short burst_long" "0 1 2" )
  done
  ;;
esac
log "TRACK_A_HPC_${MODE}_DONE"
