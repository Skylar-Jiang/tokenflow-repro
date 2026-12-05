#!/usr/bin/env bash
# Track A final round on a dedicated, true 24 GB RTX 4090 (Paratera gpu_4090, PCIe x16), inside job.sbatch.
#   MODE=calib : (a) Track B Andes v2 directed functional check on 8B (4 incumbents at the slot cap, urgent arrival),
#                (b) BurstGPT load calibration on 8B: 180 s prefixes of both windows at original timing
#   MODE=p1    : clean Fig. 23 points (cons 2 / 20) and Track B extensions (hyst150 / aging4 / combined) on the same
#                platform and tree as the HPC Δt-1 s baseline (results/hpc_p2), plus Andes v2 on burst short/long
#   MODE=burst : BurstGPT replay matrix (BURST_SYSTEMS x BURST_FIXTURES_RUN x BURST_REPS at BURST_COMP)
# Resumable through DONE markers.
set -uo pipefail
cd "$REPRO_ROOT"
R=$REPRO_ROOT/TokenFlow/reproduction
log() { echo "[$(date -Is)] $*"; }
export TRACKB_SRC=$REPRO_ROOT/trackb_adapted/paper-ablation-source/python
export ANDES_SRC=$REPRO_ROOT/trackb_adapted/paper-andes-source/python
export ANDES2_SRC=$REPRO_ROOT/andes_v2/python
export TRACKB_TOOLS=$REPRO_ROOT/trackb_tools BURST_FIXTURES=$REPRO_ROOT/burst_fixtures
export HICACHE_SIZE_GB=20 POISSON_N=200
unset SGLANG_REPRO_TRACE_FILE SGLANG_KV_OFFLOAD_POLICY_DEBUG_LOG TOKENFLOW_TRACK_B_TRACE
# per-job port: two gpu_4090 jobs can land on the same node (1926254/1926255 did) and must not share a port
export PORT=$((30000 + ${SLURM_JOB_ID:-1000} % 5000))
source "$R/configs/common.env"   # PORT, MODEL_*, ... (job.sbatch overrides MEM_FRAC / MAX_TOTAL_TOKENS first)
cat TokenFlow/REPRO_SRC_COMMIT; free -g | head -2

run_block() {  # system tag "workloads" "reps"  (persistent server, Stage-4 workloads)
  local s=$1 tag=$2 wls=$3 reps=$4 todo=0 wl rep
  for wl in $wls; do for rep in $reps; do [[ -f "$RAW_DIR/${wl}__${s}__r${rep}${tag:+__$tag}/DONE" ]] || todo=1; done; done
  (( todo )) || { log "skip $s $tag (done)"; return; }
  local SD="$RAW_DIR/_servers/${s}_${tag}_$(date +%H%M%S)"
  log "start server $s $tag"
  bash "$R/scripts/server_ctl.sh" start "$s" "$SD" || { bash "$R/scripts/server_ctl.sh" stop "$SD"; return; }
  grep -a -m1 "max_total_num_tokens" "$SD/server.log"
  grep -a -q "max_total_num_tokens=$MAX_TOTAL_TOKENS," "$SD/server.log" || {
    log "KV pool != $MAX_TOTAL_TOKENS -> abort block"; bash "$R/scripts/server_ctl.sh" stop "$SD"; return; }
  for wl in $wls; do for rep in $reps; do
    log "$wl $s $tag r$rep"
    EXTERNAL_SERVER_DIR="$SD" bash "$R/scripts/run_experiment.sh" "$s" "$wl" "$rep" "$tag" 2>&1 | tail -1
  done; done
  bash "$R/scripts/server_ctl.sh" stop "$SD"; gzip -f "$SD/server.log" "$SD/candidate_map.jsonl" 2>/dev/null
}

case "${MODE:?}" in
calib)
  export RAW_DIR=$REPRO_ROOT/results/hpc_calib; mkdir -p "$RAW_DIR/_servers"
  # (a) Andes v2 directed check: slot cap 4 so the urgent request can only enter by preemption
  D=$RAW_DIR/andes2_directed
  if [[ ! -f $D/DONE ]]; then
    rm -rf "$D"; mkdir -p "$D"
    ( export MAX_RUNNING=4 TOKENFLOW_TRACK_B_TRACE=$D/andes-events
      trap 'bash "$R/scripts/server_ctl.sh" stop "$D/server"' EXIT   # never leave the server behind
      bash "$R/scripts/server_ctl.sh" start andes2 "$D/server" && {
        "$ENV_PREFIX/bin/python" "$TRACKB_TOOLS/andes/directed.py" "http://127.0.0.1:$PORT" "$D/out" > "$D/directed.log" 2>&1
        echo "directed rc=$?" | tee -a "$D/directed.log"; } )
    ls "$D"; cat "$D/out/summary.json" 2>/dev/null && date -Is > "$D/DONE"
    grep -h -o '"event": *"[a-z_]*"' "$D"/andes-events* 2>/dev/null | sort | uniq -c
  fi
  # (b) BurstGPT calibration prefixes at original timing
  for s in sglang_chunked tokenflow; do
    bash "$R/scripts/burstgpt_block.sh" "$s" "winA_p180 winB_p180" "0" 1 calib
  done
  ;;
p1)
  export RAW_DIR=$REPRO_ROOT/results/hpc_p2 RUN_PREFIX=""   # same directory as the Δt-1 s baseline
  mkdir -p "$RAW_DIR/_servers"
  for c in 2 20; do
    ( export TF_EXTRA_ARGS="--kv-offload-buffer-conservativeness $c"; run_block tokenflow_trackb "cons$c" "burst_short burst_long" "0 1 2" )
  done
  ( export SGLANG_REPRO_HYSTERESIS_MS=150; run_block tokenflow_trackb "hyst150" "burst_short burst_long" "0 1 2" )
  ( export SGLANG_REPRO_AGING_S=4; run_block tokenflow_trackb "aging4" "burst_short burst_long" "0 1 2" )
  ( export SGLANG_REPRO_HYSTERESIS_MS=150 SGLANG_REPRO_AGING_S=4; run_block tokenflow_trackb "combined" "burst_short burst_long" "0 1 2" )
  run_block andes2 "" "burst_short burst_long" "0 1 2"
  ;;
p1b)
  # Andes v2 rerun: the clean-upstream andes_v2 tree lacked the bench-only fix 5b308c95e (--save-request-outputs
  # wrote nothing), so the p1 andes2 runs have aggregates only. Rerun with the fix applied to bench_serving.py
  # (no scheduler change), paired on the same node with the Track B ablation-tree TokenFlow baseline (cons1, Δt 1 s).
  export RAW_DIR=$REPRO_ROOT/results/hpc_p2 RUN_PREFIX=""; mkdir -p "$RAW_DIR/_servers"
  grep -q "repro fix" "$ANDES2_SRC/sglang/bench_serving.py" || { log "andes_v2 bench fix missing -> abort"; exit 5; }
  run_block andes2 "benchfix" "burst_short burst_long" "0 1 2"
  run_block tokenflow_trackb "pair" "burst_short burst_long" "0 1 2"
  ;;
burst)
  export RAW_DIR=$REPRO_ROOT/results/hpc_burst; mkdir -p "$RAW_DIR/_servers"
  # lists are comma-separated (submit.sh passes the command through ssh without quoting)
  for s in ${BURST_SYSTEMS//,/ }; do
    bash "$R/scripts/burstgpt_block.sh" "$s" "${BURST_FIXTURES_RUN//,/ }" "$(echo ${BURST_REPS:-0,1,2} | tr , " ")" "${BURST_COMP:-1}" "${BURST_TAG:-}"
  done
  ;;
esac
log "TRACK_A_FINAL_${MODE}_DONE"
