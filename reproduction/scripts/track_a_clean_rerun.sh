#!/usr/bin/env bash
# Track A clean re-run (2026-12-05 midday). The overnight chain (track_a_overnight.sh) shared GPU1 with another
# tenant's process (~15-17 % GPU utilisation, 3.2 GB) until ~07:13; those runs are kept but labelled "shared".
# This chain repeats the affected sets with FOREIGN_WAIT_MIN: before every run it waits (up to 60 min) until no
# foreign process is on the GPU; every run still logs gpu_foreign.log, so leftovers can be identified.
# Same guards as before; servers always stopped; /dev/shm released at the end.
set -uo pipefail
cd "${REPRO_ROOT:-$HOME/tokenflow-repro}"
R="$PWD/TokenFlow/reproduction"
log() { echo "[$(date -Is)] $*"; }
export GPU_ID=1 HICACHE_SIZE_GB=20 GPU_MIN_FREE_START=26000 POISSON_N=200 FOREIGN_WAIT_MIN=60
unset SGLANG_REPRO_TRACE_FILE SGLANG_KV_OFFLOAD_POLICY_DEBUG_LOG

# stage env + model into RAM (removed at the end of the overnight chain)
avail=$(free -m | awk '/^Mem:|^内存/{print $7}')
(( avail >= 55000 )) || { log "host available ${avail} MiB < 55 GiB -> not staging, abort"; exit 5; }
[[ -f /dev/shm/jlj_tokenflow/env/.shm_ok ]] || bash "$R/env/stage_env_to_shm.sh" | tail -1
[[ -f /dev/shm/jlj_tokenflow/Meta-Llama-3-8B-Instruct/model-00004-of-00004.safetensors ]] || bash "$R/env/stage_to_shm.sh" | tail -1
PY=/dev/shm/jlj_tokenflow/env/bin/python bash "$R/env/build_trackb_adapted.sh" 2>&1 | tail -1
export TRACKB_SRC=/dev/shm/jlj_tokenflow/trackb_adapted/paper-ablation-source/python
export ANDES_SRC=/dev/shm/jlj_tokenflow/trackb_adapted/paper-andes-source/python

# ---- P2 helper: persistent server per (system, tag), resumable runs ----
export RAW_DIR=$PWD/results/p2_clean RUN_PREFIX=""
mkdir -p "$RAW_DIR/_servers"
run_block() {  # system tag "workloads" "reps"
  local s=$1 tag=$2 wls=$3 reps=$4 todo=0 wl rep
  for wl in $wls; do for rep in $reps; do
    [[ -f "$RAW_DIR/${wl}__${s}__r${rep}__${tag}/DONE" || -f "$RAW_DIR/${wl}__${s}__r${rep}${tag:+__$tag}/DONE" ]] || todo=1
  done; done
  (( todo )) || { log "skip $s $tag (done)"; return; }
  local free_mib
  for _ in $(seq 36); do
    free_mib=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free_mib >= GPU_MIN_FREE_START )) && break; sleep 5
  done
  (( free_mib >= GPU_MIN_FREE_START )) || { log "GPU free ${free_mib} MiB -> skip $s $tag"; return; }
  local SD="$RAW_DIR/_servers/${s}_${tag}_$(date +%H%M%S)"
  log "start server $s $tag"
  bash "$R/scripts/server_ctl.sh" start "$s" "$SD" || { bash "$R/scripts/server_ctl.sh" stop "$SD"; return; }
  for wl in $wls; do for rep in $reps; do
    local avail; avail=$(free -m | awk '/^Mem:|^内存/{print $7}')
    (( avail >= 25000 )) || { log "host available ${avail} MiB < 25 GiB -> stop block"; break 2; }
    free_mib=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free_mib >= 4000 )) || { log "GPU headroom ${free_mib} MiB -> stop block"; break 2; }
    local foreign w
    for w in $(seq $((FOREIGN_WAIT_MIN * 2))); do
      foreign=$(bash "$R/scripts/gpu_guard.sh" "$(cat "$SD/server.pid")" 2>/dev/null)
      (( foreign == 0 )) && break; log "foreign GPU process (${foreign} MiB) -> waiting"; sleep 30
    done
    log "$wl $s $tag r$rep"
    EXTERNAL_SERVER_DIR="$SD" bash "$R/scripts/run_experiment.sh" "$s" "$wl" "$rep" "$tag" 2>&1 | tail -1
  done; done
  bash "$R/scripts/server_ctl.sh" stop "$SD"; gzip -f "$SD/server.log" "$SD/candidate_map.jsonl" 2>/dev/null
}

# 1. Table 2 (long burst), clean
log "Table 2 clean"
( export RAW_DIR=$PWD/results/table2_clean
  WORKLOADS=burst_long SYSTEMS="tokenflow_trackb t2_nooffload t2_nowritethrough t2_nooverlap tokenflow sglang_chunked"   bash "$R/scripts/stage4_run_all.sh" )
# 2. baseline + conservativeness for the Track B extensions (hyst150 / aging4 / combined ran clean overnight)
( export TF_EXTRA_ARGS="--kv-offload-reschedule-interval 1000"; run_block tokenflow_trackb "dt1000" "burst_short burst_long" "0 1 2" )
for c in 20 2; do
  ( export TF_EXTRA_ARGS="--kv-offload-buffer-conservativeness $c"; run_block tokenflow_trackb "cons$c" "burst_short burst_long" "0 1 2" )
done
# 3. Andes + references on the four workloads (burst_long references come from step 1)
log "Andes clean"
( export RAW_DIR=$PWD/results/table2_clean; SYSTEMS="andes sglang_chunked tokenflow" bash "$R/scripts/stage4_run_all.sh" )
# 4. Fig. 19 mixed rates
for s in sglang_chunked tokenflow tokenflow_trackb; do
  ( export CLIENT=trace MIXED_SPEEDS="15:0.4,20:0.6"; run_block "$s" "mixed15x20" "burst_short" "0 1 2" )
done
# 5. Fig. 22 Δt 0.5 / 1.5 s (1.0 s = step 2)
for iv in 500 1500; do
  ( export TF_EXTRA_ARGS="--kv-offload-reschedule-interval $iv"; run_block tokenflow_trackb "dt$iv" "burst_short burst_long" "0 1 2" )
done
log "all steps finished; releasing /dev/shm copies"
for f in results/table2_clean/_servers/*/server.pid results/p2_clean/_servers/*/server.pid; do
  p=$(cat "$f" 2>/dev/null) && kill -0 "$p" 2>/dev/null && { log "WARNING: our server $p still alive -> stop"; bash "$R/scripts/server_ctl.sh" stop "$(dirname "$f")"; }
done
rm -rf /dev/shm/jlj_tokenflow
log "TRACK_A_CLEAN_DONE"
