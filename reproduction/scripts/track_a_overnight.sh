#!/usr/bin/env bash
# Track A unattended chain (lab server, GPU1), 2026-12-05. Every step is resumable (DONE markers) and guarded:
#   GPU1 must have >= 26 GB free before a server starts; host available memory >= 25 GB before every run;
#   servers are always stopped; at the end the RAM copies in /dev/shm are removed to give memory back.
# Steps: [wait for Table 2] -> P1 Andes + same-GPU references -> Andes on the Fig. 6 harness ->
#        P2 Fig. 19 (mixed rates) -> Fig. 22 (Δt) -> Fig. 23 (conservativeness) -> Track B innovations on 8B.
set -uo pipefail
cd "${REPRO_ROOT:-$HOME/tokenflow-repro}"
R="$PWD/TokenFlow/reproduction"
log() { echo "[$(date -Is)] $*"; }
export GPU_ID=1 HICACHE_SIZE_GB=20 GPU_MIN_FREE_START=26000 POISSON_N=200
unset SGLANG_REPRO_TRACE_FILE SGLANG_KV_OFFLOAD_POLICY_DEBUG_LOG

log "waiting for Table 2 (run/table2.sh) to exit"
while pgrep -u "$USER" -f "[r]un/table2.sh" >/dev/null; do sleep 30; done
log "Table 2 chain exited"

# rebuild Track B trees from the current source (Andes tree needs the restructured trace hook)
if [[ -f staged/stage_p1.tgz ]]; then (cd TokenFlow && tar xzf ../staged/stage_p1.tgz); fi
md5sum TokenFlow/python/sglang/srt/managers/scheduler.py
PY=/dev/shm/jlj_tokenflow/env/bin/python bash "$R/env/build_trackb_adapted.sh" 2>&1 | tail -1
export TRACKB_SRC=/dev/shm/jlj_tokenflow/trackb_adapted/paper-ablation-source/python
export ANDES_SRC=/dev/shm/jlj_tokenflow/trackb_adapted/paper-andes-source/python

# ---- P1: Andes on the four Stage-4 workloads + same-GPU references (burst_long reused from Table 2) ----
log "P1 Andes"
( export RAW_DIR=$PWD/results/table2_gpu1; SYSTEMS="andes sglang_chunked tokenflow" bash "$R/scripts/stage4_run_all.sh" )

# ---- Andes on the Fig. 6 harness (does the Andes port preempt?) ----
log "Fig. 6 harness: andes"
( OUT=$PWD/results/fig6_v2 CAPS="count memtight" SYSTEMS="andes=andes" HICACHE_SIZE_GB=16 \
  SGLANG_REPRO_TRACE_FILE= bash "$R/scripts/fig6_mechanism.sh" )
unset SGLANG_REPRO_TRACE_FILE

# ---- P2 helper: persistent server per (system, tag), resumable runs ----
export RAW_DIR=$PWD/results/p2_gpu1 RUN_PREFIX=""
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
    log "$wl $s $tag r$rep"
    EXTERNAL_SERVER_DIR="$SD" bash "$R/scripts/run_experiment.sh" "$s" "$wl" "$rep" "$tag" 2>&1 | tail -1
  done; done
  bash "$R/scripts/server_ctl.sh" stop "$SD"; gzip -f "$SD/server.log" "$SD/candidate_map.jsonl" 2>/dev/null
}

# ---- P2 Fig. 19: mixed output rates (40 % 15 tok/s, 60 % 20 tok/s), burst_short, 3 reps ----
for s in sglang_chunked tokenflow tokenflow_trackb; do
  ( export CLIENT=trace MIXED_SPEEDS="15:0.4,20:0.6"; run_block "$s" "mixed15x20" "burst_short" "0 1 2" )
done
# ---- P2 Fig. 22: rescheduling interval Δt (wall clock) on Track B's paper-buffer TokenFlow ----
for iv in 500 1000 1500; do
  ( export TF_EXTRA_ARGS="--kv-offload-reschedule-interval $iv"; run_block tokenflow_trackb "dt$iv" "burst_short burst_long" "0 1 2" )
done
# ---- P2 Fig. 23: buffer conservativeness (official flag is a no-op; used by the Track B variant) ----
for c in 2 20; do
  ( export TF_EXTRA_ARGS="--kv-offload-buffer-conservativeness $c"; run_block tokenflow_trackb "cons$c" "burst_short burst_long" "0 1 2" )
done
# ---- P2 Track B OS-style extensions on 8B (her configurations: hysteresis 150 ms, aging 4 s, both) ----
( export SGLANG_REPRO_HYSTERESIS_MS=150; run_block tokenflow_trackb "hyst150" "burst_short burst_long" "0 1 2" )
( export SGLANG_REPRO_AGING_S=4; run_block tokenflow_trackb "aging4" "burst_short burst_long" "0 1 2" )
( export SGLANG_REPRO_HYSTERESIS_MS=150 SGLANG_REPRO_AGING_S=4; run_block tokenflow_trackb "combined" "burst_short burst_long" "0 1 2" )

log "all steps finished; releasing /dev/shm copies"
# (no pkill: other projects of this account may run their own sglang servers)
for f in results/*/_servers/*/server.pid results/fig6_v2/*/server/server.pid; do
  p=$(cat "$f" 2>/dev/null) && kill -0 "$p" 2>/dev/null && { log "WARNING: our server $p ($f) still alive -> stop"; bash "$R/scripts/server_ctl.sh" stop "$(dirname "$f")"; }
done
rm -rf /dev/shm/jlj_tokenflow
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
log "TRACK_A_OVERNIGHT_DONE"
