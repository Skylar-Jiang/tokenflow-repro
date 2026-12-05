#!/usr/bin/env bash
# Track A fix-up after track_a_clean_rerun.sh (2026-12-05). In the clean Table 2 set, tokenflow_trackb r1/r2 overlapped
# with a short foreign GPU1 job (1.3 / 18.5 GB, ~11:40-11:50). Those runs are kept (labelled "shared"); this script
# adds extra reps r3 r4 of the full system so that Table 2 has >= 3 clean full-system runs. Waits for the clean chain
# to finish (TRACK_A_CLEAN_DONE), re-stages /dev/shm, runs, and releases /dev/shm again.
set -uo pipefail
cd "${REPRO_ROOT:-$HOME/tokenflow-repro}"
R="$PWD/TokenFlow/reproduction"
log() { echo "[$(date -Is)] $*"; }
export GPU_ID=1 HICACHE_SIZE_GB=20 GPU_MIN_FREE_START=26000 FOREIGN_WAIT_MIN=60
unset SGLANG_REPRO_TRACE_FILE SGLANG_KV_OFFLOAD_POLICY_DEBUG_LOG

log "waiting for TRACK_A_CLEAN_DONE"
until grep -q "TRACK_A_CLEAN_DONE\|abort" logs/clean_1205.log; do sleep 60; done
while pgrep -u "$USER" -f "[t]rack_a_clean_rerun.sh" >/dev/null; do sleep 30; done
log "clean chain exited"

avail=$(free -m | awk '/^Mem:|^内存/{print $7}')
(( avail >= 55000 )) || { log "host available ${avail} MiB < 55 GiB -> not staging, abort"; exit 5; }
[[ -f /dev/shm/jlj_tokenflow/env/.shm_ok ]] || bash "$R/env/stage_env_to_shm.sh" | tail -1
[[ -f /dev/shm/jlj_tokenflow/Meta-Llama-3-8B-Instruct/model-00004-of-00004.safetensors ]] || bash "$R/env/stage_to_shm.sh" | tail -1
PY=/dev/shm/jlj_tokenflow/env/bin/python bash "$R/env/build_trackb_adapted.sh" 2>&1 | tail -1
export TRACKB_SRC=/dev/shm/jlj_tokenflow/trackb_adapted/paper-ablation-source/python

log "Table 2 full system, extra reps 3 4"
( export RAW_DIR=$PWD/results/table2_clean WORKLOADS=burst_long SYSTEMS=tokenflow_trackb REPS="3 4"
  bash "$R/scripts/stage4_run_all.sh" )

for f in results/table2_clean/_servers/*/server.pid; do
  p=$(cat "$f" 2>/dev/null) && kill -0 "$p" 2>/dev/null && { log "WARNING: our server $p still alive -> stop"; bash "$R/scripts/server_ctl.sh" stop "$(dirname "$f")"; }
done
rm -rf /dev/shm/jlj_tokenflow
log "TRACK_A_FIXUP_DONE"
