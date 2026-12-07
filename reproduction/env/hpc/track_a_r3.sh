#!/usr/bin/env bash
# Track A round 3 (independent completion) on a dedicated 24 GB RTX 4090 (Paratera gpu_4090), inside job.sbatch.
# Always run from an immutable snapshot made at submission (env/hpc/submit_snap.sh): REPO=<snapshot root>, so later
# uploads cannot change the scripts of a queued or running job. Python trees are separate, immutable directories:
#   official / baselines : $REPRO_ROOT/TokenFlow/python        (job.sbatch PYTHONPATH)
#   Fixed TokenFlow      : $TFFIX_SRC (snapshot of the fix tree, see configs/systems.env system_tf_fix*)
# Modes (resumable through DONE markers):
#   fig2    : Fig. 2 micro-benchmark, burst-size scan, SGLang and SGLang-chunked, 3 reps
#   burst20 : 20-min BurstGPT window B (start 1 973 400 s, 1 200 s, original timing), BURST_SYSTEMS, 1 rep
set -uo pipefail
: "${REPO:?run through submit_snap.sh}"
cd "$REPRO_ROOT"
R=$REPO/reproduction
log() { echo "[$(date -Is)] $*"; }
export TRACKB_SRC=$REPRO_ROOT/trackb_adapted/paper-ablation-source/python
export ANDES2_SRC=$REPRO_ROOT/andes_v2/python
export TRACKB_TOOLS=$REPRO_ROOT/trackb_tools BURST_FIXTURES=$REPRO_ROOT/burst_fixtures
export HICACHE_SIZE_GB=${HICACHE_SIZE_GB:-20} POISSON_N=200
unset SGLANG_REPRO_TRACE_FILE SGLANG_KV_OFFLOAD_POLICY_DEBUG_LOG TOKENFLOW_TRACK_B_TRACE
export PORT=$((30000 + ${SLURM_JOB_ID:-1000} % 5000))
source "$R/configs/common.env"
echo "snapshot=$REPO commit=$(cat "$REPO/REPRO_SRC_COMMIT" 2>/dev/null)"; free -g | head -2

run_block() {  # system tag "workloads" "reps"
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
fig2)
  export RAW_DIR=$REPRO_ROOT/results/r3_fig2 RUN_PREFIX=""; mkdir -p "$RAW_DIR/_servers"
  for s in ${FIG2_SYSTEMS:-sglang sglang_chunked}; do
    run_block "$s" "" "burst10 burst20 burst30 burst40 burst60 burst80 burst100 burst120" "${FIG2_REPS:-0 1 2}"
  done
  ;;
burst20)
  export RAW_DIR=$REPRO_ROOT/results/r3_burst20; mkdir -p "$RAW_DIR/_servers"
  F=$BURST_FIXTURES/winB_20m.jsonl
  if [[ ! -f $F ]]; then
    ( cd "$BURST_FIXTURES" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$ENV_PREFIX/bin/python" -I \
        "$TRACKB_TOOLS/burstgpt/prepare.py" "$REPRO_ROOT/datasets/BurstGPT_1.csv" winB_20m.jsonl \
        --tokenizer "$MODEL_PATH" --offline --start 1973400 --window 1200 --context-limit 8192 ) || { log "fixture build failed"; exit 5; }
  fi
  sha256sum "$F"; wc -l < "$F"
  for s in ${BURST_SYSTEMS//,/ }; do
    bash "$R/scripts/burstgpt_block.sh" "$s" "winB_20m" "${BURST_REPS:-0}" 1 "${BURST_TAG:-}"
  done
  ;;
fig6)
  # Fig. 6 mechanism harness (traced function check, not performance): count / mem / memtight, same node for all
  # systems. GPU0 = the job's GPU; 24 GB card -> lower the free-memory guard.
  : "${TFFIX_SRC:?set TFFIX_SRC to the immutable fix tree}"; ls "$TFFIX_SRC/sglang/srt/tokenflow_fix.py" || exit 6
  export OUT=$REPRO_ROOT/results/r3_fig6${FIG6_TAG:+_$FIG6_TAG} GPU_ID=0 MIN_FREE_MIB=22000 HICACHE_SIZE_GB=16
  export SYSTEMS=${FIG6_SYSTEMS:-"sglang=sglang_chunked priority=sglang_priority tf=tokenflow tf_diag=tokenflow_diag tf_fix=tf_fix tf_fix_nomem=tf_fix_nomem tf_fix_noinsert=tf_fix_noinsert"}
  bash "$R/scripts/fig6_mechanism.sh"
  ;;
p1fix)
  # Formal Table 1 workloads: Fixed TokenFlow (+ variants) with same-node controls. P1_SYSTEMS entries may carry a
  # tag and innovation env: "tf_fix_hyst:h05:TF_HYST=0.5" (system:tag:VAR=VAL,...).
  : "${TFFIX_SRC:?set TFFIX_SRC}"; ls "$TFFIX_SRC/sglang/srt/tokenflow_fix.py" || exit 6
  export RAW_DIR=$REPRO_ROOT/results/r3_p1 RUN_PREFIX=""; mkdir -p "$RAW_DIR/_servers"
  for spec in ${P1_SYSTEMS:-sglang_chunked tokenflow tf_fix}; do
    IFS=: read -r s tag kv <<< "$spec"
    ( for a in ${kv//,/ }; do export "$a"; done
      run_block "$s" "$tag" "${P1_WORKLOADS:-burst_short burst_long poisson2 poisson4}" "${P1_REPS:-0 1 2}" )
  done
  ;;
overhead)
  # §7.6: per-function timers (SGLANG_TF_OVERHEAD_FILE, relative to the server dir) with and without instrumentation.
  # All systems run from the fix tree so that the timers exist; with SGLANG_TF_FIX unset it is the official code
  # (blob-identical except the three env-gated files, see notes/tf_fix_design.md).
  : "${TFFIX_SRC:?set TFFIX_SRC}"; export PYTHONPATH=$TFFIX_SRC
  export RAW_DIR=$REPRO_ROOT/results/r3_overhead RUN_PREFIX=""; mkdir -p "$RAW_DIR/_servers"
  for s in ${OH_SYSTEMS:-sglang_chunked tokenflow tf_fix}; do
    ( export SGLANG_TF_OVERHEAD_FILE=overhead.jsonl; run_block "$s" oh "${OH_WORKLOADS:-burst_short poisson4}" "${OH_REPS:-0}" )
    run_block "$s" plain "${OH_WORKLOADS:-burst_short poisson4}" "${OH_REPS:-0}"
  done
  ;;
*) log "unknown MODE"; exit 2 ;;
esac
log "TRACK_A_R3_${MODE}_DONE"
