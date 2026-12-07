#!/usr/bin/env bash
# Track A / P0: Fig. 6-style buffer-aware preemption check on Llama-3-8B (traced, NOT performance runs).
# For every (capacity mode, system): fresh server with SGLANG_REPRO_TRACE_FILE, warmup + flush_cache, REPS client
# runs of the same two-phase workload (fig6_client.py), flush_cache between runs, stop server.
#   CAPS:    count = KV budget of a 24 GB card (37215 tokens) but --max-running-requests $COUNT_CAP
#            mem   = --max-total-tokens $MEM_CAP_TOKENS (16000: decode growth forces OOM retractions later), max-running 128
#            memtight = --max-total-tokens $MEM_TIGHT_TOKENS (11000: the GPU is already full when the late phase
#                     arrives -> admission blocked by KV memory, the paper's Fig. 6 situation), max-running 128
#   SYSTEMS: label=system_fn[+extra server args][@VAR=VAL@VAR=VAL] (env only for that server, e.g. tf_fix parameters)
set -uo pipefail
R="${REPO:-${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow}/reproduction"   # REPO = immutable snapshot on HPC
OUT=${OUT:-${REPRO_ROOT:-$HOME/tokenflow-repro}/results/fig6}
PHASES=${PHASES:-"8@0:512/1200,8@12:512/400"}
REPS=${REPS:-"0 1 2"}
CAPS=${CAPS:-"count mem memtight"}
COUNT_CAP=${COUNT_CAP:-8}
MEM_CAP_TOKENS=${MEM_CAP_TOKENS:-16000}
MEM_TIGHT_TOKENS=${MEM_TIGHT_TOKENS:-11000}
export HICACHE_SIZE_GB=${HICACHE_SIZE_GB:-16} GPU_ID=${GPU_ID:-1}
SYSTEMS=${SYSTEMS:-"sglang=sglang_chunked priority=sglang_priority tf=tokenflow tf_iv50=tokenflow_iv50 tf_wall=tokenflow_wallclock tf_sync=tokenflow_sync tf_trackb=tokenflow_trackb"}
source "$R/configs/common.env"
mkdir -p "$OUT"
for cap in $CAPS; do
  for sd in $SYSTEMS; do
    label=${sd%%=*}; rest=${sd#*=}; envs=()
    if [[ "$rest" == *@* ]]; then IFS=@ read -r -a _p <<< "${rest#*@}"; envs=("${_p[@]}"); rest=${rest%%@*}; fi
    sys=${rest%%+*}; extra=""; [[ "$rest" == *+* ]] && extra=${rest#*+}
    D="$OUT/${cap}__${label}"
    if [[ -f "$D/DONE" ]]; then echo "skip $D"; continue; fi
    rm -rf "$D"; mkdir -p "$D"
    if [[ $cap == count ]]; then export MAX_RUNNING=$COUNT_CAP MAX_TOTAL_TOKENS=37215
    elif [[ $cap == memtight ]]; then export MAX_RUNNING=128 MAX_TOTAL_TOKENS=$MEM_TIGHT_TOKENS
    else export MAX_RUNNING=128 MAX_TOTAL_TOKENS=$MEM_CAP_TOKENS; fi
    for _w in $(seq 45); do   # the previous server's memory can take a few seconds to be released
      free_mib=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits)
      (( free_mib >= ${MIN_FREE_MIB:-26000} )) && break; sleep 2
    done
    avail=$(free -m | awk '/^Mem:|^内存/{print $7}')
    echo "[$(date -Is)] $cap $label: GPU$GPU_ID free ${free_mib} MiB, host avail ${avail} MiB"
    (( free_mib >= ${MIN_FREE_MIB:-26000} )) || { echo "not enough GPU memory -> skip"; continue; }
    (( avail >= 30000 )) || { echo "not enough host memory -> skip"; continue; }
    export SGLANG_REPRO_TRACE_FILE="$D/trace.jsonl" EXTRA_SERVER_ARGS="$extra"
    ( cd "$D" && env "${envs[@]}" bash "$R/scripts/server_ctl.sh" start "$sys" "$D/server" ) || { bash "$R/scripts/server_ctl.sh" stop "$D/server"; continue; }
    # warmup (different seed/phases, not analysed) + flush
    "$ENV_PREFIX/bin/python" "$R/scripts/fig6_client.py" --port "$PORT" --phases "4@0:256/64" --seed 7 --out "$D/warmup.jsonl" >/dev/null
    curl -s -X POST "http://127.0.0.1:$PORT/flush_cache" >/dev/null; sleep 2
    for rep in $REPS; do
      nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits > "$D/gpu_mem_before_r$rep.txt"
      "$ENV_PREFIX/bin/python" "$R/scripts/fig6_client.py" --port "$PORT" --phases "$PHASES" --seed "$SEED" \
          --out "$D/requests_r$rep.jsonl" 2>&1 | tail -1
      curl -s -X POST "http://127.0.0.1:$PORT/flush_cache" >/dev/null; sleep 3
    done
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv > "$D/gpu_apps_end.csv"
    bash "$R/scripts/server_ctl.sh" stop "$D/server"
    cat > "$D/meta.json" <<EOF
{"cap": "$cap", "label": "$label", "system": "$sys", "extra_args": "$extra", "env": "${envs[*]}", "max_running": $MAX_RUNNING,
 "max_total_tokens": $MAX_TOTAL_TOKENS, "mem_frac": "$MEM_FRAC", "hicache_gb": $HICACHE_SIZE_GB, "gpu_id": $GPU_ID,
 "phases": "$PHASES", "seed": $SEED, "model": "$MODEL_PATH", "host": "$(hostname)", "date": "$(date -Is)"}
EOF
    gzip -f "$D"/server/server.log 2>/dev/null
    touch "$D/DONE"
  done
done
echo "[$(date -Is)] fig6 finished"
