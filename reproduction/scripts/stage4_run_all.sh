#!/usr/bin/env bash
# Stage 4: controlled Section 7.3 workloads on the (24 GB-equivalent) RTX 4090.
# One persistent server per system (cold starts on the contended shared disk take 10-25 min); every
# measured run is preceded by its own warmup + POST /flush_cache. 3 repetitions with identical request
# sequences. Resumable: finished runs (DONE marker) are skipped.
# Tracing (SGLANG_REPRO_TRACE_FILE) and policy debug logging are OFF for these performance runs.
set -uo pipefail
R="${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow/reproduction"
export RAW_DIR=${RAW_DIR:-${REPRO_ROOT:-$HOME/tokenflow-repro}/results/raw} RUN_PREFIX=""
unset SGLANG_REPRO_TRACE_FILE SGLANG_KV_OFFLOAD_POLICY_DEBUG_LOG
WORKLOADS=${WORKLOADS:-"burst_short burst_long poisson2 poisson4"}
SYSTEMS=${SYSTEMS:-"sglang tokenflow sglang_chunked hicache_only"}
REPS=${REPS:-"0 1 2"}
for s in $SYSTEMS; do
  todo=0
  for wl in $WORKLOADS; do for rep in $REPS; do
    [[ -f "$RAW_DIR/${wl}__${s}__r${rep}/DONE" ]] || todo=1; done; done
  (( todo )) || { echo "skip system $s (all done)"; continue; }
  # memory-only policy on the shared GPU (user permission 2026-12-01): start only with >= 30 GB free
  # wait up to 3 min for the previous server's GPU memory to be released before judging free memory
  for _ in $(seq 36); do
    free_mib=$(nvidia-smi -i "${GPU_ID:-0}" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free_mib >= ${GPU_MIN_FREE_START:-30000} )) && break; sleep 5
  done
  if (( free_mib < ${GPU_MIN_FREE_START:-30000} )); then echo "GPU ${GPU_ID:-0} has only ${free_mib} MiB free -> not starting $s"; exit 4; fi
  SD="$RAW_DIR/_servers/${s}_$(date +%Y%m%d_%H%M%S)"
  echo "[$(date -Is)] start server $s -> $SD"
  bash "$R/scripts/server_ctl.sh" start "$s" "$SD" || { echo "server $s failed"; bash "$R/scripts/server_ctl.sh" stop "$SD"; continue; }
  for wl in $WORKLOADS; do
    for rep in $REPS; do
      avail=$(free -m | awk '/^Mem:|^内存/{print $7}')
      if (( avail < 25000 )); then echo "host available memory ${avail} MiB < 25 GiB -> stop to protect other tenants"; bash "$R/scripts/server_ctl.sh" stop "$SD"; exit 6; fi
      free_mib=$(nvidia-smi -i "${GPU_ID:-0}" --query-gpu=memory.free --format=csv,noheader,nounits)
      if (( free_mib < ${GPU_MIN_HEADROOM:-4000} )); then echo "GPU ${GPU_ID:-0} headroom ${free_mib} MiB < ${GPU_MIN_HEADROOM:-4000} MiB -> stop to avoid OOM"; bash "$R/scripts/server_ctl.sh" stop "$SD"; exit 7; fi
      foreign=$(bash "$R/scripts/gpu_guard.sh" "$(cat "$SD/server.pid")" 2>>"$RAW_DIR/_gpu_guard.log")
      # optional strict mode: wait (up to FOREIGN_WAIT_MIN minutes) until no other tenant's process is on the GPU
      if [[ -n "${FOREIGN_WAIT_MIN:-}" ]]; then
        for _ in $(seq $((FOREIGN_WAIT_MIN * 2))); do
          (( foreign == 0 )) && break
          echo "[$(date -Is)] foreign GPU process (${foreign} MiB) -> waiting"; sleep 30
          foreign=$(bash "$R/scripts/gpu_guard.sh" "$(cat "$SD/server.pid")" 2>>"$RAW_DIR/_gpu_guard.log")
        done
      fi
      echo "[$(date -Is)] foreign GPU memory before run: ${foreign} MiB (logged, run continues)"
      echo "[$(date -Is)] $wl $s r$rep"
      EXTERNAL_SERVER_DIR="$SD" bash "$R/scripts/run_experiment.sh" "$s" "$wl" "$rep" 2>&1 | tail -1
    done
  done
  bash "$R/scripts/server_ctl.sh" stop "$SD"
  gzip -f "$SD/server.log" 2>/dev/null; gzip -f "$SD/candidate_map.jsonl" 2>/dev/null
done
echo "[$(date -Is)] stage4 finished"
