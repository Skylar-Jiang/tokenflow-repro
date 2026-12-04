#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?set MODEL}" "${ENGINE:?set ENGINE}" "${OUTPUT:?set OUTPUT to a fresh directory}"
here="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$ENGINE/python:${PYTHONPATH:-}" HF_HUB_OFFLINE=1 SGLANG_ENABLE_SYNC_CACHE=1
py="${PYTHON:-python}"
mkdir "$OUTPUT"
base=(--model-path "$MODEL" --host 127.0.0.1 --port "${PORT:-31000}" --dtype half
      --kv-offload-policy paper_v1 --kv-offload-reschedule-interval 1000000000
      --priority-scheduling-preemption-threshold 10 --enable-priority-scheduling
      --enable-hierarchical-cache --hicache-io-backend direct --hicache-ratio 2
      --max-running-requests 4 --max-total-tokens 8192 --mem-fraction-static .26
      --chunked-prefill-size 512 --disable-piecewise-cuda-graph --cuda-graph-max-bs 4)
pid=
stop() {
  if [ -n "$pid" ]; then kill -TERM -- "-$pid" 2>/dev/null || true; wait "$pid" || true; pid=; fi
}
trap stop EXIT
for mode in control hysteresis aging wall; do
  export SGLANG_TB_HYSTERESIS_MARGIN=0 SGLANG_TB_WALL_BUFFER=0 SGLANG_TB_AGING_PER_S=0 SGLANG_TB_AGING_CAP=0
  case "$mode" in
    hysteresis) export SGLANG_TB_HYSTERESIS_MARGIN=4 ;;
    aging) export SGLANG_TB_AGING_PER_S=4 SGLANG_TB_AGING_CAP=16 ;;
    wall) export SGLANG_TB_WALL_BUFFER=1 ;;
  esac
  export TOKENFLOW_TRACK_B_TRACE="$OUTPUT/$mode-events"
  setsid "$py" -m sglang.launch_server "${base[@]}" > "$OUTPUT/$mode.log" 2>&1 &
  pid=$!
  for i in $(seq 120); do
    kill -0 "$pid"
    if curl -sf "http://127.0.0.1:${PORT:-31000}/health" >/dev/null; then break; fi
    sleep 1
  done
  "$py" "$here/../andes/directed.py" "http://127.0.0.1:${PORT:-31000}" "$OUTPUT/$mode" --priority 11
  stop
done
