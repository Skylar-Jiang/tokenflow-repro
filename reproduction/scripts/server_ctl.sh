#!/usr/bin/env bash
# Persistent server for one system (used because cold starts on the contended shared disk take 10-25 min).
# Usage: server_ctl.sh start SYSTEM DIR   -> launches server with the same SERVER_ARGS run_experiment.sh builds
#        server_ctl.sh stop DIR
set -uo pipefail
CMD="$1"
REPO="${REPO:-${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow}"; R="$REPO/reproduction"
if [[ "$CMD" == stop ]]; then
  DIR="$2"; P=$(cat "$DIR/server.pid")
  kill -TERM -- -"$P" 2>/dev/null; for _ in $(seq 60); do kill -0 "$P" 2>/dev/null || break; sleep 1; done
  kill -KILL -- -"$P" 2>/dev/null; echo "stopped $P"; exit 0
fi
SYSTEM="$2"; DIR="$3"
source "$R/configs/common.env"; source "$R/configs/systems.env"; "system_${SYSTEM}"
SERVER_ARGS=(--model-path "$MODEL_PATH" --served-model-name "$MODEL_NAME" --host 127.0.0.1 --port "$PORT"
  --tp-size 1 --dtype "$DTYPE" --mem-fraction-static "$MEM_FRAC" --max-total-tokens "$MAX_TOTAL_TOKENS"
  --max-running-requests "$MAX_RUNNING" --random-seed "$SEED" --log-level info
  ${COMMON_EXTRA_ARGS} "${SYSTEM_ARGS[@]}" ${EXTRA_SERVER_ARGS:-})
mkdir -p "$DIR"; cd "$DIR"
printf '%s\n' "${SERVER_ARGS[@]}" > server_args.txt
env | grep -E '^(SGLANG_|PYTHONPATH=)' | sort > server_env.txt   # provenance: code tree and switches
export CUDA_VISIBLE_DEVICES="$GPU_ID"
# guard (added 2026-12-05 after HPC job 1926086): a leftover server on the port would answer /health for the new one
if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "port $PORT already serving -> refuse to start"; exit 4; fi
date -Is > started
# SERVER_LAUNCH_PREFIX (profiling only), e.g. "nsys launch --session-new=S ..."; empty in every performance run
setsid ${SERVER_LAUNCH_PREFIX:-} "$ENV_PREFIX/bin/python" -m sglang.launch_server "${SERVER_ARGS[@]}" > server.log 2>&1 < /dev/null &
P=$!; echo $P > server.pid
for i in $(seq 1800); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { echo "healthy after $((i*2))s pid=$P"; date -Is > healthy; exit 0; }
  kill -0 $P 2>/dev/null || { echo "server died"; tail -30 server.log; exit 3; }
  sleep 2
done
echo "not healthy"; exit 3
