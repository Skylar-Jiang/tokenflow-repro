#!/usr/bin/env bash
# One controlled run: start server (one of the systems under test), warm up, flush cache,
# run the benchmark, collect logs + resource monitor, stop the server.
#
# Usage: run_experiment.sh SYSTEM WORKLOAD REP [EXTRA_TAG]
#   SYSTEM   : sglang | sglang_chunked | tokenflow   (see configs/systems.env)
#   WORKLOAD : name defined in configs/workloads.env
#   REP      : repetition index (also offsets nothing: the request sequence is fixed by SEED)
# Environment overrides: see configs/common.env
set -euo pipefail

SYSTEM="$1"; WORKLOAD="$2"; REP="$3"; EXTRA_TAG="${4:-}"
REPO="${REPO:-${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow}"
R="$REPO/reproduction"
source "$R/configs/common.env"
source "$R/configs/workloads.env"
source "$R/configs/systems.env"

wl_fn="workload_${WORKLOAD}"; sys_fn="system_${SYSTEM}"
declare -F "$wl_fn" >/dev/null || { echo "unknown workload $WORKLOAD"; exit 2; }
declare -F "$sys_fn" >/dev/null || { echo "unknown system $SYSTEM"; exit 2; }
"$wl_fn"; "$sys_fn"

RUN_ID="${RUN_PREFIX}${WORKLOAD}__${SYSTEM}__r${REP}${EXTRA_TAG:+__$EXTRA_TAG}"
RUN_DIR="${RAW_DIR}/${RUN_ID}"
if [[ -f "$RUN_DIR/DONE" && "${FORCE:-0}" != 1 ]]; then echo "skip $RUN_ID (done)"; exit 0; fi
rm -rf "$RUN_DIR"; mkdir -p "$RUN_DIR"
cd "$RUN_DIR"

PY="$ENV_PREFIX/bin/python"
export PATH="$ENV_PREFIX/bin:$PATH"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export HF_ENDPOINT HF_HOME
export SGLANG_RUN_TAG="$RUN_ID"

SERVER_ARGS=(--model-path "$MODEL_PATH" --served-model-name "$MODEL_NAME" --host 127.0.0.1 --port "$PORT"
  --tp-size 1 --dtype "$DTYPE" --mem-fraction-static "$MEM_FRAC" --max-total-tokens "$MAX_TOTAL_TOKENS"
  --max-running-requests "$MAX_RUNNING" --random-seed "$SEED" --log-level info
  ${COMMON_EXTRA_ARGS} "${SYSTEM_ARGS[@]}" ${EXTRA_SERVER_ARGS:-})

cat > meta.json <<EOF
{"run_id": "$RUN_ID", "system": "$SYSTEM", "workload": "$WORKLOAD", "rep": $REP, "extra_tag": "$EXTRA_TAG",
 "gpu_host": "$(hostname)", "gpu_id": "$GPU_ID", "gpu_name": "$(nvidia-smi -i "$GPU_ID" --query-gpu=name,memory.total --format=csv,noheader)",
 "model": "$MODEL_NAME", "model_path": "$MODEL_PATH", "dtype": "$DTYPE",
 "num_prompts": $NUM_PROMPTS, "request_rate": "$REQUEST_RATE", "input_len": $INPUT_LEN, "output_len": $OUTPUT_LEN,
 "len_dist": "$LEN_DIST", "range_ratio": $RANGE_RATIO, "output_speed": $OUTPUT_SPEED, "seed": $SEED,
 "mem_frac": $MEM_FRAC, "max_total_tokens": $MAX_TOTAL_TOKENS, "max_running": $MAX_RUNNING,
 "server_args": "$(printf '%s ' "${SERVER_ARGS[@]}")",
 "src_commit": "$(cat "$REPO/REPRO_SRC_COMMIT" 2>/dev/null)", "started": "$(date -Is)"}
EOF

echo "== $RUN_ID"; gpustat --no-color > gpustat_before.txt 2>&1 || true; free -m > free_before.txt

# ---- start server in its own process group (or attach to a persistent one) ----
if [[ -n "${EXTERNAL_SERVER_DIR:-}" ]]; then
  # Persistent-server mode (scripts/server_ctl.sh): the shared disk on .34 made every cold start take 10-25 min.
  # The server was launched with exactly SERVER_ARGS (checked below); each run still gets warmup + flush_cache.
  SERVER_PID=$(cat "$EXTERNAL_SERVER_DIR/server.pid")
  cmp -s <(printf '%s\n' "${SERVER_ARGS[@]}") "$EXTERNAL_SERVER_DIR/server_args.txt" || {
    echo "server args mismatch with persistent server"; diff <(printf '%s\n' "${SERVER_ARGS[@]}") "$EXTERNAL_SERVER_DIR/server_args.txt"; exit 5; }
  LOG_OFFSET=$(stat -c %s "$EXTERNAL_SERVER_DIR/server.log")
  CM_OFFSET=$( [[ -f "$EXTERNAL_SERVER_DIR/candidate_map.jsonl" ]] && wc -l < "$EXTERNAL_SERVER_DIR/candidate_map.jsonl" || echo 0)
  echo "$SERVER_PID" > server.pid; echo "$EXTERNAL_SERVER_DIR" > external_server_dir.txt
else
  setsid "$PY" -m sglang.launch_server "${SERVER_ARGS[@]}" > server.log 2>&1 < /dev/null &
  SERVER_PID=$!
  echo "$SERVER_PID" > server.pid
fi
cleanup() {
  [[ -n "${MON_PID:-}" ]] && kill "$MON_PID" 2>/dev/null || true
  [[ -n "${FG_PID:-}" ]] && kill "$FG_PID" 2>/dev/null || true
  if [[ -n "${EXTERNAL_SERVER_DIR:-}" ]]; then
    tail -c +$((LOG_OFFSET + 1)) "$EXTERNAL_SERVER_DIR/server.log" > server.log 2>/dev/null || true
    return
  fi
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM -- -"$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 30); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -KILL -- -"$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

# ---- resource monitor (1 Hz) ----
(
  echo "ts,gpu_mem_used_mib,gpu_util,host_used_mib,host_avail_mib,server_rss_mib"
  while kill -0 "$SERVER_PID" 2>/dev/null && [[ ! -f "$RUN_DIR/.stop_monitor" ]]; do
    g=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
    h=$(free -m | awk '/^Mem:|^内存/{print $3","$7}')
    rss=$(ps -o rss= -g "$SERVER_PID" 2>/dev/null | awk '{s+=$1} END{print int(s/1024)}')
    echo "$(date +%s.%N),$g,$h,${rss:-0}"
    sleep 1
  done
) > monitor.csv &
MON_PID=$!
# foreign-GPU-process log (every 5 s) to detect contamination by other tenants
( while kill -0 "$SERVER_PID" 2>/dev/null && [[ ! -f "$RUN_DIR/.stop_monitor" ]]; do
    echo "$(date +%s) $(bash "$R/scripts/gpu_guard.sh" "$(ps -o pgid= -p "$SERVER_PID" | tr -d ' ')" 2>/dev/null)"; sleep 5; done ) > gpu_foreign.log &
FG_PID=$!

# ---- wait for health ----
for i in $(seq 1800); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then break; fi
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "server died"; tail -50 server.log; exit 3; }
  sleep 2
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server not healthy"; exit 3; }
curl -s "http://127.0.0.1:$PORT/get_server_info" > server_info.json || true

BENCH=("$PY" "$R/scripts/bench_paper.py" --backend sglang --host 127.0.0.1 --port "$PORT" --model "$MODEL_NAME"
  --tokenizer "$MODEL_PATH" --dataset-name random --dataset-path "$SHAREGPT_PATH"
  --random-range-ratio "$RANGE_RATIO" --output-details --save-request-outputs)

# ---- warmup (different seed, short outputs), then flush radix/host cache ----
TF_LEN_DIST=official "${BENCH[@]}" --num-prompts "$WARMUP_PROMPTS" --request-rate inf --max-concurrency "$WARMUP_PROMPTS" \
  --random-input-len 256 --random-output-len 64 --seed $((SEED + 1000)) --output-speed "$OUTPUT_SPEED" \
  --output-file warmup_summary.jsonl --request-outputs-file warmup_requests.jsonl --tag "${RUN_ID}__warmup" > warmup.log 2>&1
curl -s -X POST "http://127.0.0.1:$PORT/flush_cache" > flush_cache.txt 2>&1 || true
sleep 3

# ---- measured run ----
echo "bench start $(date -Is)"
if [[ "${CLIENT:-bench}" == trace ]]; then
  # Stage-5 tracing client: same workload, additionally records preemptions and cached tokens per chunk
  TF_LEN_DIST="$LEN_DIST" "$PY" "$R/scripts/trace_client.py" --port "$PORT" --tokenizer "$MODEL_PATH" \
    --dataset-path "$SHAREGPT_PATH" --num-prompts "$NUM_PROMPTS" --input-len "$INPUT_LEN" --output-len "$OUTPUT_LEN" \
    --range-ratio "$RANGE_RATIO" --request-rate "$REQUEST_RATE" --output-speed "$OUTPUT_SPEED" --seed "$SEED" \
    ${MIXED_SPEEDS:+--mixed-speeds "$MIXED_SPEEDS"} --out requests.jsonl > bench.log 2>&1
else
  TF_LEN_DIST="$LEN_DIST" "${BENCH[@]}" --num-prompts "$NUM_PROMPTS" --request-rate "$REQUEST_RATE" \
    --max-concurrency "$MAX_CONCURRENCY" --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" \
    --seed "$SEED" --output-speed "$OUTPUT_SPEED" \
    --output-file summary.jsonl --request-outputs-file requests.jsonl --tag "$RUN_ID" > bench.log 2>&1
fi
echo "bench end $(date -Is)"

# NOTE: --enable-metrics is NOT used: with priority scheduling (forced on by paper_v1) the Prometheus
# collector raises "ValueError: Incorrect label names" and kills the scheduler (Stage 2 finding).
cleanup; trap - EXIT
gpustat --no-color > gpustat_after.txt 2>&1 || true
# policy debug dump written by paper_v1 into the server CWD
if [[ -n "${EXTERNAL_SERVER_DIR:-}" && -f "$EXTERNAL_SERVER_DIR/candidate_map.jsonl" ]]; then
  tail -n +$((CM_OFFSET + 1)) "$EXTERNAL_SERVER_DIR/candidate_map.jsonl" > candidate_map.jsonl
fi
[[ -f candidate_map.jsonl ]] && { ls -la candidate_map.jsonl; gzip -f candidate_map.jsonl; }
date -Is > DONE
echo "done $RUN_ID"
