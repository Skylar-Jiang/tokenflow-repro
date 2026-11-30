#!/usr/bin/env bash
# Stage 2: start one server (plain SGLang or TokenFlow) with a small model, send streaming requests
# (native /generate and OpenAI /v1/chat/completions) with output_speed, save everything, stop server.
# Usage: stage2_stream_check.sh sglang|tokenflow OUT_DIR
set -uo pipefail
MODE="$1"; OUT="$2"; mkdir -p "$OUT"; cd "$OUT"
PY="$HOME/miniconda3/envs/tokenflow/bin/python"
MODEL="${MODEL:-${REPRO_ROOT:-$HOME/tokenflow-repro}/models/Qwen2.5-0.5B-Instruct}"
PORT="${PORT:-31000}"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
ARGS=(--model-path "$MODEL" --served-model-name small --host 127.0.0.1 --port "$PORT" --tp-size 1
      --mem-fraction-static 0.3 --max-total-tokens 8000 --max-running-requests 64 --log-level info)
if [[ "$MODE" == tokenflow ]]; then
  ARGS+=(--enable-hierarchical-cache --hicache-size 4 --kv-offload-policy paper_v1 --kv-offload-default-output-speed 20)
  export SGLANG_KV_OFFLOAD_POLICY_DEBUG_LOG=1
fi
gpustat --no-color > gpustat_before.txt
setsid "$PY" -m sglang.launch_server "${ARGS[@]}" > server.log 2>&1 < /dev/null &
SP=$!; trap 'kill -TERM -- -$SP 2>/dev/null; sleep 5; kill -KILL -- -$SP 2>/dev/null' EXIT
for i in $(seq 300); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP || { tail -40 server.log; exit 3; }; sleep 2; done
curl -s localhost:$PORT/get_server_info > server_info.json
echo "== native /generate stream with output_speed=20"
curl -sN localhost:$PORT/generate -H 'Content-Type: application/json' -d '{"text":"Explain why request bursts hurt LLM streaming.","sampling_params":{"max_new_tokens":64,"temperature":0,"output_speed":20},"stream":true}' > generate_stream.txt
grep -c '^data:' generate_stream.txt; tail -c 400 generate_stream.txt; echo
echo "== OpenAI chat stream with output_speed=20"
curl -sN localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"small","messages":[{"role":"user","content":"Explain why request bursts hurt LLM streaming."}],"max_tokens":64,"temperature":0,"stream":true,"output_speed":20}' > chat_stream.txt
grep -c '^data:' chat_stream.txt; tail -c 300 chat_stream.txt; echo
nvidia-smi -i "${GPU_ID:-0}" --query-gpu=memory.used --format=csv > gpu_mem_after_requests.txt
grep -E "Effective KV offload|KV Offload Policy|hicache|HiCache|Allocating|max_total_num_tokens|KV Cache is allocated|cuda graph|Capture|chunked_prefill_size|Load weight end" server.log | head -40
