#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?provide a model}"
export SGLANG_REPRO_ANDES=1
exec "${PYTHON:-python}" -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 \
  --port "${PORT:-31000}" --enable-priority-scheduling --priority-scheduling-preemption-threshold 0 "$@"
