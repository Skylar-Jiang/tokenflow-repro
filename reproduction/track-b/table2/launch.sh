#!/usr/bin/env bash
set -euo pipefail
variant="${1:?choose full, nooffload, nowritethrough or nooverlap}"
shift
: "${MODEL:?set MODEL to the model path or identifier}"
export SGLANG_ENABLE_SYNC_CACHE=1 SGLANG_REPRO_WRITE_BACK=0 SGLANG_REPRO_SERIAL_KV_IO=0
cache=(--enable-hierarchical-cache --hicache-io-backend "${HICACHE_BACKEND:-direct}" --hicache-ratio "${HICACHE_RATIO:-1}")
case "$variant" in
 full) ;;
 nooffload) cache=() ;;
 nowritethrough) export SGLANG_REPRO_WRITE_BACK=1 ;;
 nooverlap) export SGLANG_REPRO_SERIAL_KV_IO=1 ;;
 *) echo "Unknown variant $variant" >&2; exit 2 ;;
esac
exec "${PYTHON:-python}" -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 \
  --port "${PORT:-31000}" --kv-offload-policy paper_v1 "${cache[@]}" "$@"
