#!/usr/bin/env bash
set -euo pipefail
: "${OUTPUT:?create a fresh OUTPUT directory}"
: "${ENGINE:?set ENGINE to the patched TokenFlow checkout}"
: "${MODEL:?set the model}"
here="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$ENGINE/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHON="${PYTHON:-python}" MODEL
export HF_HUB_OFFLINE=1
mkdir "$OUTPUT"
"$PYTHON" - "$OUTPUT/fixture.jsonl" <<'PY'
import json, sys
from random import Random
rng=Random(5815)
prompts=[[rng.randrange(1000, 8000) for _ in range(768)] for _ in range(16)]
with open(sys.argv[1], "w") as f:
 for wave, ids in enumerate((range(6),range(6,16),range(6))):
  for i in ids:
   f.write(json.dumps(dict(rid=f"{wave}-{i}",input_ids=prompts[i],
      output_len=128,arrival_offset_s=wave*5,output_speed=20))+"\n")
PY
pid=
cleanup() {
  if [ -n "$pid" ]; then kill -TERM -- "-$pid" 2>/dev/null || true; wait "$pid" || true; fi
}
trap cleanup EXIT
for group in "$@"; do
  d="$OUTPUT/$group"; mkdir "$d"
  export TOKENFLOW_TRACK_B_TRACE="$d/events" HICACHE_RATIO=3
  setsid bash "$here/launch.sh" "$group" --dtype half --max-total-tokens 4096 \
    --max-running-requests 6 --chunked-prefill-size 512 --cuda-graph-max-bs 6 \
    --disable-piecewise-cuda-graph --mem-fraction-static .25 > "$d/server.log" 2>&1 &
  pid=$!
  for i in $(seq 120); do
    kill -0 "$pid"
    if curl -sf "http://127.0.0.1:${PORT:-31000}/health" >/dev/null; then break; fi
    sleep 1
  done
  "$PYTHON" "$here/../burstgpt/replay.py" "$OUTPUT/fixture.jsonl" "$d" \
    "http://127.0.0.1:${PORT:-31000}" "$group" > "$d/client.log" 2>&1
  cleanup; pid=
done
