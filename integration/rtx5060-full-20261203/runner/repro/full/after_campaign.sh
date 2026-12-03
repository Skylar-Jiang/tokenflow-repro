#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
d="${1:?session required}"
exec 8>"$d/control/finalizer.lock"
flock -n 8
deadline=$((SECONDS + 21600))
while [ "$SECONDS" -lt "$deadline" ]; do
  for phase in ablation-retry overhead ablation innovation-pilot innovation innovation-trace; do
    flag="$d/control/$phase.exit"
    if [ -s "$flag" ] && [ "$(cat "$flag")" != 0 ]; then
      echo "Campaign paused at $phase"
      exit 2
    fi
  done
  [ -s "$d/control/innovation-trace.exit" ] && break
  sleep 30
done
test "$(cat "$d/control/innovation-trace.exit")" = 0
flock -w 120 "$d/control/gpu-v2.lock" true
bash repro/full/background.sh "$d" io-probe priority-diagnostic event-overhead 8>&-
bash repro/full/finalize.sh "$d"
