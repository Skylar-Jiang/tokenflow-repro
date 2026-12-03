#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
d="${1:?session required}"
py="$HOME/TokenFlow_Project/.venv/bin/python"
dep="$HOME/TokenFlow_Project/TokenFlow/kvoffload/results/rtx5060_qwen05b_20261202/session-20261202-180357-EwbsiT/analysis-deps-proxy"
for i in $(seq 1 4800); do
  for phase in controlled trace-pilot trace rates mechanism sensitivity ablation-pilot; do
    if [ -s "$d/control/$phase.exit" ] && [ "$(cat "$d/control/$phase.exit")" != 0 ]; then
      echo "Follow-up held: $phase failed."
      exit 2
    fi
  done
  [ -s "$d/control/ablation-pilot.exit" ] && break
  sleep 3
done
test "$(cat "$d/control/ablation-pilot.exit")" = 0
flock -w 120 "$d/control/gpu-v2.lock" true
bash repro/full/background.sh "$d" overhead ablation innovation-pilot innovation innovation-trace && rc=0 || rc=$?
PYTHONPATH="$dep" OPENBLAS_NUM_THREADS=1 "$py" repro/full/summarize.py "$d"
PYTHONPATH="$dep" OPENBLAS_NUM_THREADS=1 "$py" repro/full/plot_mechanism.py "$d"
"$py" repro/full/verify.py "$d" > "$d/validation.json" && validation=0 || validation=$?
printf '%s\n' "$rc" > "$d/control/followup.exit"
exit "$((rc || validation))"
