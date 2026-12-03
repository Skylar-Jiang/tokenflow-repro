#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
d="${1:?session required}"
previous="$PWD/local-runs/full-20261203"
py="$HOME/TokenFlow_Project/.venv/bin/python"
dep="$HOME/TokenFlow_Project/TokenFlow/kvoffload/results/rtx5060_qwen05b_20261202/session-20261202-180357-EwbsiT/analysis-deps-proxy"
export OPENBLAS_NUM_THREADS=1 PYTHONPATH="$dep"
"$py" repro/full/summarize.py "$d" > "$d/control/analysis.log" 2>&1
"$py" repro/retry/finalize_retry.py "$d" "$previous" > "$d/control/finalize.log" 2>&1
curl --noproxy '*' --max-time 5 -fsS http://127.0.0.1:30000/v1/models > "$d/control/restored-api.json"
