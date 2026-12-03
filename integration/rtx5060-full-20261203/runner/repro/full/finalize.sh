#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
d="${1:?session required}"
py="$HOME/TokenFlow_Project/.venv/bin/python"
dep="$HOME/TokenFlow_Project/TokenFlow/kvoffload/results/rtx5060_qwen05b_20261202/session-20261202-180357-EwbsiT/analysis-deps-proxy"
export OPENBLAS_NUM_THREADS=1 PYTHONPATH="$dep"
"$py" repro/full/summarize.py "$d" > "$d/control/analysis-final.log" 2>&1
"$py" repro/full/plot_mechanism.py "$d" > "$d/control/timeline-final.log" 2>&1
if [ -s "$d/control/priority-diagnostic.exit" ]; then
  "$py" repro/full/plot_mechanism.py "$d" --stage priority-diagnostic >> "$d/control/timeline-final.log" 2>&1
fi
"$py" repro/full/plot_ablation.py "$d" > "$d/control/ablation-plot.log" 2>&1
"$py" repro/full/plot_sections.py "$d" > "$d/control/sections-plot.log" 2>&1
"$py" repro/full/evaluate_innovation.py "$d" > "$d/analysis/innovation-outcomes.json"
curl --noproxy '*' --max-time 5 -fsS http://127.0.0.1:30000/v1/models > "$d/control/restored-api.json"
"$py" repro/full/verify.py "$d" > "$d/validation.json"
