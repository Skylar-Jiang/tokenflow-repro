#!/usr/bin/env bash
# Runs after Stage 4 on the lab server: Stage 5 traces, then Stage 6 extensions.
R="${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow/reproduction"; L="${REPRO_ROOT:-$HOME/tokenflow-repro}/logs"
until grep -q "stage4 finished" "$L/stage4.log" 2>/dev/null; do
  pgrep -u "$USER" -f "stage4_run_[a]ll.sh" >/dev/null || break; sleep 60; done
bash "$R/scripts/stage5_trace.sh" > "$L/stage5.log" 2>&1
bash "$R/scripts/stage6_extensions.sh" > "$L/stage6.log" 2>&1
echo "chain finished $(date -Is)" >> "$L/stage6.log"
