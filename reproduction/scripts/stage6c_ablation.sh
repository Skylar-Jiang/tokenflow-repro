#!/usr/bin/env bash
# After stage 6: isolate the priority-scheduling effect (sorting vs per-step batch_is_full reset).
R="${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow/reproduction"; L="${REPRO_ROOT:-$HOME/tokenflow-repro}/logs"
until grep -q "chain finished" "$L/stage6.log" 2>/dev/null; do sleep 60; done
WORKLOADS="burst_short burst_long" SYSTEMS="sglang_priority_nopreempt" bash "$R/scripts/stage4_run_all.sh" > "$L/stage6c.log" 2>&1
echo "stage6c finished $(date -Is)" >> "$L/stage6c.log"
