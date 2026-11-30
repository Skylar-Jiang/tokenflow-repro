#!/usr/bin/env bash
# Ablation of where TokenFlow's gain comes from (run after stage6): priority scheduling alone, HiCache+priority,
# and TokenFlow with an active policy (interval 50 ticks); all 4 Stage-4 workloads, 3 reps, same protocol.
R="${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow/reproduction"; L="${REPRO_ROOT:-$HOME/tokenflow-repro}/logs"
until grep -q "chain finished" "$L/stage6.log" 2>/dev/null; do sleep 60; done
POISSON_N=200 SYSTEMS="sglang_priority hicache_priority tokenflow_iv50" bash "$R/scripts/stage4_run_all.sh" > "$L/stage6b.log" 2>&1
