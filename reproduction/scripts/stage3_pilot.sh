#!/usr/bin/env bash
# Stage 3 pilot: one repetition of burst_short for A/B/C, then Poisson pilots to size NUM_PROMPTS.
set -uo pipefail
R="${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow/reproduction"
export RAW_DIR=${REPRO_ROOT:-$HOME/tokenflow-repro}/results/pilot RUN_PREFIX=pilot__
for s in sglang sglang_chunked tokenflow; do bash "$R/scripts/run_experiment.sh" $s burst_short 0 2>&1 | tail -1; done
for s in sglang tokenflow; do POISSON_N=200 bash "$R/scripts/run_experiment.sh" $s poisson4 0 n200 2>&1 | tail -1; done
