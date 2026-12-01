#!/usr/bin/env bash
# Inside Slurm on a true 24 GB RTX 4090: smoke check, then the Stage-4 matrix (resumable via DONE markers).
set -uo pipefail
cd "$REPRO_ROOT"
nvcc --version | tail -1
FORCE=1 RUN_PREFIX=hpcsmoke3__ CLIENT=bench bash TokenFlow/reproduction/scripts/run_experiment.sh tokenflow smoke 0 2>&1 | tail -1
d=$RAW_DIR/hpcsmoke3__smoke__tokenflow__r0
if [[ ! -f $d/DONE || ! -s $d/requests.jsonl ]]; then echo "SMOKE FAILED"; tail -20 $d/warmup.log $d/bench.log; exit 2; fi
grep -a "max_total_num_tokens" $d/server.log | head -1; tail -3 $d/bench.log
grep -q "max_total_num_tokens=37215" $d/server.log || { echo "KV POOL MISMATCH"; exit 3; }
POISSON_N=200 SYSTEMS="${SYSTEMS:-sglang tokenflow sglang_priority sglang_chunked}" bash TokenFlow/reproduction/scripts/stage4_run_all.sh
echo "hpc stage4 done $(date -Is)"
