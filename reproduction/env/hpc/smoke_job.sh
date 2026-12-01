#!/usr/bin/env bash
# Inside Slurm: smoke both the TokenFlow and SGLang configs on the true 24 GB card (JIT caches from the lab server).
set -uo pipefail
cd "$REPRO_ROOT"
ls ~/.cache/flashinfer/0.6.6/89/cached_ops | head; ls ~/.cache/tvm-ffi | head
for s in tokenflow sglang; do RUN_PREFIX=hpcsmoke2__ bash TokenFlow/reproduction/scripts/run_experiment.sh $s smoke 0 2>&1 | tail -1
  d=$RAW_DIR/hpcsmoke2__smoke__${s}__r0; grep -a -E "max_total_num_tokens|Traceback|RuntimeError|nvcc" $d/server.log | head -5; tail -4 $d/bench.log; done
echo "smoke done $(date -Is)"
