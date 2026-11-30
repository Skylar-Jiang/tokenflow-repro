#!/usr/bin/env bash
# Inside Slurm: verify the shipped env on the compute node, then measure SGLang's real default memory settings for
# Llama-3-8B on a true 24 GB RTX 4090 (validates scripts/calibrate_24gb.py), then a pipeline smoke run.
set -uo pipefail
cd "$REPRO_ROOT"
PY=$ENV_PREFIX/bin/python
if [[ ! -x $PY ]]; then
  echo "== extracting shipped env $(date -Is)"; tar xf tokenflow_env.tar && echo "extracted $(date -Is)"; du -sh env
fi
$PY -c "import sys, sglang; print(sys.prefix, sglang.__file__)"
(cd models/Meta-Llama-3-8B-Instruct && grep -v gitattributes SHA256_MANIFEST.txt | while read -r f s; do echo "$s  $f"; done \
  | sha256sum -c --quiet && echo MODEL_SHA256_OK)
echo "== env check $(date -Is)"; free -g | head -2; nproc; ulimit -l
PY=$PY CUDA_VISIBLE_DEVICES=$GPU_ID bash TokenFlow/reproduction/env/check_env.sh 2>&1 | head -40
echo "== default memory settings on this 24 GB card $(date -Is)"
CUDA_VISIBLE_DEVICES=$GPU_ID setsid $PY -m sglang.launch_server --model-path models/Meta-Llama-3-8B-Instruct --port 31999 \
  --tp-size 1 --disable-piecewise-cuda-graph > logs/default_mem_server_$SLURM_JOB_ID.log 2>&1 < /dev/null &
SP=$!
for i in $(seq 450); do curl -sf localhost:31999/health >/dev/null && break; kill -0 $SP || break; sleep 2; done
grep -a -o -E "mem_fraction_static=[0-9.]+|Load weight end.*|KV Cache is allocated.*|max_total_num_tokens=[0-9]+, chunked_prefill_size=[-0-9]+" logs/default_mem_server_$SLURM_JOB_ID.log | head
kill -TERM -- -$SP 2>/dev/null; sleep 5; kill -KILL -- -$SP 2>/dev/null
echo "== smoke run with the controlled config $(date -Is)"
RUN_PREFIX=hpcsmoke__ bash TokenFlow/reproduction/scripts/run_experiment.sh tokenflow smoke 0 2>&1 | tail -2
tail -5 "$RAW_DIR/hpcsmoke__smoke__tokenflow__r0/bench.log"
echo "== env check done $(date -Is)"
