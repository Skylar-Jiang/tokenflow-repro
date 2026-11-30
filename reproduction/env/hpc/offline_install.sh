#!/usr/bin/env bash
# Slurm-side offline install + checks (no internet on compute nodes).
set -uo pipefail
P=/data/home/scxn595/projects/tokenflow-repro; cd "$P"
PY=$P/venv/bin/python
echo "== node $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"; nvidia-smi; free -g | head -2; nproc
$PY -m pip install -q --no-index --find-links wheels --upgrade pip "setuptools>=61" setuptools-scm wheel
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=0.5.10.dev0+tokenflow $PY -m pip install -q --no-index --find-links wheels -e TokenFlow/python || { echo "install failed"; exit 3; }
$PY -m pip install -q --no-index --find-links wheels matplotlib pandas gpustat
$PY -m pip freeze > TokenFlow/reproduction/env/hpc/pip_freeze_hpc.txt
echo "== check_env $(date -Is)"
PY=$PY CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} bash TokenFlow/reproduction/env/check_env.sh 2>&1 | head -45
echo "== real 24GB 4090: SGLang default memory settings for Llama-3-8B $(date -Is)"
setsid $PY -m sglang.launch_server --model-path models/Meta-Llama-3-8B-Instruct --port 31999 --tp-size 1 \
  --disable-piecewise-cuda-graph > logs/default_mem_server.log 2>&1 < /dev/null &
SP=$!
for i in $(seq 450); do curl -sf localhost:31999/health >/dev/null && break; kill -0 $SP || break; sleep 2; done
grep -a -o -E "mem_fraction_static=[0-9.]+|Load weight end.*|KV Cache is allocated.*|max_total_num_tokens=[0-9]+, chunked_prefill_size=[-0-9]+" logs/default_mem_server.log | head
kill -TERM -- -$SP 2>/dev/null; sleep 5; kill -KILL -- -$SP 2>/dev/null
echo "== install done $(date -Is)"
