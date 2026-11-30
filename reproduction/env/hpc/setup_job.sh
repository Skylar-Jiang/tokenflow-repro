#!/usr/bin/env bash
# HPC (Paratera BSCC-N56R5, gpu_4090) one-off setup, run INSIDE a Slurm GPU job:
#   venv (system python3.10, pip bootstrapped from the Huawei mirror), TokenFlow sglang editable install,
#   Llama-3-8B-Instruct from ModelScope (SHA256-verified), env check, and a real-24GB-4090 memory check
#   (SGLang default mem settings -> max_total_num_tokens) to validate scripts/calibrate_24gb.py.
set -uo pipefail
export REPRO_ROOT=/data/home/scxn595/projects/tokenflow-repro
cd "$REPRO_ROOT"; mkdir -p logs models data
export PIP_INDEX_URL=https://repo.huaweicloud.com/repository/pypi/simple PIP_DEFAULT_TIMEOUT=120
echo "== node $(hostname) $(date -Is)"; nvidia-smi; free -g | head -2; nproc
echo "== network"
for u in $PIP_INDEX_URL/pip/ https://www.modelscope.cn https://bootstrap.pypa.io/get-pip.py; do
  echo "$u $(curl -s -o /dev/null -m 15 -w '%{http_code} %{time_total}' $u)"; done
if [[ ! -x venv/bin/pip ]]; then
  python3 -m venv --without-pip venv
  curl -sL -m 120 https://bootstrap.pypa.io/get-pip.py -o get-pip.py || curl -sL -m 120 "$PIP_INDEX_URL/../../pip-get/get-pip.py" -o get-pip.py
  venv/bin/python get-pip.py || { echo "get-pip failed"; exit 2; }
fi
PY=$REPRO_ROOT/venv/bin/python
$PY -m pip install --upgrade pip "setuptools>=61" setuptools-scm wheel
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=0.5.10.dev0+tokenflow $PY -m pip install -e TokenFlow/python || { echo "pip install failed"; exit 3; }
$PY -m pip install matplotlib pandas gpustat
$PY -m pip freeze > TokenFlow/reproduction/env/hpc/pip_freeze_hpc.txt
echo "== model $(date -Is)"
bash TokenFlow/reproduction/env/download_modelscope.sh LLM-Research/Meta-Llama-3-8B-Instruct models/Meta-Llama-3-8B-Instruct | tail -3
echo "== check_env $(date -Is)"
PY=$PY CUDA_VISIBLE_DEVICES=0 bash TokenFlow/reproduction/env/check_env.sh 2>&1 | head -40
echo "== real 24GB 4090 default memory settings $(date -Is)"
setsid $PY -m sglang.launch_server --model-path models/Meta-Llama-3-8B-Instruct --port 31999 --tp-size 1 \
  --disable-piecewise-cuda-graph > logs/default_mem_server.log 2>&1 < /dev/null &
SP=$!
for i in $(seq 450); do curl -sf localhost:31999/health >/dev/null && break; kill -0 $SP || break; sleep 2; done
grep -a -E "mem_fraction_static|Load weight end|KV Cache is allocated|max_total_num_tokens" logs/default_mem_server.log | grep -o -E "mem_fraction_static=[0-9.]+|Load weight end.*|KV Cache is allocated.*|max_total_num_tokens=[0-9]+[^,]*, chunked_prefill_size=[-0-9]+" | head
kill -TERM -- -$SP 2>/dev/null; sleep 5; kill -KILL -- -$SP 2>/dev/null
echo "== setup done $(date -Is)"
