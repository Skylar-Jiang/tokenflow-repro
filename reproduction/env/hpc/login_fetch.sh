#!/usr/bin/env bash
# Login-node network step (compute nodes have no internet): bootstrap pip into a venv (system python3.10 has no
# ensurepip), download all wheels into a local wheelhouse, and fetch the model from ModelScope (SHA256-verified).
# No compilation / no GPU work here; the offline install runs inside a Slurm job (offline_install.sh).
set -uo pipefail
P=/data/home/scxn595/projects/tokenflow-repro; cd "$P"; mkdir -p wheels models logs
export PIP_INDEX_URL=https://repo.huaweicloud.com/repository/pypi/simple PIP_DEFAULT_TIMEOUT=120
if [[ ! -x venv/bin/pip ]]; then
  python3 -m venv --without-pip venv
  curl -sL -m 120 https://bootstrap.pypa.io/get-pip.py -o get-pip.py && venv/bin/python get-pip.py -q
fi
echo "== wheels $(date -Is)"
venv/bin/pip download -q --resume-retries 50 -d wheels pip "setuptools>=61" setuptools-scm wheel matplotlib pandas gpustat
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=0.5.10.dev0+tokenflow venv/bin/pip download -q --resume-retries 50 -d wheels ./TokenFlow/python \
  && echo WHEELS_OK; du -sh wheels; ls wheels | wc -l
echo "== model $(date -Is)"
bash TokenFlow/reproduction/env/download_modelscope.sh LLM-Research/Meta-Llama-3-8B-Instruct models/Meta-Llama-3-8B-Instruct | tail -2
echo "== fetch done $(date -Is)"
