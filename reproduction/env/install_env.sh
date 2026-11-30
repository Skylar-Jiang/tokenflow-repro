#!/usr/bin/env bash
# Reproducible environment for the TokenFlow reproduction.
# Creates an isolated conda env (does not touch system CUDA or other envs) and installs the
# TokenFlow fork of SGLang in editable mode from the local source tree.
#
# Usage: bash install_env.sh [REPO_DIR] [ENV_NAME]
set -euo pipefail

REPO_DIR="${1:-${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow}"
ENV_NAME="${2:-tokenflow}"
CONDA="${CONDA:-$HOME/miniconda3/bin/conda}"
PY_VER="${PY_VER:-3.11}"
# pypi.org is ~3 KB/s from the lab network; the Huawei Cloud mirror measured ~13 MB/s (2026-11-30).
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://repo.huaweicloud.com/repository/pypi/simple}"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"

echo "[$(date -Is)] repo=$REPO_DIR env=$ENV_NAME"
if ! "$CONDA" env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  # conda-forge only: avoids the Anaconda defaults-channel ToS prompt.
  "$CONDA" create -y -n "$ENV_NAME" --override-channels -c conda-forge "python=$PY_VER" pip
fi
ENV_PREFIX="$("$CONDA" env list | awk -v n="$ENV_NAME" '$1==n{print $NF}')"
PY="$ENV_PREFIX/bin/python"
echo "python: $PY"

"$PY" -m pip install --upgrade pip "setuptools>=61" setuptools-scm wheel
# Base package only. README uses `python[all]`, whose extras are diffusion + tracing,
# both unrelated to LLM text serving; they are intentionally skipped.
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="${SGLANG_VERSION_OVERRIDE:-0.5.10.dev0+tokenflow}" \
  "$PY" -m pip install -e "$REPO_DIR/python"
"$PY" -m pip install matplotlib pandas gpustat
"$PY" -m pip freeze > "$REPO_DIR/reproduction/env/pip_freeze.txt"
echo "[$(date -Is)] done"
