#!/usr/bin/env bash
# Copy the conda env into RAM (/dev/shm) so Python/CUDA imports do not hit the contended shared disk.
# The env is relocated by path only; `python -m ...` works because sys.prefix is derived from the binary.
# Remove with: rm -rf /dev/shm/jlj_tokenflow
set -euo pipefail
SRC="$HOME/miniconda3/envs/tokenflow"; DST=/dev/shm/jlj_tokenflow/env
mkdir -p "$DST"
echo "start $(date +%T)"
cp -a "$SRC/." "$DST/"
echo "copied $(date +%T)"; du -sh "$DST"
"$DST/bin/python" -c "import sys, torch, sglang, flashinfer, sgl_kernel; print(sys.prefix, torch.__version__, sglang.__file__)"
touch "$DST/.shm_ok"; echo ENV_SHM_OK
