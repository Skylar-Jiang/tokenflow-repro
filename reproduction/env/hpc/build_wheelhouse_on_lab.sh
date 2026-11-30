#!/usr/bin/env bash
# Build an offline wheelhouse for the HPC (system python3.10, no internet on compute nodes, throttled login node)
# on the lab server (fast mirror). Pins = exactly the versions of the working lab env (pip_freeze.txt) minus sglang,
# downloaded as cp310 manylinux wheels. Output -> /dev/shm (shared disk is saturated), then tarred for transfer.
set -uo pipefail
PY=${PY:-$HOME/miniconda3/envs/tokenflow/bin/python}
R="${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow/reproduction"
OUT=/dev/shm/jlj_tokenflow/wheels310; mkdir -p "$OUT"
grep -v -E "^(sglang|-e |#)" "$R/env/pip_freeze.txt" | grep "==" > "$OUT/requirements_hpc.txt"
echo "pip setuptools wheel setuptools-scm" | tr ' ' '\n' >> "$OUT/requirements_hpc.txt"
export PIP_INDEX_URL=https://repo.huaweicloud.com/repository/pypi/simple
fails=()
while read -r req; do
  "$PY" -m pip download -q --no-deps -d "$OUT" --python-version 3.10 --implementation cp --abi cp310 --abi abi3 --abi none \
    --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64 \
    --platform manylinux_2_27_x86_64 --platform manylinux_2_24_x86_64 --platform linux_x86_64 --platform any \
    --only-binary=:all: "$req" 2>/dev/null || {
      # sdist-only / no cp310 wheel: fetch the sdist (pure-python packages build offline with setuptools)
      "$PY" -m pip download -q --no-deps --no-binary=:all: -d "$OUT" "$req" 2>/dev/null || fails+=("$req"); }
done < "$OUT/requirements_hpc.txt"
echo "FAILED: ${fails[*]:-none}"
du -sh "$OUT"; ls "$OUT" | wc -l
cd /dev/shm/jlj_tokenflow && tar cf wheels310.tar wheels310 && ls -la wheels310.tar && echo WHEELHOUSE_OK
