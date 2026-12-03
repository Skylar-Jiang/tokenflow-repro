#!/usr/bin/env bash
set -euo pipefail
session="${1:?session required}"
cuda=/usr/local/cuda-12.8
out="$session/analysis/mapped-copy"
mkdir -p "$out"
"$cuda/bin/nvcc" -std=c++17 -O3 -arch=sm_120 repro/retry/mapped_copy.cu -o "$out/mapped-copy"
export LD_LIBRARY_PATH="$cuda/lib64:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
for backend in direct hybrid both-mapped; do
  for mode in parallel serial; do
    name="$backend-$mode"
    timeout 30 "$out/mapped-copy" "$backend" "$mode" > "$out/$name.csv" 2> "$out/$name.log" && rc=0 || rc=$?
    echo "$name $rc"
    printf '%s\n' "$rc" > "$out/$name.exit"
  done
done
for mode in parallel serial; do
  timeout 40 "$cuda/bin/nsys" profile --trace=cuda --sample=none --cpuctxsw=none -o "$out/nsys-hybrid-$mode" \
    "$out/mapped-copy" hybrid "$mode" > "$out/nsys-hybrid-$mode.log" 2>&1 && rc=0 || rc=$?
  if [ "$rc" = 0 ]; then
    "$cuda/bin/nsys" export --type=sqlite "$out/nsys-hybrid-$mode.nsys-rep" >> "$out/nsys-hybrid-$mode.log" 2>&1 || true
  fi
done
