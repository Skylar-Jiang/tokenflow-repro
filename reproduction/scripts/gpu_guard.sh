#!/usr/bin/env bash
# Print the GPU memory (MiB) used on GPU_ID by compute processes that are NOT ours (server process group /
# our user) and not the idle desktop daemon. Used to refuse/flag runs that would share the GPU.
# Usage: gpu_guard.sh [OUR_PGID]
GPU_ID=${GPU_ID:-0}; OUR="${1:-}"
total=0
while IFS=, read -r pid mem; do
  pid=${pid// /}; mem=${mem// /}; [[ -z "$pid" ]] && continue
  user=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
  pg=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
  [[ -n "$OUR" && "$pg" == "$OUR" ]] && continue
  (( mem < 1000 )) && continue          # tiny desktop/X processes (gnome-remote-desktop ~0.4 GiB)
  total=$((total + mem)); echo "foreign pid=$pid user=$user mem=${mem}MiB" >&2
done < <(nvidia-smi -i "$GPU_ID" --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
echo "$total"
