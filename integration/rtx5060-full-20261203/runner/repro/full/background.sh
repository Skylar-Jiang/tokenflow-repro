#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
session="${1:?session required}"
shift
mkdir -p "$session/control" "$session/environment"
exec 9>"$session/control/gpu-v2.lock"
flock -n 9 || { echo "Another campaign owns the GPU lock"; exit 1; }
py="$HOME/TokenFlow_Project/.venv/bin/python"
original="$HOME/TokenFlow_Project/TokenFlow/kvoffload/results/rtx5060_qwen05b_20261202/session-20261202-180357-EwbsiT"
export PYTHONPATH="$PWD/python" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
if [ ! -s "$session/requests/manifest.json" ]; then
  "$py" repro/full/fixtures.py "$session" > "$session/control/fixtures.log" 2>&1
fi
restore_needed=0
restore() {
  local status=$?
  if [ "$restore_needed" = 1 ]; then
    env -u PYTHONPATH bash "$original/environment/restore-previous-server.sh" "$session" 9>&- > "$session/control/restore.log" 2>&1 && rc=0 || rc=$?
    printf '%s\n' "$rc" > "$session/control/restore.exit"
  fi
  exit "$status"
}
trap restore EXIT
pid=$(ss -ltnpH '( sport = :30000 )' | sed -nE 's/.*pid=([0-9]+).*/\1/p')
if [ -n "$pid" ]; then
  test -z "$(ss -tnH state established '( sport = :30000 )')"
  "$py" - "$pid" "$original/environment/previous-server.argv" <<'PY'
from pathlib import Path
import sys
assert (Path("/proc")/sys.argv[1]/"cmdline").read_bytes().rstrip(b"\0") == Path(sys.argv[2]).read_bytes().rstrip(b"\0"), "Original service argv differs"
PY
  cp --update=none "$original/environment/previous-server.argv" "$session/environment/"
  kill -TERM "$pid"
  restore_needed=1
  for i in $(seq 1 25); do
    if ! ss -ltnH '( sport = :30000 )' | grep -q .; then break; fi
    sleep 1
  done
fi
for phase in "$@"; do
  if [ "$phase" = io-probe ]; then
    task=(repro/full/io_probe.py "$session")
  elif [ "$phase" = mapped-copy ]; then
    bash repro/retry/run_mapped_probe.sh "$session" > "$session/control/$phase.log" 2>&1 && rc=0 || rc=$?
    printf '%s\n' "$rc" > "$session/control/$phase.exit"
    if [ "$rc" != 0 ]; then exit "$rc"; fi
    continue
  elif [ "$phase" = hybrid-data-check ]; then
    export PYTHONPATH="$session/paper-hybrid-batched-source/python"
    task=(repro/retry/golden_scatter.py)
  elif [[ "$phase" = kernel-* || "$phase" = hybrid-* || "$phase" = andes-* ]]; then
    task=(repro/retry/kernel_matrix.py "$session" "$phase")
  else
    task=(repro/full/matrix.py "$session" "$phase")
  fi
  "$py" -u "${task[@]}" > "$session/control/$phase.log" 2>&1 && rc=0 || rc=$?
  printf '%s\n' "$rc" > "$session/control/$phase.exit"
  if [ "$rc" != 0 ]; then
    case "$phase" in
      io-probe|priority-diagnostic|event-overhead) ;;
      *) exit "$rc" ;;
    esac
  fi
done
