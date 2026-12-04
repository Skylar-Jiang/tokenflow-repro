#!/usr/bin/env bash
# Build Track B's adapted source snapshot from THIS tree with the teammate's unmodified script
# (integration/rtx5060-full-20261203/runner/repro/full/prepare_adaptation.py + policy_ext.py).
set -euo pipefail
REPO="${REPRO_ROOT:-$HOME/tokenflow-repro}/TokenFlow"
W=$(mktemp -d); OUT=${1:-/dev/shm/jlj_tokenflow/trackb_adapted}
mkdir -p "$W/root/repro/full" "$OUT/environment"; rm -rf "$OUT/paper-adapted-source"
cp "$REPO"/integration/rtx5060-full-20261203/runner/repro/full/{prepare_adaptation.py,policy_ext.py} "$W/root/repro/full/"
ln -s "$REPO/python" "$W/root/python"
"${PY:-python3}" "$W/root/repro/full/prepare_adaptation.py" "$OUT"
cat "$OUT/environment/adaptation.json"
# Table 2 tree = adapted tree + Track B host-eviction fix (her prepare_ablation.py, unmodified; it copies
# $OUT/paper-profiled-source -> $OUT/paper-ablation-source and patches mem_cache/hiradix_cache.py)
cp "$REPO"/integration/rtx5060-full-20261203/runner/repro/full/prepare_ablation.py "$W/root/repro/full/"
rm -rf "$OUT/paper-ablation-source" "$OUT/paper-profiled-source"
ln -s "$OUT/paper-adapted-source" "$OUT/paper-profiled-source"
"${PY:-python3}" "$W/root/repro/full/prepare_ablation.py" "$OUT"; rm -f "$OUT/paper-profiled-source"
cat "$OUT/environment/host-eviction-sha256.json"; rm -rf "$W"; echo TRACKB_ADAPTED_OK
