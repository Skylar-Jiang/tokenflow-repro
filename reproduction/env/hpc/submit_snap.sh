#!/usr/bin/env bash
# Submit a job that runs from an immutable snapshot of reproduction/ (scripts + configs, no results).
# Usage (WSL): submit_snap.sh TIME_LIMIT BALANCE_CNY DESC -- ENV=VAL ... (passed to track_a_r3.sh via env)
# The snapshot lands in $P/snaps/<DESC>_<UTC>/ with REPRO_SRC_COMMIT = local HEAD (+ "-dirty" if uncommitted).
set -euo pipefail
TL="$1"; BAL="$2"; DESC="$3"; shift 4
LOCAL=/mnt/d/2026fall/os/paper/TokenFlow; P=/data/run01/scxn595/tokenflow-repro
STAMP=$(date -u +%Y%m%dT%H%M%SZ); SNAP=snaps/${DESC}_$STAMP
commit=$(git -C "$LOCAL" rev-parse --short=9 HEAD)
git -C "$LOCAL" diff --quiet HEAD -- reproduction python || commit="$commit-dirty"
tmp=$(mktemp -d); mkdir -p "$tmp/$SNAP"
tar -C "$LOCAL" --exclude='reproduction/results' --exclude='__pycache__' -cf - reproduction | tar -C "$tmp/$SNAP" -xf -
echo "$commit" > "$tmp/$SNAP/REPRO_SRC_COMMIT"
tar -C "$tmp" -czf "$tmp/snap.tgz" "$SNAP"
papp_cloud scp "$tmp/snap.tgz" scxn595@bscc-n56r5:$P/snap_upload.tgz >/dev/null
papp_cloud ssh scxn595@bscc-n56r5 "cd $P && tar xzf snap_upload.tgz && rm snap_upload.tgz && chmod -R a-w $SNAP && ls $SNAP"
rm -rf "$tmp"
cd "$LOCAL/reproduction/env/hpc"
bash submit.sh "$TL" "$BAL" "$DESC" -- env REPO=$P/$SNAP "$@" bash $P/$SNAP/reproduction/env/hpc/track_a_r3.sh
