#!/usr/bin/env bash
# Submit a job that runs from an immutable snapshot of reproduction/ (scripts + configs, no results).
# Usage (WSL): submit_snap.sh TIME_LIMIT BALANCE_CNY DESC -- ENV=VAL ... (passed to track_a_r3.sh via env)
# The snapshot lands in $P/snaps/<DESC>_<UTC>/ with REPRO_SRC_COMMIT = $SNAP_COMMIT.
set -euo pipefail
TL="$1"; BAL="$2"; DESC="$3"; shift 4
LOCAL=/mnt/d/2026fall/os/paper/TokenFlow; P=/data/run01/scxn595/tokenflow-repro
STAMP=$(date -u +%Y%m%dT%H%M%SZ); SNAP=snaps/${DESC}_$STAMP
# git status over /mnt/d is very slow from WSL: the caller passes SNAP_COMMIT (computed on the Windows side,
# with "-dirty" appended if reproduction/ or python/ differ from HEAD)
commit=${SNAP_COMMIT:?set SNAP_COMMIT}
tmp=$(mktemp -d); mkdir -p "$tmp/$SNAP"
tar -C "$LOCAL" --exclude='reproduction/results' --exclude='__pycache__' -cf - reproduction | tar -C "$tmp/$SNAP" -xf -
# shell scripts and configs with CRLF line endings fail under bash on the cluster: refuse to submit
crlf=$(grep -rlI $'\r' "$tmp/$SNAP/reproduction" --include='*.sh' --include='*.env' --include='*.sbatch' || true)
[[ -z $crlf ]] || { echo "CRLF line endings in: $crlf" >&2; rm -rf "$tmp"; exit 4; }
echo "$commit" > "$tmp/$SNAP/REPRO_SRC_COMMIT"
tar -C "$tmp" -czf "$tmp/snap.tgz" "$SNAP"
papp_cloud scp "$tmp/snap.tgz" scxn595@bscc-n56r5:$P/snap_upload.tgz >/dev/null
papp_cloud ssh scxn595@bscc-n56r5 "cd $P && tar xzf snap_upload.tgz && rm snap_upload.tgz && chmod -R a-w $SNAP && ls $SNAP"
rm -rf "$tmp"
cd "$LOCAL/reproduction/env/hpc"
bash submit.sh "$TL" "$BAL" "$DESC" -- env REPO=$P/$SNAP "$@" bash $P/$SNAP/reproduction/env/hpc/track_a_r3.sh
