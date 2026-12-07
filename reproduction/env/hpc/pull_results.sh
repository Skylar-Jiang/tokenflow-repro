#!/usr/bin/env bash
# Pull one HPC results directory (read-only on HPC) into D:\2026fall\os\paper\data_raw_track_a\<name>_<UTC>.tgz,
# record its SHA256 and unpack it into data_raw_track_a/unpacked/<dest>/ (raw, not in git).
# Usage (WSL): pull_results.sh <results subdir on HPC, e.g. r3_fig6> <local dest dir name>
set -euo pipefail
SUB=$1; DEST=$2; P=/data/run01/scxn595/tokenflow-repro
RAW=/mnt/d/2026fall/os/paper/data_raw_track_a; LOCAL=$RAW/unpacked
STAMP=$(date -u +%Y%m%dT%H%M%SZ); T=${SUB}_$STAMP.tgz
pc() { local i; for i in 1 2 3 4 5 6; do papp_cloud "$@" && return 0; sleep 20; done; return 1; }   # gateway is flaky
pc ssh scxn595@bscc-n56r5 "cd $P/results && tar czf $P/$T $SUB && ls -la $P/$T" >/dev/null
pc scp scxn595@bscc-n56r5:$P/$T "$RAW/$T" >/dev/null
pc ssh scxn595@bscc-n56r5 "rm -f $P/$T" >/dev/null
( cd "$RAW" && sha256sum "$T" >> SHA256SUMS.txt && tail -1 SHA256SUMS.txt )
mkdir -p "$LOCAL/$DEST"; tar xzf "$RAW/$T" -C "$LOCAL/$DEST" --strip-components=1
echo "pulled $T -> $LOCAL/$DEST"
