#!/usr/bin/env bash
# Copy model + ShareGPT into RAM (/dev/shm) because the shared /home disk is heavily contended.
# Verifies SHA256 of every model file. Remove with: rm -rf /dev/shm/jlj_tokenflow
set -euo pipefail
SRC="${REPRO_ROOT:-$HOME/tokenflow-repro}"; DST=/dev/shm/jlj_tokenflow
mkdir -p "$DST/data" "$DST/Meta-Llama-3-8B-Instruct"
cp "$SRC/data/ShareGPT_V3_unfiltered_cleaned_split.json" "$DST/data/"
(cd "$DST/data" && sha256sum -c "$SRC/data/ShareGPT_V3_unfiltered_cleaned_split.json.sha256" 2>/dev/null || \
  echo "$(awk '{print $1}' "$SRC/data/ShareGPT_V3_unfiltered_cleaned_split.json.sha256")  ShareGPT_V3_unfiltered_cleaned_split.json" | sha256sum -c)
for f in "$SRC"/models/Meta-Llama-3-8B-Instruct/*; do
  echo "copy $(basename "$f") $(date +%T)"; dd if="$f" of="$DST/Meta-Llama-3-8B-Instruct/$(basename "$f")" bs=16M status=none
done
cp "$SRC"/models/Meta-Llama-3-8B-Instruct/.ms_* "$SRC"/models/Meta-Llama-3-8B-Instruct/.gitattributes "$DST/Meta-Llama-3-8B-Instruct/" 2>/dev/null || true
cd "$DST/Meta-Llama-3-8B-Instruct"
while read -r f sha; do echo "$sha  $f"; done < SHA256_MANIFEST.txt | sha256sum -c --quiet
echo "COPY_OK $(date +%T)"; du -sh "$DST"
