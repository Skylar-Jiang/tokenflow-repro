#!/usr/bin/env bash
# Download a model from ModelScope with curl and verify every file's SHA256 against the ModelScope API.
# Usage: download_modelscope.sh MODEL_ID DEST_DIR      e.g. LLM-Research/Meta-Llama-3-8B-Instruct
# (hf-mirror measured ~0.3 MB/s for LFS blobs from the lab; ModelScope ~9 MB/s, 2026-11-30)
set -euo pipefail
ID="$1"; DEST="$2"; mkdir -p "$DEST"
API="https://www.modelscope.cn/api/v1/models/$ID/repo/files?Revision=master&Recursive=true"
curl -s "$API" > "$DEST/.ms_files.json"
python3 - "$DEST/.ms_files.json" > "$DEST/.ms_manifest" <<'EOF'
import json,sys
for f in json.load(open(sys.argv[1]))["Data"]["Files"]:
    if f["Type"]=="blob" and not f["Path"].startswith("original/"):
        print(f["Path"], f["Sha256"])
EOF
while read -r f sha; do
  mkdir -p "$DEST/$(dirname "$f")"
  if [[ -f "$DEST/$f" ]] && echo "$sha  $DEST/$f" | sha256sum -c --quiet 2>/dev/null; then echo "ok(cached) $f"; continue; fi
  ok=0
  for attempt in $(seq ${MS_ATTEMPTS:-30}); do
    curl -sL -C - --retry 10 --retry-delay 5 -o "$DEST/$f" "https://www.modelscope.cn/models/$ID/resolve/master/$f" || true
    if echo "$sha  $DEST/$f" | sha256sum -c --quiet 2>/dev/null; then ok=1; break; fi
    # a complete-size file with a wrong hash is corrupt -> restart it; a short file is resumed next attempt
    want=$(python3 -c "import json,sys;print([x['Size'] for x in json.load(open(sys.argv[1]))['Data']['Files'] if x['Path']==sys.argv[2]][0])" "$DEST/.ms_files.json" "$f")
    have=$(stat -c %s "$DEST/$f" 2>/dev/null || echo 0)
    (( have >= want )) && rm -f "$DEST/$f"
    echo "retry $attempt $f ($have/$want)"; sleep 5
  done
  (( ok )) && echo "ok $f" || { echo "SHA MISMATCH $f"; exit 1; }
done < "$DEST/.ms_manifest"
cp "$DEST/.ms_manifest" "$DEST/SHA256_MANIFEST.txt"
echo "done $ID"
