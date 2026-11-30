#!/usr/bin/env bash
# Download model weights and the ShareGPT file through hf-mirror with plain curl (resumable).
# Usage: download_assets.sh REPO_ID DEST_DIR [REVISION]     (model)
#        download_assets.sh --sharegpt DEST_FILE
set -euo pipefail
EP="${HF_ENDPOINT:-https://hf-mirror.com}"
if [[ "$1" == "--sharegpt" ]]; then
  mkdir -p "$(dirname "$2")"
  curl -L -C - --retry 10 --retry-delay 5 -o "$2" \
    "$EP/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json"
  sha256sum "$2" | tee "$2.sha256"
  exit 0
fi
REPO="$1"; DEST="$2"; REV="${3:-main}"
mkdir -p "$DEST"
curl -sL "$EP/api/models/$REPO/revision/$REV" > "$DEST/.hf_api.json"
python3 - "$DEST/.hf_api.json" > "$DEST/.files" <<'EOF'
import json,sys; d=json.load(open(sys.argv[1]))
print(d["sha"], file=sys.stderr)
for s in d["siblings"]:
    f=s["rfilename"]
    if f.startswith("original/"):  # skip duplicate consolidated .pth weights
        continue
    print(f)
EOF
while read -r f; do
  mkdir -p "$DEST/$(dirname "$f")"
  curl -sL -C - --retry 10 --retry-delay 5 -o "$DEST/$f" "$EP/$REPO/resolve/$REV/$f"
  echo "got $f"
done < "$DEST/.files"
(cd "$DEST" && sha256sum *.safetensors > SHA256SUMS)
echo "done $REPO"
