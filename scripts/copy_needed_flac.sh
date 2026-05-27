#!/usr/bin/env bash
# Copy only the 1000 fine-tuning FLAC files from SOURCE_DIR to DEST_DIR.
#
# Usage:
#   bash scripts/copy_needed_flac.sh SOURCE_DIR DEST_DIR
#
# SOURCE_DIR — directory containing D_XXXXXXX.flac files (flat, no subdirs)
# DEST_DIR   — destination directory

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 SOURCE_DIR DEST_DIR" >&2
    exit 1
fi

SOURCE_DIR="$1"
DEST_DIR="$2"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JSON_PATH="$REPO_ROOT/02_dataset_preparation/data/finetune_train_files.json"

mkdir -p "$DEST_DIR"

TOTAL=$(python3 -c "import json; print(len(json.load(open('$JSON_PATH'))))")
echo "Files needed : $TOTAL"
echo "Source       : $SOURCE_DIR"
echo "Destination  : $DEST_DIR"
echo ""

COPIED=0
MISSING=0

while IFS= read -r fname; do
    src="$SOURCE_DIR/${fname}.flac"
    if [[ -f "$src" ]]; then
        cp "$src" "$DEST_DIR/"
        COPIED=$(( COPIED + 1 ))
    else
        echo "  [MISSING] ${fname}.flac"
        MISSING=$(( MISSING + 1 ))
    fi
done < <(python3 -c "
import json
for e in json.load(open('$JSON_PATH')):
    print(e['filename'])
")

echo ""
echo "=============================="
echo "  Copied  : $COPIED / $TOTAL"
[[ $MISSING -gt 0 ]] && echo "  Missing : $MISSING"
echo "  Dest    : $DEST_DIR"
echo "=============================="
