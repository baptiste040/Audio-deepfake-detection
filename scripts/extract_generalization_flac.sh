#!/usr/bin/env bash
# Extract only the 280 generalization-test FLAC files from the ASVspoof5 tar archives.
#
# Usage:
#   bash scripts/extract_generalization_flac.sh TAR_DIR OUTPUT_DIR
#
# TAR_DIR    — directory containing flac_D_aa.tar, flac_D_ab.tar, flac_D_ac.tar
# OUTPUT_DIR — destination; files land at OUTPUT_DIR/flac_D/D_XXXXXXX.flac
#
# Example:
#   bash scripts/extract_generalization_flac.sh /data/asvspoof5 /home/allainb/asvspoof5/audio

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 TAR_DIR OUTPUT_DIR" >&2
    exit 1
fi

TAR_DIR="$1"
OUTPUT_DIR="$2"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JSON_PATH="$REPO_ROOT/02_dataset_preparation/data/generalization_test_files.json"

if ! command -v python3 &>/dev/null; then
    echo "ERROR: python3 is required to parse the JSON file list." >&2
    exit 1
fi

FILELIST_TMP="$(mktemp /tmp/generalization_flac_list.XXXXXX)"
trap 'rm -f "$FILELIST_TMP"' EXIT

python3 - <<EOF > "$FILELIST_TMP"
import json
data = json.load(open("$JSON_PATH"))
for entry in data:
    print(f"flac_D/{entry['filename']}.flac")
EOF

TOTAL=$(wc -l < "$FILELIST_TMP")
echo "Files needed : $TOTAL"
echo "TAR_DIR      : $TAR_DIR"
echo "OUTPUT_DIR   : $OUTPUT_DIR"
echo ""

mkdir -p "$OUTPUT_DIR"

TARS=("flac_D_aa.tar" "flac_D_ab.tar" "flac_D_ac.tar")
EXTRACTED=0

for TAR_NAME in "${TARS[@]}"; do
    TAR_PATH="$TAR_DIR/$TAR_NAME"

    if [[ ! -f "$TAR_PATH" ]]; then
        echo "  [SKIP] $TAR_NAME not found in $TAR_DIR"
        continue
    fi

    echo "  [tar] Scanning $TAR_NAME ..."

    MEMBERS_TMP="$(mktemp /tmp/generalization_members.XXXXXX)"
    tar -tf "$TAR_PATH" | grep -Ff "$FILELIST_TMP" > "$MEMBERS_TMP" || true
    COUNT_IN_TAR=$(wc -l < "$MEMBERS_TMP")

    if [[ "$COUNT_IN_TAR" -eq 0 ]]; then
        echo "  [SKIP] No needed files in $TAR_NAME"
        rm -f "$MEMBERS_TMP"
        continue
    fi

    echo "  [tar] Extracting $COUNT_IN_TAR files from $TAR_NAME ..."
    tar -xf "$TAR_PATH" -C "$OUTPUT_DIR" --files-from="$MEMBERS_TMP"
    rm -f "$MEMBERS_TMP"

    EXTRACTED=$(( EXTRACTED + COUNT_IN_TAR ))
    echo "  [tar] Done — $EXTRACTED / $TOTAL extracted so far"
    echo ""
done

ON_DISK=$(python3 - <<EOF
import json, os
data = json.load(open("$JSON_PATH"))
found = sum(
    1 for e in data
    if os.path.exists(os.path.join("$OUTPUT_DIR", "flac_D", e["filename"] + ".flac"))
)
print(found)
EOF
)

echo "=============================="
echo "Extraction complete."
echo "  Expected  : $TOTAL"
echo "  On disk   : $ON_DISK"
if [[ "$ON_DISK" -lt "$TOTAL" ]]; then
    echo "  Missing   : $(( TOTAL - ON_DISK ))  (may be in other tar splits)"
fi
echo "  Output    : $OUTPUT_DIR/flac_D/"
echo "=============================="
