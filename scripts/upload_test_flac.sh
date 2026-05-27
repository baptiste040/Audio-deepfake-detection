#!/usr/bin/env bash
# List all 100 test FLAC filenames and optionally copy them from a Windows path.
#
# Usage — just list the filenames:
#   bash scripts/upload_test_flac.sh
#
# Usage — copy from Windows Downloads to DEST_DIR:
#   bash scripts/upload_test_flac.sh SOURCE_DIR DEST_DIR
#
# Default SOURCE_DIR: /mnt/c/Users/DELL/Downloads/flac_D/flac_D
# Default DEST_DIR  : /home/allainb/asvspoof5/audio/flac_D

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET_FILE="$REPO_ROOT/02_dataset_preparation/data/target_files_100.txt"

SOURCE_DIR="${1:-/mnt/c/Users/DELL/Downloads/flac_D/flac_D}"
DEST_DIR="${2:-/home/allainb/asvspoof5/audio/flac_D}"

# Extract bare filenames (D_XXXXXXXXX.flac) from the target list
mapfile -t FILENAMES < <(sed 's|flac_D/||' "$TARGET_FILE")

echo "=== 100 test FLAC filenames ==="
printf '%s\n' "${FILENAMES[@]}"
echo ""
echo "Total: ${#FILENAMES[@]}"
echo ""

# If no args, stop here — just listing was the goal
if [[ $# -eq 0 ]]; then
    echo "To copy from Windows: bash scripts/upload_test_flac.sh SOURCE_DIR DEST_DIR"
    echo "  Default source: $SOURCE_DIR"
    exit 0
fi

# Copy mode
echo "Source : $SOURCE_DIR"
echo "Dest   : $DEST_DIR"
echo ""
mkdir -p "$DEST_DIR"

COPIED=0
MISSING=0
for fname in "${FILENAMES[@]}"; do
    src="$SOURCE_DIR/$fname"
    if [[ -f "$src" ]]; then
        cp "$src" "$DEST_DIR/"
        COPIED=$(( COPIED + 1 ))
    else
        echo "  [MISSING] $fname"
        MISSING=$(( MISSING + 1 ))
    fi
done

echo ""
echo "=============================="
echo "  Copied  : $COPIED / ${#FILENAMES[@]}"
[[ $MISSING -gt 0 ]] && echo "  Missing : $MISSING"
echo "  Dest    : $DEST_DIR"
echo "=============================="
