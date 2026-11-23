#!/usr/bin/env bash
# Download the fixed Gene Ontology ontology file. IA weights are shipped in src/IA.txt.
set -euo pipefail
DEST="${1:-$(dirname "$0")/../third_party}"
mkdir -p "$DEST"
FILE="$DEST/go.obo"
URL="https://release.geneontology.org/2025-06-01/ontology/go.obo"
if [[ -s "$FILE" ]]; then
  echo "GO OBO already exists: $FILE"
elif command -v curl >/dev/null 2>&1; then
  curl -fL "$URL" -o "$FILE"
elif command -v wget >/dev/null 2>&1; then
  wget -O "$FILE" "$URL"
else
  echo "Install curl or wget to download $URL" >&2
  exit 1
fi
[[ -s "$FILE" ]] || { echo "Download failed: $FILE is empty" >&2; exit 1; }
echo "GO OBO ready: $FILE"
