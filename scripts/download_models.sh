#!/usr/bin/env bash
# Mengunduh artefak model DragonCare dari Google Drive ke models/.
#
# Butuh gdown:  pip install -r requirements-dev.txt
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/models"
FOLDER_URL="https://drive.google.com/drive/folders/1Q_qds6RbJJjrTbcNIP5ry8C9a-Kialy3"

mkdir -p "$DEST"

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON="$ROOT/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

if ! "$PYTHON" -c "import gdown" >/dev/null 2>&1; then
  echo "gdown belum terpasang." >&2
  echo "Jalankan: $PYTHON -m pip install -r requirements-dev.txt" >&2
  exit 1
fi

FILES=(
  "model_batang.tflite"
  "class_mapping_batang.json"
  "metrics_batang.json"
  "model_buah.tflite"
  "class_mapping_buah.json"
  "metrics_buah.json"
)

missing=()
for f in "${FILES[@]}"; do
  [[ -f "$DEST/$f" ]] || missing+=("$f")
done

if [[ ${#missing[@]} -eq 0 ]]; then
  echo "Semua artefak model sudah ada di models/. Tidak ada yang diunduh."
  exit 0
fi

echo "Artefak yang belum ada: ${missing[*]}"
echo "Mengunduh folder model dari Google Drive..."

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

"$PYTHON" -m gdown --folder "$FOLDER_URL" -O "$TMP_DIR/models_download"

copied=0
for f in "${missing[@]}"; do
  src="$(find "$TMP_DIR/models_download" -type f -name "$f" -print -quit)"
  if [[ -n "$src" ]]; then
    cp "$src" "$DEST/$f"
    echo "  + $f"
    copied=$((copied + 1))
  else
    echo "  ! $f tidak ditemukan di folder Drive" >&2
  fi
done

echo
echo "Selesai: $copied file disalin ke models/."
echo "Verifikasi: ls -lh models/"
