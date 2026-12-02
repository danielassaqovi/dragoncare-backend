#!/usr/bin/env bash
# Menjalankan server backend DragonCare.
#
# Contoh:
#   ./scripts/run_backend.sh
#   FLASK_PORT=5002 ./scripts/run_backend.sh
#   WEB_PORT=8090 ./scripts/run_backend.sh   # aktifkan CORS untuk Flutter Web
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Pilih interpreter: $PYTHON bila diisi, lalu venv lokal, lalu python3.
PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  if [[ -x .venv/bin/python ]]; then
    PYTHON=".venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

export FLASK_HOST="${FLASK_HOST:-0.0.0.0}"
export FLASK_PORT="${FLASK_PORT:-5000}"

# CORS hanya diaktifkan bila WEB_PORT diberikan, agar origin web
# development otomatis cocok tanpa perlu menghafal URL.
if [[ -z "${CORS_ALLOWED_ORIGINS:-}" && -n "${WEB_PORT:-}" ]]; then
  export CORS_ALLOWED_ORIGINS="http://localhost:${WEB_PORT},http://127.0.0.1:${WEB_PORT}"
fi

echo "Menjalankan backend di http://${FLASK_HOST}:${FLASK_PORT}"
[[ -n "${CORS_ALLOWED_ORIGINS:-}" ]] && echo "CORS: ${CORS_ALLOWED_ORIGINS}"
echo "Cek status: curl -s http://127.0.0.1:${FLASK_PORT}/api/health"

exec "$PYTHON" run.py
