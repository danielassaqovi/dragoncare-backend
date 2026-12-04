# Image runtime DragonCare backend (FastAPI + Uvicorn + TFLite).
#
# Build:
#   docker build -t dragoncare-backend .
#
# Jalankan:
#   docker run --rm -p 5000:5000 dragoncare-backend
#
# Catatan: file model .tflite tidak ada di Git. Letakkan di folder models/
# sebelum build (lihat README bagian 4) agar image benar-benar siap pakai.

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_HOST=0.0.0.0 \
    APP_PORT=5000

WORKDIR /app

# libgomp1 dibutuhkan runtime LiteRT (OpenMP).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt

COPY app ./app
COPY run.py ./
COPY scripts/healthcheck.py ./scripts/healthcheck.py
COPY models ./models

# Jangan berjalan sebagai root.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD ["python", "scripts/healthcheck.py"]

# Satu worker: setiap worker memuat model sendiri (~13 MB model + runtime),
# jadi menambah worker menggandakan pemakaian RAM tanpa mempercepat
# inferensi CPU-bound secara berarti.
CMD ["sh", "-c", "exec uvicorn run:app --host \"${APP_HOST:-0.0.0.0}\" --port \"${APP_PORT:-5000}\" --proxy-headers --forwarded-allow-ips='*' --workers 1"]
