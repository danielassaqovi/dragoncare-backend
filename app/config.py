"""Konfigurasi backend DragonCare.

Semua nilai yang mungkin berubah antar lingkungan dibaca dari environment
variable. Nilai bawaan hanya untuk development lokal.
"""

import os
from pathlib import Path

# backend/ (dua level di atas file ini: app/config.py -> app -> backend)
BASE_DIR = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    """Konfigurasi aplikasi Flask."""

    # --- Server ---------------------------------------------------------
    HOST = os.getenv("FLASK_HOST", "0.0.0.0")
    PORT = _env_int("FLASK_PORT", 5000)
    DEBUG = _env_bool("FLASK_DEBUG", False)

    # --- Model ----------------------------------------------------------
    MODEL_DIR = Path(os.getenv("MODEL_DIR", str(BASE_DIR / "models")))
    DEFAULT_ORGAN = os.getenv("DEFAULT_ORGAN", "batang").strip().lower()

    # Nama file artefak di dalam MODEL_DIR. Metadata (class_mapping &
    # metrics) berasal dari Google Drive dan aman untuk ikut Git; file
    # .tflite di-ignore karena berukuran besar.
    MODEL_FILES = {
        "batang": {
            "model": os.getenv("MODEL_BATANG_FILE", "model_batang.tflite"),
            "class_mapping": os.getenv(
                "CLASS_MAPPING_BATANG_FILE", "class_mapping_batang.json"
            ),
            "metrics": os.getenv("METRICS_BATANG_FILE", "metrics_batang.json"),
        },
        "buah": {
            "model": os.getenv("MODEL_BUAH_FILE", "model_buah.tflite"),
            "class_mapping": os.getenv(
                "CLASS_MAPPING_BUAH_FILE", "class_mapping_buah.json"
            ),
            "metrics": os.getenv("METRICS_BUAH_FILE", "metrics_buah.json"),
        },
    }

    # --- Upload ---------------------------------------------------------
    MAX_CONTENT_LENGTH_MB = _env_int("MAX_CONTENT_LENGTH_MB", 10)
    MAX_CONTENT_LENGTH = MAX_CONTENT_LENGTH_MB * 1024 * 1024
    ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}

    # Ukuran input mengikuti model (224x224). Nilai ini dipakai sebagai
    # fallback jika metadata model tidak menyebutkannya.
    DEFAULT_INPUT_SIZE = 224

    # --- CORS (development) ---------------------------------------------
    # Kosong = CORS dimatikan (default, aman untuk production). Isi dengan
    # origin web development, mis. "http://localhost:8080", atau "*" bila
    # memang diperlukan saat pengujian lokal.
    CORS_ALLOWED_ORIGINS = tuple(
        origin.strip()
        for origin in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    )


class TestConfig(Config):
    """Konfigurasi untuk pengujian otomatis."""

    TESTING = True
    DEBUG = False
