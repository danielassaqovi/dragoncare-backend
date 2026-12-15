"""Konfigurasi backend DragonCare.

Semua nilai yang mungkin berubah antar lingkungan dibaca dari environment
variable. Nilai bawaan hanya untuk development lokal.

Sejak migrasi ke FastAPI, prefix yang dipakai adalah ``APP_``. Prefix lama
``FLASK_*`` masih diterima agar skrip dan dokumentasi lama tidak langsung
rusak; nilai ``APP_*`` selalu menang bila keduanya diisi.
"""

import os
from pathlib import Path

# backend/ (dua level di atas file ini: app/config.py -> app -> backend)
BASE_DIR = Path(__file__).resolve().parent.parent


def _env_first(*names: str) -> str | None:
    """Kembalikan nilai environment pertama yang terisi dari ``names``."""
    for name in names:
        raw = os.getenv(name)
        if raw is not None and raw.strip() != "":
            return raw.strip()
    return None


def _env_int(names: tuple[str, ...], default: int) -> int:
    raw = _env_first(*names)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(names: tuple[str, ...], default: float) -> float:
    raw = _env_first(*names)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(names: tuple[str, ...], default: bool) -> bool:
    raw = _env_first(*names)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


class Config:
    """Konfigurasi aplikasi FastAPI."""

    # --- Server ---------------------------------------------------------
    HOST = _env_first("APP_HOST", "FLASK_HOST") or "0.0.0.0"
    PORT = _env_int(("APP_PORT", "FLASK_PORT"), 5000)
    DEBUG = _env_bool(("APP_DEBUG", "FLASK_DEBUG"), False)

    # Dokumentasi interaktif (/docs, /redoc, /openapi.json). Boleh dimatikan
    # di production bila kontrak API tidak ingin dipublikasikan.
    DOCS_ENABLED = _env_bool(("APP_DOCS_ENABLED",), True)

    # --- Model ----------------------------------------------------------
    MODEL_DIR = Path(_env_first("MODEL_DIR") or str(BASE_DIR / "models"))
    DEFAULT_ORGAN = (_env_first("DEFAULT_ORGAN") or "batang").lower()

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

    # --- Gatekeeper (Deteksi Buah/Batang Naga vs Non-Target) -------------
    GATEKEEPER_ENABLED = _env_bool(("GATEKEEPER_ENABLED",), True)
    GATEKEEPER_FILES = {
        "model": os.getenv("MODEL_GATEKEEPER_FILE", "model_gatekeeper.tflite"),
        "class_mapping": os.getenv(
            "CLASS_MAPPING_GATEKEEPER_FILE", "class_mapping_gatekeeper.json"
        ),
        "metrics": os.getenv("METRICS_GATEKEEPER_FILE", "metrics_gatekeeper.json"),
    }
    GATEKEEPER_THRESHOLD_ENV = _env_first("GATEKEEPER_THRESHOLD")
    GATEKEEPER_THRESHOLD = _env_float(("GATEKEEPER_THRESHOLD",), 0.45)

    # --- Upload ---------------------------------------------------------
    MAX_CONTENT_LENGTH_MB = _env_int(("MAX_CONTENT_LENGTH_MB",), 10)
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
        for origin in (_env_first("CORS_ALLOWED_ORIGINS") or "").split(",")
        if origin.strip()
    )

    # --- Metadata API ---------------------------------------------------
    API_TITLE = "DragonCare API"
    API_VERSION = "1.0.0"
    API_DESCRIPTION = (
        "REST API untuk klasifikasi kondisi batang dan buah naga dari foto. "
        "Model TFLite dimuat sekali saat startup; endpoint tidak melatih ulang "
        "model.\n\n"
        "Semua respons, termasuk error, memakai field `success`. Bentuk error "
        "selalu `{\"success\": false, \"error\": {\"code\", \"message\"}}`."
    )


class TestConfig(Config):
    """Konfigurasi untuk pengujian otomatis."""

    TESTING = True
    DEBUG = False
    DOCS_ENABLED = True
