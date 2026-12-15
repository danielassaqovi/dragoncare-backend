"""Entry point untuk menjalankan backend DragonCare.

Pengembangan lokal:

    python run.py

Production / container (bisa multi-worker, tapi ingat setiap worker memuat
model sendiri sehingga kebutuhan RAM bertambah):

    uvicorn run:app --host 0.0.0.0 --port 5000 --workers 1
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import uvicorn


def _load_dotenv(env_path: Path) -> None:
    """Muat .env lokal tanpa menimpa environment variable yang sudah disetel."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


_BASE_DIR = Path(__file__).resolve().parent
_load_dotenv(_BASE_DIR / ".env")

if not os.getenv("CORS_ALLOWED_ORIGINS") and os.getenv("WEB_PORT"):
    _web_port = os.environ["WEB_PORT"].strip()
    if _web_port:
        os.environ["CORS_ALLOWED_ORIGINS"] = (
            f"http://localhost:{_web_port},http://127.0.0.1:{_web_port}"
        )

from app import create_app  # noqa: E402
from app.config import Config  # noqa: E402

app = create_app()
logger = logging.getLogger("dragoncare.startup")


if __name__ == "__main__":
    if Config.CORS_ALLOWED_ORIGINS:
        logger.info("CORS aktif untuk origin: %s", ", ".join(Config.CORS_ALLOWED_ORIGINS))
    else:
        logger.info(
            "CORS nonaktif (setel CORS_ALLOWED_ORIGINS atau WEB_PORT di .env bila memakai Flutter Web)."
        )
    uvicorn.run(
        app,
        host=Config.HOST,
        port=Config.PORT,
        log_level="debug" if Config.DEBUG else "info",
    )
