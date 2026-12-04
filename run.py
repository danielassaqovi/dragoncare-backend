"""Entry point untuk menjalankan backend DragonCare.

Pengembangan lokal:

    python run.py

Production / container (bisa multi-worker, tapi ingat setiap worker memuat
model sendiri sehingga kebutuhan RAM bertambah):

    uvicorn run:app --host 0.0.0.0 --port 5000 --workers 1
"""

from __future__ import annotations

import uvicorn

from app import create_app
from app.config import Config

app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=Config.HOST,
        port=Config.PORT,
        log_level="debug" if Config.DEBUG else "info",
    )
