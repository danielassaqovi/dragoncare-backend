"""Application factory DragonCare (FastAPI).

Model dimuat **satu kali** saat aplikasi dibuat, bukan per request. Jika
salah satu model gagal dimuat, server tetap hidup dan ``/api/health``
melaporkan error per organ — aplikasi klien mendapat pesan yang jelas
alih-alih koneksi putus.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import Config
from .errors import register_error_handlers
from .middleware import MaxBodySizeMiddleware
from .routes.prediction import api
from .schemas import RootResponse
from .services.model_service import ModelService


def _configure_logging(config_object: type[Config]) -> None:
    logging.basicConfig(
        level=logging.DEBUG if config_object.DEBUG else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def create_app(config_object: type[Config] = Config) -> FastAPI:
    _configure_logging(config_object)

    # Model dimuat sekali saat startup, bukan per request.
    service = ModelService(config_object)
    service.load_all()

    docs_enabled = bool(config_object.DOCS_ENABLED)
    app = FastAPI(
        title=config_object.API_TITLE,
        version=config_object.API_VERSION,
        description=config_object.API_DESCRIPTION,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
        contact={
            "name": "DragonCare PBL Kelompok 1",
            "url": "https://github.com/ArjnCrly/PBL-Semester-5-Kelompok-1",
        },
        license_info={"name": "Academic project"},
    )

    app.state.model_service = service
    app.state.config = config_object

    # CORS hanya aktif jika CORS_ALLOWED_ORIGINS diisi (kebutuhan development
    # Flutter Web). Default tidak mengubah perilaku API untuk mobile.
    cors_origins = config_object.CORS_ALLOWED_ORIGINS or ()
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type"],
            allow_credentials=False,
        )

    # Ditambahkan paling akhir agar menjadi lapisan terluar: request yang
    # kebesaran ditolak sebelum menyentuh router atau model.
    app.add_middleware(
        MaxBodySizeMiddleware,
        max_bytes=config_object.MAX_CONTENT_LENGTH,
        max_mb=config_object.MAX_CONTENT_LENGTH_MB,
    )

    register_error_handlers(
        app, max_content_length_mb=config_object.MAX_CONTENT_LENGTH_MB
    )

    app.include_router(api)

    @app.get(
        "/",
        response_model=RootResponse,
        tags=["meta"],
        summary="Informasi singkat layanan",
    )
    def root() -> RootResponse:
        return RootResponse(
            name=config_object.API_TITLE,
            version=config_object.API_VERSION,
            docs="/docs" if docs_enabled else "disabled",
            health="/api/health",
        )

    return app
