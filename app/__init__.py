"""Application factory DragonCare backend."""

from __future__ import annotations

import logging

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from .config import Config
from .routes.prediction import api
from .services.model_service import ModelService


def create_app(config_object=Config) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_object)

    logging.basicConfig(
        level=logging.DEBUG if app.config.get("DEBUG") else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # Model dimuat sekali saat startup, bukan per request.
    service = ModelService(config_object)
    service.load_all()
    app.extensions["model_service"] = service

    app.register_blueprint(api)

    # CORS hanya aktif jika CORS_ALLOWED_ORIGINS diisi (kebutuhan development
    # Flutter Web). Default tidak mengubah perilaku API untuk mobile.
    cors_origins = app.config.get("CORS_ALLOWED_ORIGINS") or ()

    if cors_origins:

        @app.after_request
        def add_cors_headers(response):
            origin = request.headers.get("Origin")
            if not origin:
                return response
            if "*" in cors_origins or origin in cors_origins:
                response.headers["Access-Control-Allow-Origin"] = (
                    "*" if "*" in cors_origins else origin
                )
                response.headers["Vary"] = "Origin"
                response.headers["Access-Control-Allow-Methods"] = (
                    "GET, POST, OPTIONS"
                )
                response.headers["Access-Control-Allow-Headers"] = "Content-Type"
            return response

    @app.errorhandler(413)
    def handle_too_large(_error):
        limit = app.config.get("MAX_CONTENT_LENGTH_MB", 10)
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "FILE_TOO_LARGE",
                        "message": f"Uploaded file exceeds the {limit} MB limit",
                    },
                }
            ),
            413,
        )

    @app.errorhandler(404)
    def handle_not_found(_error):
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "NOT_FOUND",
                        "message": "The requested endpoint does not exist",
                    },
                }
            ),
            404,
        )

    @app.errorhandler(405)
    def handle_method_not_allowed(_error):
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "METHOD_NOT_ALLOWED",
                        "message": "HTTP method is not allowed for this endpoint",
                    },
                }
            ),
            405,
        )

    @app.errorhandler(HTTPException)
    def handle_http_exception(error: HTTPException):
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": error.name.upper().replace(" ", "_"),
                        "message": error.description,
                    },
                }
            ),
            error.code or 500,
        )

    @app.errorhandler(Exception)
    def handle_unexpected(error: Exception):
        logging.getLogger(__name__).exception("Unhandled error: %s", error)
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "INTERNAL_ERROR",
                        "message": "An unexpected error occurred",
                    },
                }
            ),
            500,
        )

    return app
