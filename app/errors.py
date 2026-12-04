"""Penanganan error terpusat agar bentuk respons selalu sama.

Aplikasi Flutter hanya memahami satu pola error:

    {"success": false, "error": {"code": "...", "message": "..."}}

FastAPI secara bawaan memakai bentuk lain (``{"detail": ...}``) dan
mengembalikan 422 untuk validasi. Modul ini menyeragamkannya agar kontrak
lama tetap utuh setelah migrasi dari Flask.
"""

from __future__ import annotations

import logging
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)


class ApiError(Exception):
    """Error yang sudah dipetakan ke kode kontrak API."""

    def __init__(self, code: str, message: str, status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def error_response(code: str, message: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "error": {"code": code, "message": message}},
    )


def _validation_response(exc: RequestValidationError) -> JSONResponse:
    """Petakan error validasi FastAPI ke kode yang dikenal klien."""
    for error in exc.errors():
        location = [str(part) for part in error.get("loc", ())]
        if "image" in location:
            return error_response(
                "NO_IMAGE",
                "Request must include an image file in field 'image'",
                400,
            )
        if "organ" in location:
            return error_response(
                "INVALID_ORGAN",
                "Field 'organ' must be a string: batang or buah",
                400,
            )

    detail = "; ".join(
        f"{'.'.join(str(part) for part in error.get('loc', ()))}: {error.get('msg')}"
        for error in exc.errors()
    )
    return error_response(
        "INVALID_REQUEST", detail or "Request validation failed", 400
    )


def _http_exception_response(
    exc: StarletteHTTPException, max_content_length_mb: int
) -> JSONResponse:
    if exc.status_code == 413:
        return error_response(
            "FILE_TOO_LARGE",
            f"Uploaded file exceeds the {max_content_length_mb} MB limit",
            413,
        )

    if exc.status_code == 404:
        return error_response(
            "NOT_FOUND", "The requested endpoint does not exist", 404
        )

    if exc.status_code == 405:
        return error_response(
            "METHOD_NOT_ALLOWED",
            "HTTP method is not allowed for this endpoint",
            405,
        )

    try:
        phrase = HTTPStatus(exc.status_code).phrase
    except ValueError:
        phrase = str(exc.detail)

    return error_response(
        phrase.upper().replace(" ", "_"), str(exc.detail), exc.status_code
    )


def register_error_handlers(app: FastAPI, *, max_content_length_mb: int) -> None:
    @app.exception_handler(ApiError)
    async def handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
        return error_response(exc.code, exc.message, exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _validation_response(exc)

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return _http_exception_response(exc, max_content_length_mb)

    @app.exception_handler(Exception)
    async def handle_unexpected(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", exc)
        return error_response(
            "INTERNAL_ERROR", "An unexpected error occurred", 500
        )
