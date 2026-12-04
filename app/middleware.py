"""Middleware pembatas ukuran body request.

Flask punya ``MAX_CONTENT_LENGTH`` yang menolak request terlalu besar
sebelum isinya dibaca. Starlette tidak menyediakan itu, jadi middleware ini
mengembalikan 413 dengan bentuk error yang sama.

Batas diperiksa dari header ``Content-Length`` (dikirim oleh semua klien
multipart yang wajar). Pemeriksaan ukuran byte sebenarnya tetap dilakukan
lagi di ``preprocess_image`` sebagai jaring pengaman.
"""

from __future__ import annotations

import logging

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)


class MaxBodySizeMiddleware:
    def __init__(self, app: ASGIApp, *, max_bytes: int, max_mb: int):
        self.app = app
        self.max_bytes = max_bytes
        self.max_mb = max_mb

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self.max_bytes <= 0:
            await self.app(scope, receive, send)
            return

        content_length = Headers(scope=scope).get("content-length")
        if content_length is not None:
            try:
                declared = int(content_length)
            except ValueError:
                declared = 0

            if declared > self.max_bytes:
                logger.info(
                    "Menolak request %s %s: %d byte > batas %d byte",
                    scope.get("method"),
                    scope.get("path"),
                    declared,
                    self.max_bytes,
                )
                await self._reject(scope, receive, send)
                return

        await self.app(scope, receive, send)

    async def _reject(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Baca sisa body agar klien tidak menerima RST sebelum sempat
        # membaca respons (perilaku yang sama seperti Flask).
        body = (
            b'{"success":false,"error":{"code":"FILE_TOO_LARGE",'
            b'"message":"Uploaded file exceeds the %d MB limit"}}'
            % self.max_mb
        )
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
