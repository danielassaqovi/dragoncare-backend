"""Pengujian middleware pembatas ukuran body."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.middleware import MaxBodySizeMiddleware


async def _ok(_request):
    return JSONResponse({"success": True})


def _build_app(*, max_bytes: int, max_mb: int) -> TestClient:
    inner = Starlette(routes=[Route("/api/predict", _ok, methods=["POST"])])
    return TestClient(
        MaxBodySizeMiddleware(inner, max_bytes=max_bytes, max_mb=max_mb)
    )


class MaxBodySizeMiddlewareTest(unittest.TestCase):
    def test_rejects_oversized_request_with_contract_error(self):
        client = _build_app(max_bytes=1024, max_mb=1)

        response = client.post("/api/predict", content=b"x" * 2048)

        self.assertEqual(response.status_code, 413)
        body = response.json()
        self.assertFalse(body["success"])
        self.assertEqual(body["error"]["code"], "FILE_TOO_LARGE")
        self.assertIn("1 MB", body["error"]["message"])

    def test_allows_request_within_limit(self):
        client = _build_app(max_bytes=1024, max_mb=1)

        response = client.post("/api/predict", content=b"x" * 512)

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["success"])

    def test_disabled_when_limit_is_zero(self):
        client = _build_app(max_bytes=0, max_mb=0)

        response = client.post("/api/predict", content=b"x" * 4096)

        self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
