"""Pengujian REST API dengan FastAPI TestClient dan model asli.

Fokus pengujian bukan hanya "endpoint hidup", tetapi juga **kontrak JSON**
yang dipakai aplikasi Flutter: bentuk sukses, bentuk error, dan kode error
yang stabil.
"""

from __future__ import annotations

import io
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app import create_app
from app.config import TestConfig

SAMPLE_IMAGE = Path(__file__).resolve().parent / "fixtures" / "batang_sakit.jpg"


class ApiTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app(TestConfig)
        cls.client = TestClient(cls.app)
        cls.service = cls.app.state.model_service

    def _post_image(self, content: bytes, *, filename: str = "sample.jpg", **data):
        files = {"image": (filename, io.BytesIO(content), "image/jpeg")}
        return self.client.post("/api/predict", data=data, files=files)

    def _sample_bytes(self) -> bytes:
        if not SAMPLE_IMAGE.is_file():
            self.skipTest(f"Sample image tidak tersedia: {SAMPLE_IMAGE}")
        return SAMPLE_IMAGE.read_bytes()

    # ------------------------------------------------------------------
    # Health & info
    # ------------------------------------------------------------------
    def test_health_reports_real_model_state(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["success"])
        self.assertEqual(body["message"], "Backend is running")
        self.assertIsInstance(body["model_loaded"], bool)
        self.assertEqual(
            body["model_loaded"], not self.service.errors and bool(self.service.models)
        )
        self.assertEqual(set(body["models"]), {"batang", "buah"})
        self.assertIn("gatekeeper", body)
        self.assertTrue(body["gatekeeper"]["loaded"])
        for state in body["models"].values():
            self.assertEqual(set(state), {"loaded", "error"})

    def test_model_info_returns_metadata(self):
        response = self.client.get("/api/model/info")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["success"])
        self.assertGreaterEqual(len(body["models"]), 1)
        for model in body["models"]:
            self.assertEqual(model["format"], "tflite")
            self.assertEqual(len(model["input_shape"]), 4)
            self.assertGreater(len(model["class_names"]), 0)
            self.assertEqual(model["num_classes"], len(model["class_names"]))
        self.assertEqual(set(body["errors"]), set(self.service.errors))

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def test_predict_with_valid_image(self):
        response = self._post_image(self._sample_bytes(), organ="batang")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["success"])
        self.assertEqual(body["message"], "Prediction completed")
        prediction = body["prediction"]
        self.assertEqual(prediction["organ"], "batang")
        self.assertIn(prediction["class_name"], self.service.get("batang").class_names)
        self.assertGreaterEqual(prediction["confidence"], 0.0)
        self.assertLessEqual(prediction["confidence"], 1.0)
        probabilities = prediction["probabilities"]
        self.assertEqual(len(probabilities), 5)
        self.assertAlmostEqual(
            sum(item["probability"] for item in probabilities), 1.0, places=4
        )
        # Probabilitas tertinggi harus sama dengan kelas prediksi.
        self.assertEqual(probabilities[0]["class_name"], prediction["class_name"])
        self.assertEqual(
            [item["probability"] for item in probabilities],
            sorted((item["probability"] for item in probabilities), reverse=True),
        )

    def test_predict_buah_model(self):
        response = self._post_image(self._sample_bytes(), organ="buah")

        self.assertEqual(response.status_code, 200)
        prediction = response.json()["prediction"]
        self.assertEqual(prediction["organ"], "buah")
        self.assertIn(prediction["class_name"], self.service.get("buah").class_names)
        self.assertEqual(len(prediction["probabilities"]), 3)

    def test_predict_defaults_to_configured_organ(self):
        response = self._post_image(self._sample_bytes())

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["prediction"]["organ"], TestConfig.DEFAULT_ORGAN
        )

    def test_predict_response_contract(self):
        response = self._post_image(self._sample_bytes(), organ="batang")

        body = response.json()
        self.assertEqual(set(body), {"success", "prediction", "message"})
        self.assertEqual(
            set(body["prediction"]),
            {
                "organ",
                "class_name",
                "class_index",
                "confidence",
                "probabilities",
            },
        )
        self.assertEqual(
            set(body["prediction"]["probabilities"][0]),
            {"class_name", "probability"},
        )

    # ------------------------------------------------------------------
    # Error contract
    # ------------------------------------------------------------------
    def _assert_error(self, response, status: int, code: str):
        self.assertEqual(response.status_code, status)
        body = response.json()
        self.assertEqual(set(body), {"success", "error"})
        self.assertFalse(body["success"])
        self.assertEqual(set(body["error"]), {"code", "message"})
        self.assertEqual(body["error"]["code"], code)
        self.assertTrue(body["error"]["message"])
        return body

    def test_predict_without_file(self):
        response = self.client.post("/api/predict", data={"organ": "batang"})
        self._assert_error(response, 400, "NO_IMAGE")

    def test_predict_with_empty_file(self):
        response = self._post_image(b"")
        self._assert_error(response, 400, "EMPTY_FILE")

    def test_predict_with_invalid_image(self):
        response = self._post_image(b"this is not an image")
        self._assert_error(response, 400, "INVALID_IMAGE")

    def test_predict_with_unsupported_format(self):
        buffer = io.BytesIO()
        Image.new("RGB", (32, 32), color=(120, 30, 40)).save(buffer, format="GIF")

        response = self._post_image(buffer.getvalue(), filename="sample.gif")
        self._assert_error(response, 400, "UNSUPPORTED_FORMAT")

    def test_predict_with_invalid_organ(self):
        response = self._post_image(self._sample_bytes(), organ="daun")
        self._assert_error(response, 400, "INVALID_ORGAN")

    def test_predict_rejects_non_dragon_fruit_image(self):
        buffer = io.BytesIO()
        Image.new("RGB", (256, 256), color=(20, 40, 200)).save(buffer, format="PNG")
        response = self._post_image(buffer.getvalue(), filename="random.png", organ="batang")
        self._assert_error(response, 422, "NOT_DRAGON_FRUIT")

    def test_unknown_endpoint_returns_json(self):
        response = self.client.get("/api/tidak-ada")
        self._assert_error(response, 404, "NOT_FOUND")

    def test_method_not_allowed_returns_json(self):
        response = self.client.get("/api/predict")
        self._assert_error(response, 405, "METHOD_NOT_ALLOWED")

    # ------------------------------------------------------------------
    # Dokumentasi & meta
    # ------------------------------------------------------------------
    def test_openapi_schema_documents_all_endpoints(self):
        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        schema = response.json()
        self.assertEqual(schema["info"]["title"], TestConfig.API_TITLE)
        self.assertEqual(
            set(schema["paths"]),
            {"/", "/api/health", "/api/model/info", "/api/predict"},
        )

    def test_swagger_ui_available(self):
        response = self.client.get("/docs")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])

    def test_root_reports_service_metadata(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["success"])
        self.assertEqual(body["health"], "/api/health")
        self.assertEqual(body["docs"], "/docs")


if __name__ == "__main__":
    unittest.main()
