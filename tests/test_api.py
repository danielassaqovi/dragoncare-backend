"""Pengujian dasar REST API menggunakan Flask test client dan model asli."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

from PIL import Image

from app import create_app
from app.config import TestConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_IMAGE = PROJECT_ROOT / "assets" / "images" / "batang_sakit.jpg"


class ApiTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app(TestConfig)
        cls.client = cls.app.test_client()
        cls.service = cls.app.extensions["model_service"]

    # ------------------------------------------------------------------
    # Health & info
    # ------------------------------------------------------------------
    def test_health_reports_real_model_state(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["success"])
        self.assertEqual(body["message"], "Backend is running")
        self.assertIsInstance(body["model_loaded"], bool)
        self.assertEqual(
            body["model_loaded"], not self.service.errors and bool(self.service.models)
        )

    def test_model_info_returns_metadata(self):
        response = self.client.get("/api/model/info")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["success"])
        self.assertGreaterEqual(len(body["models"]), 1)
        for model in body["models"]:
            self.assertEqual(model["format"], "tflite")
            self.assertEqual(len(model["input_shape"]), 4)
            self.assertGreater(len(model["class_names"]), 0)
            self.assertEqual(model["num_classes"], len(model["class_names"]))

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def test_predict_with_valid_image(self):
        if not SAMPLE_IMAGE.is_file():
            self.skipTest(f"Sample image tidak tersedia: {SAMPLE_IMAGE}")

        with SAMPLE_IMAGE.open("rb") as handle:
            response = self.client.post(
                "/api/predict",
                data={
                    "organ": "batang",
                    "image": (io.BytesIO(handle.read()), "sample.jpg"),
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["success"])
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

    def test_predict_buah_model(self):
        if not SAMPLE_IMAGE.is_file():
            self.skipTest(f"Sample image tidak tersedia: {SAMPLE_IMAGE}")

        with SAMPLE_IMAGE.open("rb") as handle:
            response = self.client.post(
                "/api/predict",
                data={
                    "organ": "buah",
                    "image": (io.BytesIO(handle.read()), "sample.jpg"),
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        prediction = response.get_json()["prediction"]
        self.assertEqual(prediction["organ"], "buah")
        self.assertIn(prediction["class_name"], self.service.get("buah").class_names)
        self.assertEqual(len(prediction["probabilities"]), 3)

    def test_predict_without_file(self):
        response = self.client.post("/api/predict", data={})
        self.assertEqual(response.status_code, 400)
        body = response.get_json()
        self.assertFalse(body["success"])
        self.assertEqual(body["error"]["code"], "NO_IMAGE")

    def test_predict_with_invalid_image(self):
        response = self.client.post(
            "/api/predict",
            data={"image": (io.BytesIO(b"this is not an image"), "fake.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        body = response.get_json()
        self.assertFalse(body["success"])
        self.assertEqual(body["error"]["code"], "INVALID_IMAGE")

    def test_predict_with_unsupported_format(self):
        buffer = io.BytesIO()
        Image.new("RGB", (32, 32), color=(120, 30, 40)).save(buffer, format="GIF")
        buffer.seek(0)

        response = self.client.post(
            "/api/predict",
            data={"image": (buffer, "sample.gif")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        body = response.get_json()
        self.assertEqual(body["error"]["code"], "UNSUPPORTED_FORMAT")

    def test_predict_with_invalid_organ(self):
        if not SAMPLE_IMAGE.is_file():
            self.skipTest(f"Sample image tidak tersedia: {SAMPLE_IMAGE}")

        with SAMPLE_IMAGE.open("rb") as handle:
            response = self.client.post(
                "/api/predict",
                data={
                    "organ": "daun",
                    "image": (io.BytesIO(handle.read()), "sample.jpg"),
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error"]["code"], "INVALID_ORGAN")

    def test_unknown_endpoint_returns_json(self):
        response = self.client.get("/api/tidak-ada")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.get_json()["error"]["code"], "NOT_FOUND")


if __name__ == "__main__":
    unittest.main()
