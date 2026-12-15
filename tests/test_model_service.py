"""Pengujian langsung pipeline inferensi model (tanpa HTTP)."""

from __future__ import annotations

import unittest
from pathlib import Path

from app import create_app
from app.config import TestConfig
from app.services.image_service import ImageValidationError, preprocess_image

SAMPLE_IMAGE = Path(__file__).resolve().parent / "fixtures" / "batang_sakit.jpg"


class ModelServiceTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app(TestConfig)
        cls.service = cls.app.state.model_service

    def test_models_are_loaded(self):
        self.assertFalse(self.service.errors, f"Model gagal dimuat: {self.service.errors}")
        self.assertIn("batang", self.service.models)
        self.assertIn("buah", self.service.models)
        self.assertIsNotNone(self.service.gatekeeper, f"Gatekeeper gagal: {self.service.gatekeeper_error}")

    def test_input_shape_matches_metadata(self):
        batang = self.service.get("batang")
        buah = self.service.get("buah")
        gatekeeper = self.service.gatekeeper
        self.assertEqual(batang.input_shape, (1, 224, 224, 3))
        self.assertEqual(buah.input_shape, (1, 224, 224, 3))
        self.assertEqual(gatekeeper.input_shape, (1, 224, 224, 3))
        self.assertEqual(batang.input_channels, 3)
        self.assertEqual(len(batang.class_names), 5)
        self.assertEqual(len(buah.class_names), 3)
        self.assertEqual(gatekeeper.class_names, ["non_dragon_fruit", "dragon_fruit"])

    def test_gatekeeper_accepts_dragon_fruit_and_rejects_random(self):
        if not SAMPLE_IMAGE.is_file():
            self.skipTest(f"Sample image tidak tersedia: {SAMPLE_IMAGE}")

        dragon_batch = preprocess_image(
            SAMPLE_IMAGE.read_bytes(),
            input_size=224,
            allowed_formats={"JPEG", "PNG", "WEBP"},
            max_bytes=10 * 1024 * 1024,
        )
        accepted, p_dragon, _ = self.service.check_dragon_fruit(dragon_batch)
        self.assertTrue(accepted, f"Expected dragon fruit accepted, got p={p_dragon}")

        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (256, 256), color=(20, 40, 200)).save(buf, format="PNG")
        non_dragon_batch = preprocess_image(
            buf.getvalue(),
            input_size=224,
            allowed_formats={"JPEG", "PNG", "WEBP"},
            max_bytes=10 * 1024 * 1024,
        )
        rejected_ok, p_non, _ = self.service.check_dragon_fruit(non_dragon_batch)
        self.assertFalse(rejected_ok, f"Expected non-dragon image rejected, got p={p_non}")

    def test_preprocess_produces_raw_rgb_range(self):
        if not SAMPLE_IMAGE.is_file():
            self.skipTest(f"Sample image tidak tersedia: {SAMPLE_IMAGE}")

        batch = preprocess_image(
            SAMPLE_IMAGE.read_bytes(),
            input_size=224,
            allowed_formats={"JPEG", "PNG", "WEBP"},
            max_bytes=10 * 1024 * 1024,
        )
        self.assertEqual(batch.shape, (1, 224, 224, 3))
        self.assertEqual(batch.dtype.name, "float32")
        self.assertGreaterEqual(float(batch.min()), 0.0)
        self.assertLessEqual(float(batch.max()), 255.0)

    def test_rejects_corrupt_bytes(self):
        with self.assertRaises(ImageValidationError):
            preprocess_image(
                b"not-an-image",
                input_size=224,
                allowed_formats={"JPEG"},
                max_bytes=1024,
            )


if __name__ == "__main__":
    unittest.main()
