"""Validasi dan preprocessing gambar untuk inferensi."""

from __future__ import annotations

import io
import logging

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)


class ImageValidationError(Exception):
    """Gambar yang diunggah tidak valid atau tidak didukung."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def preprocess_image(
    raw_bytes: bytes,
    *,
    input_size: int,
    allowed_formats: set[str],
    max_bytes: int,
) -> np.ndarray:
    """Ubah byte gambar menjadi tensor float32 [1, H, W, 3] skala 0-255.

    Model DragonCare (MobileNetV3Large) sudah memiliki layer rescaling
    internal (x/127.5 - 1), sehingga backend hanya perlu mengirim piksel
    RGB mentah 0-255. Jangan menambahkan normalisasi lain di sini.
    """

    if not raw_bytes:
        raise ImageValidationError("EMPTY_FILE", "Uploaded file is empty")

    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(
            "FILE_TOO_LARGE",
            f"Uploaded file exceeds the {max_bytes // (1024 * 1024)} MB limit",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            image_format = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        logger.info("Rejected unreadable image: %s", exc)
        raise ImageValidationError(
            "INVALID_IMAGE", "Uploaded file is not a valid image"
        ) from exc

    if image_format not in allowed_formats:
        raise ImageValidationError(
            "UNSUPPORTED_FORMAT",
            f"Unsupported image format: {image_format or 'unknown'}. "
            f"Allowed: {', '.join(sorted(allowed_formats))}",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as image:
            # Hormati orientasi EXIF dari kamera ponsel.
            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")
            image = image.resize(
                (input_size, input_size), resample=Image.Resampling.BILINEAR
            )
            array = np.asarray(image, dtype=np.float32)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        logger.info("Failed to decode image: %s", exc)
        raise ImageValidationError(
            "INVALID_IMAGE", "Uploaded file could not be decoded"
        ) from exc

    if array.ndim != 3 or array.shape[2] != 3:
        raise ImageValidationError(
            "INVALID_IMAGE", "Uploaded image could not be converted to RGB"
        )

    return np.expand_dims(array, axis=0)
