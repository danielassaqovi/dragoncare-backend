"""Router REST API DragonCare.

Kontrak HTTP dipertahankan identik dengan versi Flask sebelumnya agar
aplikasi Flutter tidak perlu diubah: field form ``image``/``organ``, bentuk
JSON ``success``/``prediction``/``error``, dan kode error yang sama.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from ..config import Config
from ..dependencies import get_model_service
from ..errors import ApiError
from ..schemas import (
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
)
from ..services.image_service import ImageValidationError, preprocess_image
from ..services.model_service import ModelService

logger = logging.getLogger(__name__)

api = APIRouter(prefix="/api")

ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "Request tidak valid"},
    413: {"model": ErrorResponse, "description": "File melebihi batas ukuran"},
    422: {
        "model": ErrorResponse,
        "description": "Gambar tidak terdeteksi sebagai batang atau buah naga",
    },
    500: {"model": ErrorResponse, "description": "Kesalahan internal server"},
    503: {"model": ErrorResponse, "description": "Model belum siap"},
}


def _config(request: Request) -> type[Config]:
    return request.app.state.config


@api.get(
    "/health",
    response_model=HealthResponse,
    tags=["meta"],
    summary="Status server dan pemuatan model",
)
def health(service: Annotated[ModelService, Depends(get_model_service)]):
    state = service.health()
    return HealthResponse(
        message="Backend is running",
        model_loaded=state["model_loaded"],
        models=state["models"],
        gatekeeper=state.get("gatekeeper"),
    )


@api.get(
    "/model/info",
    response_model=ModelInfoResponse,
    tags=["meta"],
    summary="Metadata model yang benar-benar dimuat",
)
def model_info(service: Annotated[ModelService, Depends(get_model_service)]):
    return ModelInfoResponse(**service.info())


@api.post(
    "/predict",
    response_model=PredictResponse,
    responses=ERROR_RESPONSES,
    tags=["prediction"],
    summary="Klasifikasi satu gambar batang atau buah",
)
def predict(
    request: Request,
    image: Annotated[
        UploadFile,
        File(description="File JPEG / PNG / WEBP, maksimum 10 MB"),
    ],
    service: Annotated[ModelService, Depends(get_model_service)],
    organ: Annotated[
        str | None,
        Form(
            description=(
                "Organ yang difoto: 'batang' atau 'buah'. "
                "Default mengikuti DEFAULT_ORGAN (batang)."
            ),
        ),
    ] = None,
):
    # Endpoint ini sengaja `def` (bukan `async def`). Inferensi TFLite adalah
    # operasi CPU-blocking; FastAPI menjalankan `def` di threadpool sehingga
    # event loop tidak membeku saat model bekerja.
    config = _config(request)

    selected_organ = (organ or config.DEFAULT_ORGAN).strip().lower()
    if selected_organ not in config.MODEL_FILES:
        raise ApiError(
            "INVALID_ORGAN",
            f"Unknown organ '{selected_organ}'. "
            f"Allowed: {', '.join(config.MODEL_FILES)}",
            400,
        )

    bundle = service.get(selected_organ)
    if bundle is None:
        raise ApiError(
            "MODEL_NOT_LOADED",
            service.errors.get(selected_organ, "Model is not loaded"),
            503,
        )

    if not image.filename:
        raise ApiError(
            "NO_IMAGE",
            "Request must include an image file in field 'image'",
            400,
        )

    raw_bytes = image.file.read()
    if not raw_bytes:
        raise ApiError("EMPTY_FILE", "Uploaded file is empty", 400)

    try:
        batch = preprocess_image(
            raw_bytes,
            input_size=bundle.input_size,
            allowed_formats=set(config.ALLOWED_IMAGE_FORMATS),
            max_bytes=config.MAX_CONTENT_LENGTH,
        )
    except ImageValidationError as exc:
        raise ApiError(exc.code, exc.message, 400) from exc

    if batch.shape[-1] != bundle.input_channels:
        raise ApiError(
            "INVALID_IMAGE",
            f"Image has {batch.shape[-1]} channels, model expects "
            f"{bundle.input_channels}",
            400,
        )

    if getattr(config, "GATEKEEPER_ENABLED", False):
        if service.gatekeeper is None:
            raise ApiError(
                "MODEL_NOT_LOADED",
                service.gatekeeper_error or "Gatekeeper model is not loaded",
                503,
            )
        try:
            accepted, dragon_prob, top_label = service.check_dragon_fruit(batch)
        except Exception as exc:  # noqa: BLE001 - jangan bocorkan detail internal
            logger.exception("Gatekeeper inference failed")
            raise ApiError(
                "INFERENCE_ERROR", "Gatekeeper failed to process the image", 500
            ) from exc

        logger.info(
            "Gatekeeper organ=%s top=%s p_dragon=%.4f threshold=%.2f accepted=%s",
            selected_organ,
            top_label,
            dragon_prob,
            service.gatekeeper_threshold,
            accepted,
        )
        if not accepted:
            raise ApiError(
                "NOT_DRAGON_FRUIT",
                "Gambar tidak terdeteksi sebagai batang atau buah naga. "
                "Pastikan foto fokus pada tanaman buah naga.",
                422,
            )

    try:
        prediction = bundle.predict(batch)
    except Exception as exc:  # noqa: BLE001 - jangan bocorkan detail internal
        logger.exception("Inference failed for organ=%s", selected_organ)
        raise ApiError(
            "INFERENCE_ERROR", "Model failed to process the image", 500
        ) from exc

    logger.info(
        "Prediksi organ=%s kelas=%s confidence=%.4f",
        selected_organ,
        prediction["class_name"],
        prediction["confidence"],
    )

    return PredictResponse(
        prediction={
            "organ": selected_organ,
            "class_name": prediction["class_name"],
            "class_index": prediction["class_index"],
            "confidence": prediction["confidence"],
            "probabilities": prediction["probabilities"],
        }
    )
