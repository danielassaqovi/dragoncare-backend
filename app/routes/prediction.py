"""Blueprint REST API DragonCare."""

from __future__ import annotations

import logging

from flask import Blueprint, current_app, jsonify, request

from ..services.image_service import ImageValidationError, preprocess_image

logger = logging.getLogger(__name__)

api = Blueprint("api", __name__, url_prefix="/api")


def _model_service():
    return current_app.extensions["model_service"]


def _error(code: str, message: str, status: int):
    return jsonify({"success": False, "error": {"code": code, "message": message}}), status


@api.get("/health")
def health():
    service = _model_service()
    state = service.health()
    return jsonify(
        {
            "success": True,
            "message": "Backend is running",
            "model_loaded": state["model_loaded"],
            "models": state["models"],
        }
    )


@api.get("/model/info")
def model_info():
    return jsonify({"success": True, **_model_service().info()})


@api.post("/predict")
def predict():
    service = _model_service()
    config = current_app.config

    organ = (request.form.get("organ") or config["DEFAULT_ORGAN"]).strip().lower()
    if organ not in config["MODEL_FILES"]:
        return _error(
            "INVALID_ORGAN",
            f"Unknown organ '{organ}'. Allowed: {', '.join(config['MODEL_FILES'])}",
            400,
        )

    bundle = service.get(organ)
    if bundle is None:
        detail = service.errors.get(organ, "Model is not loaded")
        return _error("MODEL_NOT_LOADED", detail, 503)

    upload = request.files.get("image")
    if upload is None or upload.filename == "":
        return _error(
            "NO_IMAGE", "Request must include an image file in field 'image'", 400
        )

    raw_bytes = upload.read()
    if not raw_bytes:
        return _error("EMPTY_FILE", "Uploaded file is empty", 400)

    try:
        batch = preprocess_image(
            raw_bytes,
            input_size=bundle.input_size,
            allowed_formats=set(config["ALLOWED_IMAGE_FORMATS"]),
            max_bytes=config["MAX_CONTENT_LENGTH"],
        )
    except ImageValidationError as exc:
        return _error(exc.code, exc.message, 400)

    if batch.shape[-1] != bundle.input_channels:
        return _error(
            "INVALID_IMAGE",
            f"Image has {batch.shape[-1]} channels, model expects "
            f"{bundle.input_channels}",
            400,
        )

    try:
        prediction = bundle.predict(batch)
    except Exception:  # noqa: BLE001 - jangan bocorkan detail internal
        logger.exception("Inference failed for organ=%s", organ)
        return _error("INFERENCE_ERROR", "Model failed to process the image", 500)

    logger.info(
        "Prediksi organ=%s kelas=%s confidence=%.4f",
        organ,
        prediction["class_name"],
        prediction["confidence"],
    )

    return jsonify(
        {
            "success": True,
            "prediction": {
                "organ": organ,
                "class_name": prediction["class_name"],
                "class_index": prediction["class_index"],
                "confidence": prediction["confidence"],
                "probabilities": prediction["probabilities"],
            },
            "message": "Prediction completed",
        }
    )
