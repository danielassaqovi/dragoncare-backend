"""Model Pydantic untuk kontrak respons API.

Model-model ini dipakai sebagai ``response_model`` sehingga:
- dokumentasi OpenAPI di ``/docs`` akurat,
- tipe respons tervalidasi saat pengembangan,
- kontrak yang dilihat aplikasi Flutter tidak berubah tanpa sengaja.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Probability(BaseModel):
    class_name: str = Field(description="Nama kelas sesuai class_mapping model")
    probability: float = Field(ge=0.0, le=1.0, description="Probabilitas 0-1")


class Prediction(BaseModel):
    organ: str = Field(description="Organ yang diprediksi: batang atau buah")
    class_name: str
    class_index: int
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: list[Probability] = Field(
        description="Semua kelas, diurutkan dari probabilitas tertinggi"
    )


class PredictResponse(BaseModel):
    success: bool = True
    prediction: Prediction
    message: str = "Prediction completed"


class HealthModelState(BaseModel):
    loaded: bool
    error: str | None = None


class HealthResponse(BaseModel):
    success: bool = True
    message: str = "Backend is running"
    model_loaded: bool = Field(
        description="True hanya jika semua model berhasil dimuat"
    )
    models: dict[str, HealthModelState]
    gatekeeper: HealthModelState | None = None


class ModelInfoItem(BaseModel):
    organ: str
    model_file: str
    format: str
    input_shape: list[int]
    output_shape: list[int]
    input_size: int
    input_channels: int
    num_classes: int
    class_names: list[str]
    preprocessing: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class ModelInfoResponse(BaseModel):
    success: bool = True
    models: list[ModelInfoItem]
    errors: dict[str, str] = Field(default_factory=dict)


class ErrorDetail(BaseModel):
    code: str = Field(description="Kode error yang stabil untuk klien")
    message: str


class ErrorResponse(BaseModel):
    success: bool = False
    error: ErrorDetail


class RootResponse(BaseModel):
    success: bool = True
    name: str
    version: str
    docs: str
    health: str
