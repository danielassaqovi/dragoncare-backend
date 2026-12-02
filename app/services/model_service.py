"""Pemuatan model TFLite dan inferensi.

Model dimuat satu kali saat aplikasi dibuat (lihat ``create_app``), bukan
per request. Satu interpreter TFLite tidak aman dipakai bersamaan dari
beberapa thread, jadi setiap model dilindungi ``threading.Lock``.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ai_edge_litert.interpreter import Interpreter

logger = logging.getLogger(__name__)


@dataclass
class ModelBundle:
    """Satu model beserta metadata yang benar-benar tersedia."""

    organ: str
    model_path: Path
    interpreter: Interpreter
    input_index: int
    output_index: int
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    input_dtype: Any
    class_names: list[str]
    model_filename: str
    preprocessing: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def input_size(self) -> int:
        """Ukuran sisi gambar yang diharapkan model."""
        if len(self.input_shape) >= 2:
            return int(self.input_shape[1])
        return 224

    @property
    def input_channels(self) -> int:
        if len(self.input_shape) >= 3:
            return int(self.input_shape[-1])
        return 3

    def info(self) -> dict[str, Any]:
        """Metadata model untuk ``GET /api/model/info``."""
        return {
            "organ": self.organ,
            "model_file": self.model_filename,
            "format": "tflite",
            "input_shape": list(self.input_shape),
            "output_shape": list(self.output_shape),
            "input_size": self.input_size,
            "input_channels": self.input_channels,
            "num_classes": len(self.class_names),
            "class_names": list(self.class_names),
            "preprocessing": self.preprocessing
            or "RGB 0-255, resize sesuai input model, normalisasi di dalam model",
            "metrics": self.metrics,
        }

    def predict(self, batch: np.ndarray) -> dict[str, Any]:
        """Jalankan inferensi dan kembalikan kelas + probabilitas."""
        with self.lock:
            self.interpreter.set_tensor(self.input_index, batch)
            self.interpreter.invoke()
            output = self.interpreter.get_tensor(self.output_index)

        scores = np.asarray(output, dtype=np.float32).reshape(-1)
        if scores.size != len(self.class_names):
            raise RuntimeError(
                f"Output model {self.organ} memiliki {scores.size} nilai, "
                f"tetapi metadata berisi {len(self.class_names)} kelas"
            )

        # Model berakhir dengan Softmax. Tetap normalkan agar aman jika
        # output tidak persis berjumlah 1.
        total = float(scores.sum())
        if total > 0 and not np.isclose(total, 1.0, atol=1e-3):
            scores = scores / total

        best_index = int(np.argmax(scores))
        probabilities = [
            {"class_name": name, "probability": float(score)}
            for name, score in zip(self.class_names, scores)
        ]
        probabilities.sort(key=lambda item: item["probability"], reverse=True)

        return {
            "class_name": self.class_names[best_index],
            "class_index": best_index,
            "confidence": float(scores[best_index]),
            "probabilities": probabilities,
        }


class ModelService:
    """Memuat dan menyimpan seluruh model yang dikonfigurasi."""

    def __init__(self, config: Any):
        self.config = config
        self.models: dict[str, ModelBundle] = {}
        self.errors: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Pemuatan
    # ------------------------------------------------------------------
    def load_all(self) -> None:
        for organ, files in self.config.MODEL_FILES.items():
            try:
                bundle = self._load_one(organ, files)
                self.models[organ] = bundle
                logger.info(
                    "Model %s dimuat dari %s (%d kelas)",
                    organ,
                    bundle.model_path,
                    len(bundle.class_names),
                )
            except Exception as exc:  # noqa: BLE001 - dicatat per model
                self.errors[organ] = str(exc)
                logger.exception("Gagal memuat model %s: %s", organ, exc)

    def _load_one(self, organ: str, files: dict[str, str]) -> ModelBundle:
        model_path = self.config.MODEL_DIR / files["model"]
        if not model_path.is_file():
            raise FileNotFoundError(
                f"File model tidak ditemukan: {model_path}. "
                "Unduh model dari Google Drive (lihat backend/README.md)."
            )

        class_mapping_path = self.config.MODEL_DIR / files["class_mapping"]
        metrics_path = self.config.MODEL_DIR / files["metrics"]

        class_names, preprocessing = self._read_class_mapping(
            class_mapping_path, organ
        )
        metrics = self._read_json(metrics_path) or {}

        interpreter = Interpreter(model_path=str(model_path))
        interpreter.allocate_tensors()
        input_detail = interpreter.get_input_details()[0]
        output_detail = interpreter.get_output_details()[0]

        input_shape = tuple(int(v) for v in input_detail["shape"])
        output_shape = tuple(int(v) for v in output_detail["shape"])

        if len(input_shape) != 4:
            raise ValueError(
                f"Input model {organ} tidak 4 dimensi: {input_shape}"
            )
        if len(class_names) != int(output_shape[-1]):
            raise ValueError(
                f"Jumlah kelas metadata ({len(class_names)}) tidak cocok "
                f"dengan output model ({int(output_shape[-1])})"
            )

        return ModelBundle(
            organ=organ,
            model_path=model_path,
            interpreter=interpreter,
            input_index=int(input_detail["index"]),
            output_index=int(output_detail["index"]),
            input_shape=input_shape,
            output_shape=output_shape,
            input_dtype=input_detail["dtype"],
            class_names=class_names,
            model_filename=files["model"],
            preprocessing=preprocessing,
            metrics=metrics,
        )

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            with path.open(encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Metadata %s tidak terbaca: %s", path, exc)
            return None

    def _read_class_mapping(
        self, path: Path, organ: str
    ) -> tuple[list[str], str | None]:
        data = self._read_json(path)
        if not data or not data.get("class_names"):
            raise ValueError(
                f"class_mapping untuk {organ} tidak ditemukan atau kosong: {path}"
            )
        class_names = [str(name) for name in data["class_names"]]
        return class_names, data.get("preprocessing")

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------
    @property
    def is_ready(self) -> bool:
        return bool(self.models) and not self.errors

    def get(self, organ: str) -> ModelBundle | None:
        return self.models.get(organ)

    def health(self) -> dict[str, Any]:
        return {
            "model_loaded": self.is_ready,
            "models": {
                organ: {
                    "loaded": organ in self.models,
                    "error": self.errors.get(organ),
                }
                for organ in self.config.MODEL_FILES
            },
        }

    def info(self) -> dict[str, Any]:
        return {
            "models": [bundle.info() for bundle in self.models.values()],
            "errors": dict(self.errors),
        }
