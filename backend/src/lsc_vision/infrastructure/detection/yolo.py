"""Detector de la mano con YOLO (Ultralytics), entrenado con la clase `mano` (#2, #3).

Los pesos salen de `training/train_detector.py` y van en `models/hand_detector.pt`.
Ultralytics se importa solo al cargar los pesos, así que la app arranca sin las dependencias
[ml] mientras no se elija `LSC_DETECTOR=yolo`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lsc_vision.domain.models import BoundingBox, HandDetection, Image

WEIGHTS_NAME = "hand_detector.pt"


class YoloHandDetector:
    """Cumple el puerto `HandDetector`. `model` es un `ultralytics.YOLO` ya cargado."""

    def __init__(
        self,
        model: Any,
        confidence: float = 0.25,
        image_size: int = 640,
        max_hands: int = 2,
        device: str | None = None,
    ) -> None:
        self._model = model
        self._options: dict[str, Any] = {
            "conf": confidence,
            "imgsz": image_size,
            "max_det": max_hands,
            "verbose": False,
        }
        if device:
            self._options["device"] = device

    @classmethod
    def from_models_dir(
        cls,
        models_dir: Path,
        confidence: float = 0.25,
        max_hands: int = 2,
        device: str | None = None,
    ) -> YoloHandDetector:
        weights = Path(models_dir) / WEIGHTS_NAME
        if not weights.exists():
            raise FileNotFoundError(
                f"No está {weights}. Entrena el detector con "
                "`python -m training.train_detector` o descárgalo del release de modelos."
            )
        from ultralytics import YOLO

        return cls(YOLO(str(weights)), confidence=confidence, max_hands=max_hands, device=device)

    def detect(self, image: Image) -> list[HandDetection]:
        height, width = image.shape[:2]
        boxes = self._model.predict(image, **self._options)[0].boxes
        detections = []
        for (x1, y1, x2, y2), score in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), strict=True):
            left, top = max(0, round(x1)), max(0, round(y1))
            right, bottom = min(width, round(x2)), min(height, round(y2))
            if right > left and bottom > top:  # descarta cajas degeneradas
                box = BoundingBox(left, top, right, bottom)
                detections.append(HandDetection(box=box, confidence=float(score)))
        return sorted(detections, key=lambda d: d.confidence, reverse=True)
