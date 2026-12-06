"""Segmentación por instancias de las personas de la escena con YOLO-seg (#26, #7).

Usa `yolo11n-seg.pt`, preentrenado en COCO, y solo la clase `person`: cada persona sale como
un segmento *thing* con su propia máscara, `instance_id` y confianza. Los pesos (~6 MB) se
descargan solos a la carpeta de modelos la primera vez.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lsc_vision.domain.models import Image, SceneSegment, SegmentationMask, SegmentKind

DEFAULT_WEIGHTS = "yolo11n-seg.pt"
PERSON_CLASS = 0  # índice de `person` en COCO


class YoloSegSceneSegmenter:
    """Cumple el puerto `SceneSegmenter`. `model` es un `ultralytics.YOLO` de segmentación."""

    name = "yolo-seg"

    def __init__(self, model: Any, confidence: float = 0.25, device: str | None = None) -> None:
        self._model = model
        self._options: dict[str, Any] = {
            "conf": confidence,
            "classes": [PERSON_CLASS],
            "retina_masks": True,  # máscaras al tamaño de la imagen original
            "verbose": False,
        }
        if device:
            self._options["device"] = device

    @classmethod
    def from_models_dir(
        cls, models_dir: Path, confidence: float = 0.25, device: str | None = None
    ) -> YoloSegSceneSegmenter:
        from ultralytics import YOLO

        return cls(
            YOLO(str(Path(models_dir) / DEFAULT_WEIGHTS)), confidence=confidence, device=device
        )

    def segment(self, image: Image) -> list[SceneSegment]:
        height, width = image.shape[:2]
        result = self._model.predict(image, **self._options)[0]
        if result.masks is None:
            return []
        segments = []
        for mask, score in zip(result.masks.data, result.boxes.conf.tolist(), strict=True):
            mask = mask.cpu().numpy() if hasattr(mask, "cpu") else np.asarray(mask)
            mask = mask.astype(np.uint8)
            if mask.shape != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            segments.append(
                SceneSegment(
                    label="persona",
                    kind=SegmentKind.THING,
                    mask=SegmentationMask(mask > 0, self.name),
                    instance_id=len(segments) + 1,
                    score=float(score),
                )
            )
        return segments
