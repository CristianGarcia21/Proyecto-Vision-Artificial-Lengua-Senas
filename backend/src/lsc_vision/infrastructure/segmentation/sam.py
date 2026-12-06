"""Segmentación de la mano con SAM, usando la caja del detector como prompt (#24, #6).

Usa MobileSAM a través de Ultralytics: es la variante pequeña de Segment Anything y cabe de
sobra en una GPU de 4 GB. Es la máscara de referencia para medir HSV y K-means.

El prompt lleva la caja y un punto positivo en su centro. Solo con la caja, cuando la mano la
llena y toca sus bordes, SAM a menudo devolvía el fondo en vez de la mano. Aun con el punto a
veces lo hace: entonces la máscara no contiene el punto y se invierte.

Los pesos (`mobile_sam.pt`, ~40 MB) se descargan solos a la carpeta de modelos la primera vez.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lsc_vision.domain.models import BoundingBox, Image, SegmentationMask

DEFAULT_WEIGHTS = "mobile_sam.pt"


def _largest_blob(mask: np.ndarray) -> np.ndarray:
    """La mancha conectada más grande: quita las motas sueltas que deja SAM."""
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return mask > 0
    return components == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


class SamHandSegmenter:
    """Cumple el puerto `HandSegmenter`. `model` es un `ultralytics.SAM` ya cargado."""

    name = "sam"

    def __init__(
        self, model: Any, device: str | None = None, center_relative_size: float = 0.6
    ) -> None:
        self._model = model
        self._options: dict[str, Any] = {"verbose": False}
        if device:
            self._options["device"] = device
        self._center_relative_size = center_relative_size

    @classmethod
    def from_models_dir(
        cls, models_dir: Path, weights: str = DEFAULT_WEIGHTS, device: str | None = None
    ) -> SamHandSegmenter:
        from ultralytics import SAM

        return cls(SAM(str(Path(models_dir) / weights)), device=device)

    def segment(self, image: Image, box: BoundingBox | None = None) -> SegmentationMask:
        height, width = image.shape[:2]
        # SAM necesita un prompt: sin caja se usa el cuadrado del centro, como en la app.
        box = box.clip(width, height) if box is not None else self._center_box(width, height)
        result = self._model.predict(
            image,
            bboxes=[[box.x1, box.y1, box.x2, box.y2]],
            points=[[[(box.x1 + box.x2) // 2, (box.y1 + box.y2) // 2]]],
            labels=[[1]],  # 1 = el punto pertenece al objeto
            **self._options,
        )[0]

        mask = np.zeros((height, width), dtype=bool)
        if result.masks is not None and len(result.masks.data):
            data = result.masks.data[0]
            data = data.cpu().numpy() if hasattr(data, "cpu") else np.asarray(data)
            full = data.astype(np.uint8)
            if full.shape != (height, width):
                full = cv2.resize(full, (width, height), interpolation=cv2.INTER_NEAREST)
            # Solo lo que cae dentro de la caja, igual que los demás segmentadores.
            region = full[box.y1 : box.y2, box.x1 : box.x2]
            # El punto central es positivo: si la máscara no lo contiene, SAM marcó el fondo.
            if not region[region.shape[0] // 2, region.shape[1] // 2]:
                region = 1 - region
            inside = _largest_blob(region)
            mask[box.y1 : box.y2, box.x1 : box.x2] = inside
        return SegmentationMask(mask, self.name)

    def _center_box(self, width: int, height: int) -> BoundingBox:
        side = max(1, int(min(width, height) * self._center_relative_size))
        x1, y1 = (width - side) // 2, (height - side) // 2
        return BoundingBox(x1, y1, x1 + side, y1 + side)
