"""Segmentación de piel con máscara HSV (OpenCV clásico).

Sirve como línea base para comparar contra K-means y contra la segmentación semántica.
Limitación conocida: los rangos dependen del tono de piel y de la iluminación; esa es
justamente una de las conclusiones a documentar en el informe.
"""

from __future__ import annotations

import cv2
import numpy as np

from lsc_vision.domain.models import BoundingBox, Image, SegmentationMask

# Rango inicial de piel en HSV de OpenCV (H: 0-179, S y V: 0-255). Se debe calibrar.
DEFAULT_LOWER = (0, 30, 60)
DEFAULT_UPPER = (25, 180, 255)


class HsvSkinSegmenter:
    name = "hsv"

    def __init__(
        self,
        lower: tuple[int, int, int] = DEFAULT_LOWER,
        upper: tuple[int, int, int] = DEFAULT_UPPER,
        kernel_size: int = 5,
    ) -> None:
        self._lower = np.array(lower, dtype=np.uint8)
        self._upper = np.array(upper, dtype=np.uint8)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    def segment(self, image: Image, box: BoundingBox | None = None) -> SegmentationMask:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        raw = cv2.inRange(hsv, self._lower, self._upper)
        # Apertura y cierre morfológicos para quitar ruido y tapar huecos.
        clean = cv2.morphologyEx(raw, cv2.MORPH_OPEN, self._kernel)
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, self._kernel)

        mask = clean > 0
        if box is not None:
            region = np.zeros_like(mask)
            region[box.y1 : box.y2, box.x1 : box.x2] = True
            mask &= region
        return SegmentationMask(mask, self.name)
