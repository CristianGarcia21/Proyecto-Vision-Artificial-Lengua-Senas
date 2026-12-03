"""Detector provisional: supone que la mano está en un recuadro cuadrado en el centro.

Sirve para probar el clasificador real (#10) mientras llega el detector YOLO (#3). La
interfaz le pide a la persona poner la mano dentro del marco, que coincide con este recuadro.
"""

from __future__ import annotations

from lsc_vision.domain.models import BoundingBox, HandDetection, Image


class CenterBoxDetector:
    """Devuelve siempre un cuadrado centrado de lado `relative_size` × el lado menor."""

    def __init__(self, relative_size: float = 0.6, confidence: float = 1.0) -> None:
        if not 0 < relative_size <= 1:
            raise ValueError("relative_size debe estar entre 0 y 1")
        self._relative_size = relative_size
        self._confidence = confidence

    def detect(self, image: Image) -> list[HandDetection]:
        height, width = image.shape[:2]
        side = max(1, int(min(width, height) * self._relative_size))
        x1 = (width - side) // 2
        y1 = (height - side) // 2
        box = BoundingBox(x1, y1, x1 + side, y1 + side)
        return [HandDetection(box=box, confidence=self._confidence)]
