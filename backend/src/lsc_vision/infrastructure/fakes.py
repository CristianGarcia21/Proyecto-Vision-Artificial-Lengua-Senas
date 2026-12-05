"""Adaptadores falsos (deterministas, sin modelos).

Permiten que el frontend, la API y los casos de uso funcionen desde el día 1 aunque los
modelos reales todavía no estén entrenados. Así cada integrante trabaja sin esperar al otro.
"""

from __future__ import annotations

import string

import numpy as np

from lsc_vision.domain.models import (
    BoundingBox,
    HandDetection,
    Image,
    LetterPrediction,
    SceneSegment,
    SegmentationMask,
    SegmentKind,
)

_LETTERS = string.ascii_uppercase


class FakeHandDetector:
    """Devuelve siempre una mano en el centro de la imagen."""

    def __init__(self, confidence: float = 0.9, relative_size: float = 0.4) -> None:
        self._confidence = confidence
        self._relative_size = relative_size

    def detect(self, image: Image) -> list[HandDetection]:
        height, width = image.shape[:2]
        half_w = max(1, int(width * self._relative_size / 2))
        half_h = max(1, int(height * self._relative_size / 2))
        cx, cy = width // 2, height // 2
        box = BoundingBox(cx - half_w, cy - half_h, cx + half_w, cy + half_h).clip(width, height)
        return [HandDetection(box=box, confidence=self._confidence)]


class FakeLetterClassifier:
    """Elige una letra a partir del brillo medio del recorte (determinista)."""

    def classify(self, hand_crop: Image) -> LetterPrediction:
        index = int(np.asarray(hand_crop).mean()) % len(_LETTERS)
        letter = _LETTERS[index]
        runner_up = _LETTERS[(index + 1) % len(_LETTERS)]
        return LetterPrediction(
            letter=letter, confidence=0.5, top_k=((letter, 0.5), (runner_up, 0.3))
        )


class FakeHandSegmenter:
    """Una elipse inscrita en la caja de la mano (o en el centro si no hay caja).

    Sirve como segundo método en el laboratorio de segmentación (#13) mientras llegan K-means
    y SAM: así la tabla de IoU y el selector de referencia tienen con qué comparar.
    """

    name = "fake"

    def segment(self, image: Image, box: BoundingBox | None = None) -> SegmentationMask:
        height, width = image.shape[:2]
        if box is None:
            box = FakeHandDetector().detect(image)[0].box
        ys, xs = np.ogrid[:height, :width]
        cx, cy = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
        rx, ry = max((box.x2 - box.x1) / 2, 1), max((box.y2 - box.y1) / 2, 1)
        # Centro de cada píxel (+0,5): x2 e y2 son exclusivos, como en el resto de cajas.
        mask = ((xs + 0.5 - cx) / rx) ** 2 + ((ys + 0.5 - cy) / ry) ** 2 <= 1
        return SegmentationMask(mask, self.name)


class FakeSceneSegmenter:
    """Una 'persona' rectangular en el centro y el resto como fondo."""

    name = "fake"

    def segment(self, image: Image) -> list[SceneSegment]:
        height, width = image.shape[:2]
        person = np.zeros((height, width), dtype=bool)
        person[height // 6 :, width // 4 : 3 * width // 4] = True
        return [
            SceneSegment(
                label="persona",
                kind=SegmentKind.THING,
                mask=SegmentationMask(person, self.name),
                instance_id=1,
                score=0.9,
            ),
            SceneSegment(
                label="fondo",
                kind=SegmentKind.STUFF,
                mask=SegmentationMask(~person, self.name),
            ),
        ]
