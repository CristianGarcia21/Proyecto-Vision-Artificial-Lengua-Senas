"""Puertos (interfaces) del dominio.

Cada técnica de visión se implementa como un *adaptador* que cumple uno de estos contratos
(en `lsc_vision.infrastructure`). Los casos de uso solo conocen estos puertos, así que se
puede cambiar YOLO por otro detector, o HSV por K-means, sin tocar el resto del código.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from lsc_vision.domain.models import (
    BoundingBox,
    HandDetection,
    Image,
    LetterPrediction,
    SceneSegment,
    SegmentationMask,
)


@runtime_checkable
class HandDetector(Protocol):
    """Localiza manos en una imagen completa (p. ej. YOLO entrenado con clases propias)."""

    def detect(self, image: Image) -> list[HandDetection]: ...


@runtime_checkable
class LetterClassifier(Protocol):
    """Clasifica la letra a partir del recorte de una mano (p. ej. CNN con transfer learning)."""

    def classify(self, hand_crop: Image) -> LetterPrediction: ...


@runtime_checkable
class HandSegmenter(Protocol):
    """Produce la máscara de la mano (p. ej. HSV, K-means o segmentación semántica).

    `box` es opcional: si se entrega, el segmentador puede limitarse a esa región.
    """

    name: str

    def segment(self, image: Image, box: BoundingBox | None = None) -> SegmentationMask: ...


@runtime_checkable
class SceneSegmenter(Protocol):
    """Segmenta la escena completa (segmentación por instancias o panóptica)."""

    name: str

    def segment(self, image: Image) -> list[SceneSegment]: ...
