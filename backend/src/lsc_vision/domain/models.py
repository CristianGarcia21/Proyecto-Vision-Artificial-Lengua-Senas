"""Entidades del dominio.

Son objetos inmutables y sin dependencias de frameworks (ni FastAPI, ni PyTorch, ni YOLO).
Solo usan numpy para representar imágenes y máscaras.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

# Imagen en formato OpenCV: arreglo (alto, ancho, 3) uint8 en orden BGR.
Image = np.ndarray


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Caja en píxeles: (x1, y1) esquina superior izquierda, (x2, y2) inferior derecha."""

    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self) -> None:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(f"Caja inválida: {self}")

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    def clip(self, width: int, height: int) -> BoundingBox:
        """Recorta la caja para que quede dentro de una imagen de tamaño (width, height)."""
        x1 = min(max(self.x1, 0), width - 1)
        y1 = min(max(self.y1, 0), height - 1)
        x2 = min(max(self.x2, x1 + 1), width)
        y2 = min(max(self.y2, y1 + 1), height)
        return BoundingBox(x1, y1, x2, y2)

    def square_around(self, margin: float) -> BoundingBox:
        """Cuadrado con el mismo centro, de lado igual al lado mayor más `margin` por cada lado.

        Puede salirse de la imagen: hay que pasarlo por `clip`.
        """
        side = round(max(self.width, self.height) * (1 + 2 * margin))
        x1 = (self.x1 + self.x2 - side) // 2
        y1 = (self.y1 + self.y2 - side) // 2
        return BoundingBox(x1, y1, x1 + side, y1 + side)

    def iou(self, other: BoundingBox) -> float:
        """Intersección sobre unión entre dos cajas."""
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union else 0.0


@dataclass(frozen=True, slots=True)
class HandDetection:
    """Una mano detectada en la imagen."""

    box: BoundingBox
    confidence: float


@dataclass(frozen=True, slots=True)
class LetterPrediction:
    """Letra del alfabeto dactilológico reconocida en el recorte de una mano."""

    letter: str
    confidence: float
    top_k: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class SegmentationMask:
    """Máscara binaria del mismo tamaño que la imagen (alto, ancho), tipo bool."""

    data: np.ndarray
    method: str

    def __post_init__(self) -> None:
        if self.data.ndim != 2 or self.data.dtype != np.bool_:
            raise ValueError("La máscara debe ser un arreglo 2D de tipo bool")

    @property
    def coverage(self) -> float:
        """Fracción de píxeles activos."""
        return float(self.data.mean()) if self.data.size else 0.0

    def iou(self, other: SegmentationMask) -> float:
        """Intersección sobre unión entre dos máscaras del mismo tamaño."""
        if self.data.shape != other.data.shape:
            raise ValueError("Las máscaras deben tener el mismo tamaño")
        union = np.logical_or(self.data, other.data).sum()
        if union == 0:
            return 1.0
        return float(np.logical_and(self.data, other.data).sum() / union)


class SegmentKind(StrEnum):
    """En segmentación panóptica: 'thing' = objeto contable, 'stuff' = región amorfa."""

    THING = "thing"
    STUFF = "stuff"


@dataclass(frozen=True, slots=True, eq=False)
class SceneSegment:
    """Un segmento de la escena (por ejemplo, una persona o el fondo)."""

    label: str
    kind: SegmentKind
    mask: SegmentationMask
    instance_id: int | None = None
    score: float | None = None


@dataclass(frozen=True, slots=True, eq=False)
class HandAnalysis:
    """Resultado completo para una mano: detección, letra y máscara."""

    detection: HandDetection
    prediction: LetterPrediction | None
    mask: SegmentationMask | None


@dataclass(frozen=True, slots=True, eq=False)
class FrameAnalysis:
    """Resultado del análisis de un frame."""

    width: int
    height: int
    hands: tuple[HandAnalysis, ...]
    latency_ms: float
