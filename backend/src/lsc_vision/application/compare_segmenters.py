"""Caso de uso: comparar varios métodos de segmentación de la mano sobre la misma imagen.

Permite medir, por ejemplo, qué tanto se parece la máscara de HSV o de K-means a la de un
modelo de segmentación semántica (IoU), que es el análisis comparativo del informe.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from lsc_vision.domain.models import BoundingBox, Image, SegmentationMask
from lsc_vision.domain.ports import HandDetector, HandSegmenter


@dataclass(frozen=True, slots=True, eq=False)
class SegmentationComparison:
    box: BoundingBox | None
    masks: dict[str, SegmentationMask]
    reference: str
    iou_vs_reference: dict[str, float]


class CompareSegmenters:
    def __init__(
        self,
        segmenters: Sequence[HandSegmenter],
        detector: HandDetector | None = None,
    ) -> None:
        if not segmenters:
            raise ValueError("Se necesita al menos un segmentador")
        self._segmenters = list(segmenters)
        self._detector = detector

    @property
    def available(self) -> list[str]:
        return [s.name for s in self._segmenters]

    def execute(self, image: Image, reference: str | None = None) -> SegmentationComparison:
        box = self._best_box(image)
        masks = {s.name: s.segment(image, box) for s in self._segmenters}

        # SAM es la referencia por defecto si está configurado (#6); si no, el primero.
        reference = reference or ("sam" if "sam" in masks else self._segmenters[0].name)
        if reference not in masks:
            raise ValueError(f"Referencia desconocida: {reference}. Opciones: {self.available}")

        ref_mask = masks[reference]
        ious = {name: mask.iou(ref_mask) for name, mask in masks.items()}
        return SegmentationComparison(
            box=box, masks=masks, reference=reference, iou_vs_reference=ious
        )

    def _best_box(self, image: Image) -> BoundingBox | None:
        if self._detector is None:
            return None
        detections = self._detector.detect(image)
        if not detections:
            return None
        height, width = image.shape[:2]
        best = max(detections, key=lambda d: d.confidence)
        return best.box.clip(width, height)
