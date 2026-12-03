"""Caso de uso: segmentar la escena completa (instancias / panóptica) para ubicar al señante."""

from __future__ import annotations

from lsc_vision.domain.models import Image, SceneSegment
from lsc_vision.domain.ports import SceneSegmenter


class SegmentScene:
    def __init__(self, segmenter: SceneSegmenter) -> None:
        self._segmenter = segmenter

    @property
    def method(self) -> str:
        return self._segmenter.name

    def execute(self, image: Image) -> list[SceneSegment]:
        return self._segmenter.segment(image)
