"""Caso de uso: analizar un frame (detectar manos, clasificar la letra y segmentar la mano)."""

from __future__ import annotations

import time
from collections.abc import Callable

from lsc_vision.domain.models import FrameAnalysis, HandAnalysis, Image
from lsc_vision.domain.ports import HandDetector, HandSegmenter, LetterClassifier


class AnalyzeFrame:
    def __init__(
        self,
        detector: HandDetector,
        classifier: LetterClassifier,
        segmenter: HandSegmenter | None = None,
        min_confidence: float = 0.25,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._detector = detector
        self._classifier = classifier
        self._segmenter = segmenter
        self._min_confidence = min_confidence
        self._clock = clock

    def execute(self, image: Image) -> FrameAnalysis:
        start = self._clock()
        height, width = image.shape[:2]

        hands: list[HandAnalysis] = []
        for detection in self._detector.detect(image):
            if detection.confidence < self._min_confidence:
                continue
            box = detection.box.clip(width, height)
            crop = image[box.y1 : box.y2, box.x1 : box.x2]
            prediction = self._classifier.classify(crop) if crop.size else None
            mask = self._segmenter.segment(image, box) if self._segmenter else None
            hands.append(HandAnalysis(detection=detection, prediction=prediction, mask=mask))

        latency_ms = (self._clock() - start) * 1000
        return FrameAnalysis(width=width, height=height, hands=tuple(hands), latency_ms=latency_ms)
