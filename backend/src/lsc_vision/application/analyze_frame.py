"""Caso de uso: analizar un frame (detectar manos, clasificar la letra y segmentar la mano)."""

from __future__ import annotations

import time
from collections.abc import Callable

from lsc_vision.domain.models import FrameAnalysis, HandAnalysis, HandDetection, Image
from lsc_vision.domain.ports import HandDetector, HandSegmenter, LetterClassifier


class HandTrack:
    """Memoria de la última mano de una transmisión en vivo (#59).

    Si el detector la pierde, se reutiliza su caja durante `hold_frames` frames para que la
    vista no parpadee. Cada conexión tiene la suya: el caso de uso se comparte entre clientes.
    """

    def __init__(self, hold_frames: int) -> None:
        self._hold_frames = hold_frames
        self._last: list[HandDetection] = []
        self._missed = 0

    def update(self, detections: list[HandDetection]) -> list[HandDetection]:
        if detections:
            self._last, self._missed = detections, 0
            return detections
        if self._last and self._missed < self._hold_frames:
            self._missed += 1
            return self._last
        self._last = []
        return []


class AnalyzeFrame:
    def __init__(
        self,
        detector: HandDetector,
        classifier: LetterClassifier,
        segmenter: HandSegmenter | None = None,
        min_confidence: float = 0.25,
        crop_margin: float | None = None,
        max_hands: int | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._detector = detector
        self._classifier = classifier
        self._segmenter = segmenter
        self._min_confidence = min_confidence
        self._crop_margin = crop_margin
        self._max_hands = max_hands
        self._clock = clock

    def execute(self, image: Image, track: HandTrack | None = None) -> FrameAnalysis:
        start = self._clock()
        height, width = image.shape[:2]

        detections = sorted(
            (d for d in self._detector.detect(image) if d.confidence >= self._min_confidence),
            key=lambda d: d.confidence,
            reverse=True,
        )[: self._max_hands]
        if track is not None:
            detections = track.update(detections)

        hands: list[HandAnalysis] = []
        for detection in detections:
            box = detection.box.clip(width, height)
            # Con `crop_margin`, el clasificador ve un cuadrado con margen alrededor de la mano.
            crop_box = (
                box
                if self._crop_margin is None
                else detection.box.square_around(self._crop_margin).clip(width, height)
            )
            crop = image[crop_box.y1 : crop_box.y2, crop_box.x1 : crop_box.x2]
            prediction = self._classifier.classify(crop) if crop.size else None
            mask = self._segmenter.segment(image, box) if self._segmenter else None
            hands.append(HandAnalysis(detection=detection, prediction=prediction, mask=mask))

        latency_ms = (self._clock() - start) * 1000
        return FrameAnalysis(width=width, height=height, hands=tuple(hands), latency_ms=latency_ms)
