import numpy as np
import pytest

from lsc_vision.application.analyze_frame import AnalyzeFrame
from lsc_vision.application.compare_segmenters import CompareSegmenters
from lsc_vision.domain.models import (
    BoundingBox,
    HandDetection,
    LetterPrediction,
    SegmentationMask,
)


class StubDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, image):
        return self.detections


class StubClassifier:
    def __init__(self):
        self.crop_shapes = []

    def classify(self, hand_crop):
        self.crop_shapes.append(hand_crop.shape)
        return LetterPrediction("A", 0.99)


class StubSegmenter:
    def __init__(self, name, fill):
        self.name = name
        self.fill = fill

    def segment(self, image, box=None):
        return SegmentationMask(np.full(image.shape[:2], self.fill, dtype=bool), self.name)


def test_analyze_frame_classifies_each_confident_hand(image):
    detector = StubDetector(
        [
            HandDetection(BoundingBox(10, 20, 50, 60), 0.9),
            HandDetection(BoundingBox(0, 0, 5, 5), 0.1),  # descartada por confianza
        ]
    )
    classifier = StubClassifier()
    use_case = AnalyzeFrame(detector, classifier, StubSegmenter("s", True), min_confidence=0.5)

    result = use_case.execute(image)

    assert len(result.hands) == 1
    assert result.hands[0].prediction.letter == "A"
    assert result.hands[0].mask is not None
    assert classifier.crop_shapes == [(40, 40, 3)]
    assert (result.width, result.height) == (160, 120)


def test_analyze_frame_clips_boxes_outside_image(image):
    detector = StubDetector([HandDetection(BoundingBox(150, 110, 400, 400), 0.9)])
    classifier = StubClassifier()

    AnalyzeFrame(detector, classifier).execute(image)

    assert classifier.crop_shapes == [(10, 10, 3)]


def test_compare_segmenters_reports_iou_against_reference(image):
    use_case = CompareSegmenters([StubSegmenter("full", True), StubSegmenter("empty", False)])

    result = use_case.execute(image, reference="full")

    assert result.iou_vs_reference == {"full": 1.0, "empty": 0.0}


def test_compare_segmenters_rejects_unknown_reference(image):
    with pytest.raises(ValueError):
        CompareSegmenters([StubSegmenter("a", True)]).execute(image, reference="zzz")
