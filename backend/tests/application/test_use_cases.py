import numpy as np
import pytest

from lsc_vision.application.analyze_frame import AnalyzeFrame, HandTrack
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


def test_analyze_frame_classifies_a_square_crop_with_margin(image):
    # La caja que se reporta es la del detector; el clasificador ve un cuadrado con margen (#59).
    box = BoundingBox(40, 30, 60, 70)  # 20x40
    classifier = StubClassifier()
    use_case = AnalyzeFrame(StubDetector([HandDetection(box, 0.9)]), classifier, crop_margin=0.25)

    result = use_case.execute(image)

    assert classifier.crop_shapes == [(60, 60, 3)]
    assert result.hands[0].detection.box == box


def test_analyze_frame_keeps_only_the_most_confident_hands(image):
    detector = StubDetector(
        [
            HandDetection(BoundingBox(0, 0, 10, 10), 0.4),
            HandDetection(BoundingBox(50, 50, 90, 90), 0.8),
        ]
    )
    result = AnalyzeFrame(detector, StubClassifier(), max_hands=1).execute(image)

    assert [h.detection.confidence for h in result.hands] == [0.8]


class TestHandTrack:
    """Si el detector pierde la mano unos frames, se reutiliza la última caja (#59)."""

    hand = HandDetection(BoundingBox(10, 10, 50, 50), 0.9)

    def test_holds_the_last_hand_for_a_few_frames(self):
        track = HandTrack(hold_frames=2)
        assert track.update([self.hand]) == [self.hand]
        assert track.update([]) == [self.hand]
        assert track.update([]) == [self.hand]
        assert track.update([]) == []

    def test_a_new_detection_resets_the_count(self):
        track = HandTrack(hold_frames=1)
        track.update([self.hand])
        track.update([])
        other = HandDetection(BoundingBox(60, 60, 90, 90), 0.7)
        assert track.update([other]) == [other]
        assert track.update([]) == [other]

    def test_zero_hold_frames_never_holds(self):
        track = HandTrack(hold_frames=0)
        track.update([self.hand])
        assert track.update([]) == []

    def test_analyze_frame_uses_the_track(self, image):
        detector = StubDetector([self.hand])
        use_case = AnalyzeFrame(detector, StubClassifier())
        track = HandTrack(hold_frames=1)

        use_case.execute(image, track)
        detector.detections = []
        held = use_case.execute(image, track)

        assert [h.detection for h in held.hands] == [self.hand]
        assert held.hands[0].prediction is not None
        assert use_case.execute(image, track).hands == ()

    def test_low_confidence_detections_do_not_refresh_the_track(self, image):
        detector = StubDetector([self.hand])
        use_case = AnalyzeFrame(detector, StubClassifier(), min_confidence=0.5)
        track = HandTrack(hold_frames=1)
        use_case.execute(image, track)

        detector.detections = [HandDetection(BoundingBox(0, 0, 5, 5), 0.1)]
        result = use_case.execute(image, track)

        assert [h.detection for h in result.hands] == [self.hand]
