import numpy as np

from lsc_vision.config import Settings
from lsc_vision.container import HAND_SEGMENTERS
from lsc_vision.infrastructure.segmentation.hsv import HsvSkinSegmenter
from training.calibrate_hsv import coordinate_search


def test_search_improves_one_bound_at_a_time():
    target = (5, 40)
    score = lambda b: -abs(b[0] - target[0]) - abs(b[1] - target[1])  # noqa: E731
    best, value = coordinate_search((0, 0), score, candidates=((0, 5, 9), (0, 40, 80)))
    assert best == target and value == 0


def test_hue_wraps_around_red():
    # Rojo casi magenta (H≈175) y piel anaranjada (H≈10).
    image = np.array([[(60, 40, 220), (120, 160, 220)]], dtype=np.uint8).repeat(20, 0).repeat(20, 1)
    wrapped = HsvSkinSegmenter(lower=(170, 30, 60), upper=(25, 255, 255)).segment(image)
    plain = HsvSkinSegmenter(lower=(0, 30, 60), upper=(25, 255, 255)).segment(image)
    assert wrapped.data[10, 10] and wrapped.data[10, 30]
    assert not plain.data[10, 10] and plain.data[10, 30]


def test_ranges_come_from_the_environment(monkeypatch, image):
    monkeypatch.setenv("LSC_HSV_LOWER", "[100, 0, 0]")
    monkeypatch.setenv("LSC_HSV_UPPER", "[110, 255, 255]")
    segmenter = HAND_SEGMENTERS["hsv"](Settings(_env_file=None))
    assert segmenter.segment(image).coverage == 0.0
