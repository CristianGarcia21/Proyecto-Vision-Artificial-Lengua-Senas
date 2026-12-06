import numpy as np
import pytest

from lsc_vision.config import Settings
from lsc_vision.container import build_container
from lsc_vision.domain.models import BoundingBox, SegmentationMask
from lsc_vision.domain.ports import HandSegmenter
from lsc_vision.infrastructure.segmentation.kmeans import KMeansHandSegmenter

BOX = BoundingBox(40, 20, 120, 100)


def hand_truth(image: np.ndarray) -> SegmentationMask:
    truth = np.zeros(image.shape[:2], dtype=bool)
    truth[40:80, 60:100] = True  # el parche color piel de la imagen sintética
    return SegmentationMask(truth, "truth")


@pytest.mark.parametrize(("variant", "name"), [("color", "kmeans"), ("gray", "kmeans_gray")])
def test_finds_the_patch_inside_the_box(image, variant, name):
    segmenter = KMeansHandSegmenter(variant=variant, k=2)
    mask = segmenter.segment(image, BOX)

    assert isinstance(segmenter, HandSegmenter)
    assert mask.method == name
    assert mask.iou(hand_truth(image)) > 0.9


def test_without_box_uses_the_whole_image(image):
    assert KMeansHandSegmenter(k=2).segment(image).iou(hand_truth(image)) > 0.9


def test_uniform_region_gives_an_empty_mask():
    flat = np.full((60, 60, 3), 128, dtype=np.uint8)
    assert KMeansHandSegmenter().segment(flat).coverage == 0.0


def test_is_deterministic(image):
    noisy = image + np.random.default_rng(0).integers(0, 30, image.shape, dtype=np.uint8)
    segmenter = KMeansHandSegmenter()
    first, second = segmenter.segment(noisy, BOX), segmenter.segment(noisy, BOX)
    assert np.array_equal(first.data, second.data)


@pytest.mark.parametrize("kwargs", [{"variant": "hsl"}, {"k": 1}])
def test_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        KMeansHandSegmenter(**kwargs)


def test_registered_in_the_container(image):
    settings = Settings(_env_file=None, hand_segmenters=["hsv", "kmeans", "kmeans_gray"])
    comparison = build_container(settings).compare_segmenters.execute(image)
    assert list(comparison.masks) == ["hsv", "kmeans", "kmeans_gray"]
