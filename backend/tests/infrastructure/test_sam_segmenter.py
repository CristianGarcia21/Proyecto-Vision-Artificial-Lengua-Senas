from types import SimpleNamespace

import numpy as np

from lsc_vision.application.compare_segmenters import CompareSegmenters
from lsc_vision.domain.models import BoundingBox
from lsc_vision.domain.ports import HandSegmenter
from lsc_vision.infrastructure.fakes import FakeHandSegmenter
from lsc_vision.infrastructure.segmentation.sam import SamHandSegmenter


class StubSam:
    """Imita `ultralytics.SAM.predict`: devuelve toda la imagen como máscara."""

    def __init__(self, masks: np.ndarray | None) -> None:
        self._masks = masks
        self.prompt: list | None = None

    def predict(self, image, bboxes, points, labels, **options):
        self.prompt, self.points, self.labels = bboxes, points, labels
        masks = None if self._masks is None else SimpleNamespace(data=self._masks)
        return [SimpleNamespace(masks=masks)]


def test_uses_the_box_as_prompt_and_stays_inside_it(image):
    model = StubSam(np.ones((1, 120, 160)))
    segmenter = SamHandSegmenter(model)
    mask = segmenter.segment(image, BoundingBox(10, 20, 50, 80))

    assert isinstance(segmenter, HandSegmenter)
    assert model.prompt == [[10, 20, 50, 80]]
    assert (model.points, model.labels) == ([[[30, 50]]], [[1]])
    assert mask.method == "sam"
    assert mask.data.sum() == 40 * 60


def test_without_box_prompts_the_center_square(image):
    model = StubSam(np.ones((1, 60, 80)))  # máscara a media resolución: se reescala
    mask = SamHandSegmenter(model).segment(image)
    assert model.prompt == [[44, 24, 116, 96]]
    assert mask.data.shape == (120, 160)
    assert mask.data.sum() == 72 * 72


def test_drops_loose_specks(image):
    masks = np.zeros((1, 120, 160))
    masks[0, 40:80, 60:100] = 1
    masks[0, 2:4, 2:4] = 1
    assert (
        SamHandSegmenter(StubSam(masks)).segment(image, BoundingBox(0, 0, 160, 120)).data.sum()
        == 1600
    )


def test_inverts_a_mask_that_marks_the_background(image):
    masks = np.ones((1, 120, 160))
    masks[0, 40:80, 60:100] = 0  # SAM marcó todo menos la mano (el centro queda fuera)
    mask = SamHandSegmenter(StubSam(masks)).segment(image, BoundingBox(0, 0, 160, 120))
    assert mask.data.sum() == 1600
    assert mask.data[60, 80]


def test_no_result_gives_an_empty_mask(image):
    assert SamHandSegmenter(StubSam(None)).segment(image).coverage == 0.0


def test_sam_is_the_default_reference(image):
    sam = SamHandSegmenter(StubSam(np.ones((1, 120, 160))))
    compare = CompareSegmenters([FakeHandSegmenter(), sam])
    assert compare.execute(image).reference == "sam"
    assert compare.execute(image, "fake").reference == "fake"
