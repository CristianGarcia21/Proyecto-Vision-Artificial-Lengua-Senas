import numpy as np
import pytest

from lsc_vision.domain.models import BoundingBox, SegmentationMask


class TestBoundingBox:
    def test_rejects_invalid_box(self):
        with pytest.raises(ValueError):
            BoundingBox(10, 10, 5, 20)

    def test_dimensions(self):
        box = BoundingBox(0, 0, 4, 2)
        assert (box.width, box.height, box.area) == (4, 2, 8)

    def test_clip_keeps_box_inside_image(self):
        assert BoundingBox(-5, -5, 50, 50).clip(20, 10) == BoundingBox(0, 0, 20, 10)

    def test_iou(self):
        a = BoundingBox(0, 0, 10, 10)
        assert a.iou(a) == 1.0
        assert a.iou(BoundingBox(20, 20, 30, 30)) == 0.0
        assert a.iou(BoundingBox(5, 0, 15, 10)) == pytest.approx(50 / 150)


class TestSegmentationMask:
    def test_rejects_non_bool(self):
        with pytest.raises(ValueError):
            SegmentationMask(np.zeros((2, 2), dtype=np.uint8), "x")

    def test_coverage_and_iou(self):
        a = np.zeros((4, 4), dtype=bool)
        a[:2] = True
        b = np.zeros((4, 4), dtype=bool)
        b[1:3] = True
        mask_a, mask_b = SegmentationMask(a, "a"), SegmentationMask(b, "b")
        assert mask_a.coverage == 0.5
        assert mask_a.iou(mask_b) == pytest.approx(4 / 12)

    def test_iou_of_empty_masks_is_one(self):
        empty = SegmentationMask(np.zeros((3, 3), dtype=bool), "x")
        assert empty.iou(empty) == 1.0


class TestSquareAround:
    """Recorte para el clasificador (#59): cuadrado, centrado en la caja y con margen."""

    def test_squares_the_longest_side_with_margin(self):
        box = BoundingBox(40, 20, 60, 60).square_around(margin=0.25)  # 20x40, centro (50, 40)
        assert (box.width, box.height) == (60, 60)
        assert (box.x1 + box.x2, box.y1 + box.y2) == (100, 80)

    def test_without_margin_only_squares(self):
        box = BoundingBox(0, 0, 30, 10).square_around(margin=0.0)
        assert (box.width, box.height) == (30, 30)

    def test_may_go_outside_the_image_until_clipped(self):
        box = BoundingBox(0, 0, 20, 20).square_around(margin=0.5).clip(100, 100)
        assert box == BoundingBox(0, 0, 30, 30)
