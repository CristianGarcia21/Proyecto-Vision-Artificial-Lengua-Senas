from types import SimpleNamespace

import numpy as np
import pytest

from lsc_vision.domain.models import BoundingBox
from lsc_vision.domain.ports import HandDetector
from lsc_vision.infrastructure.detection.yolo import YoloHandDetector


class StubYolo:
    """Imita la salida de `ultralytics.YOLO.predict` sin instalar Ultralytics."""

    def __init__(self, xyxy: list, conf: list) -> None:
        boxes = SimpleNamespace(
            xyxy=np.array(xyxy, dtype=float).reshape(-1, 4), conf=np.array(conf, dtype=float)
        )
        self._result = SimpleNamespace(boxes=boxes)
        self.options: dict = {}

    def predict(self, image, **options):
        self.options = options
        return [self._result]


def test_converts_boxes_sorted_by_confidence_and_clipped(image):
    model = StubYolo([[10.4, 20.6, 50, 60], [-5, 0, 200, 130]], [0.4, 0.9])
    detector = YoloHandDetector(model, confidence=0.3)

    assert isinstance(detector, HandDetector)
    first, second = detector.detect(image)
    assert first.box == BoundingBox(0, 0, 160, 120)
    assert first.confidence == pytest.approx(0.9)
    assert second.box == BoundingBox(10, 21, 50, 60)
    assert model.options["conf"] == 0.3
    assert "device" not in model.options


def test_ignores_degenerate_boxes_and_empty_results(image):
    assert YoloHandDetector(StubYolo([[30, 30, 30.2, 80]], [0.8])).detect(image) == []
    assert YoloHandDetector(StubYolo([], [])).detect(image) == []


def test_missing_weights_give_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="hand_detector.pt"):
        YoloHandDetector.from_models_dir(tmp_path)


def test_runs_with_ultralytics(tmp_path, image):
    ultralytics = pytest.importorskip("ultralytics")
    # Red sin entrenar a partir de la configuración: no descarga pesos.
    model = ultralytics.YOLO("yolo11n.yaml")
    detector = YoloHandDetector(model, image_size=160, device="cpu")
    assert isinstance(detector.detect(image), list)
