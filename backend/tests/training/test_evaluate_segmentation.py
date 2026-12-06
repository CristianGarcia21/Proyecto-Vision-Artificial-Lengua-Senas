import cv2
import pytest

from lsc_vision.domain.models import BoundingBox
from lsc_vision.infrastructure.fakes import FakeHandSegmenter
from lsc_vision.infrastructure.segmentation.hsv import HsvSkinSegmenter
from training.evaluate_segmentation import evaluate, write_report
from training.segmentation_data import yolo_box


@pytest.fixture
def split_dir(tmp_path, image):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    for name in ("a", "b"):
        cv2.imwrite(str(tmp_path / "images" / f"{name}.jpg"), image)
        (tmp_path / "labels" / f"{name}.txt").write_text("0 0.5 0.5 0.5 0.5", encoding="utf-8")
    return tmp_path


def test_yolo_box():
    assert yolo_box("0 0.5 0.5 0.5 0.5", 160, 120) == BoundingBox(40, 30, 120, 90)


def test_reports_mean_iou_per_method(split_dir, tmp_path):
    rows = evaluate(split_dir, HsvSkinSegmenter(), [HsvSkinSegmenter(), FakeHandSegmenter()])
    summary = write_report(rows, tmp_path / "out")

    assert len(rows) == 2
    assert summary[0] == {
        "metodo": "hsv",
        "imagenes": 2,
        "iou_medio": 1.0,
        "desviacion": 0.0,
        "mediana": 1.0,
    }
    assert 0 < summary[1]["iou_medio"] < 1
    for name in ("per_image.csv", "summary.csv", "summary.md", "buenos.jpg", "malos.jpg"):
        assert (tmp_path / "out" / name).exists()


def test_empty_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluate(tmp_path, HsvSkinSegmenter(), [HsvSkinSegmenter()])
