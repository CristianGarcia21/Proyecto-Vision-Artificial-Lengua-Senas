import cv2
import numpy as np
import pytest

from lsc_vision.domain.models import BoundingBox, HandDetection
from training.prepare_propias import mixed_data_yaml, prepare, split_by_letter


def make_photos(person_dir, letter, n, size=100):
    folder = person_dir / letter
    folder.mkdir(parents=True)
    for i in range(n):
        image = np.full((size, size, 3), i * 10, dtype=np.uint8)
        cv2.imwrite(str(folder / f"20261204-1200{i:02d}-000000.jpg"), image)


class StubDetector:
    """Encuentra una mano de 20x40 en el centro, salvo en las fotos que se le indiquen."""

    def __init__(self, miss_every=0):
        self.calls = 0
        self.miss_every = miss_every

    def detect(self, image):
        self.calls += 1
        if self.miss_every and self.calls % self.miss_every == 0:
            return []
        return [HandDetection(BoundingBox(40, 30, 60, 70), 0.6)]


def test_split_keeps_the_last_photos_of_each_letter_for_validation(tmp_path):
    make_photos(tmp_path, "A", 10)
    make_photos(tmp_path, "B", 11)

    split = split_by_letter(tmp_path, val_fraction=0.2)

    val_a = [p.name for letter, p in split["val"] if letter == "A"]
    assert val_a == ["20261204-120008-000000.jpg", "20261204-120009-000000.jpg"]
    assert sum(letter == "B" for letter, _ in split["val"]) == 3  # se redondea hacia arriba
    assert len(split["train"]) + len(split["val"]) == 21


def test_split_ignores_folders_that_are_not_letters(tmp_path):
    make_photos(tmp_path, "A", 5)
    (tmp_path / "notas").mkdir()

    split = split_by_letter(tmp_path, val_fraction=0.2)

    assert {letter for letter, _ in split["train"] + split["val"]} == {"A"}


def test_prepare_writes_square_crops_and_yolo_labels(tmp_path):
    person = tmp_path / "cristian"
    make_photos(person, "A", 5)
    out_cls, out_det = tmp_path / "cls", tmp_path / "det"

    summary = prepare(person, out_cls, out_det, StubDetector(), margin=0.25)

    assert summary == {
        "train": {"fotos": 4, "con_mano": 4, "sin_mano": 0, "etiquetadas": 4},
        "val": {"fotos": 1, "con_mano": 1, "sin_mano": 0, "etiquetadas": 1},
    }
    crops = sorted((out_cls / "train" / "A").glob("*.jpg"))
    assert len(crops) == 4
    assert cv2.imread(str(crops[0])).shape == (60, 60, 3)  # 40 + 2 × 25 % de margen
    label = next((out_det / "val" / "labels").glob("*.txt")).read_text(encoding="utf-8")
    assert label == "0 0.500000 0.500000 0.200000 0.400000"
    assert len(list((out_det / "val" / "images").glob("*.jpg"))) == 1


def test_photos_without_a_hand_keep_the_whole_photo_for_the_classifier(tmp_path):
    person = tmp_path / "cristian"
    make_photos(person, "A", 5)
    out_cls, out_det = tmp_path / "cls", tmp_path / "det"

    summary = prepare(person, out_cls, out_det, StubDetector(miss_every=2), margin=0.2)

    assert summary["train"]["sin_mano"] == 2
    whole = [
        p for p in (out_cls / "train" / "A").glob("*.jpg") if cv2.imread(str(p)).shape[0] == 100
    ]
    assert len(whole) == 2
    # El detector no aprende de fotos sin caja: se listan para revisarlas.
    assert len(list((out_det / "train" / "images").glob("*.jpg"))) == 2
    assert len((out_det / "sin_mano.txt").read_text(encoding="utf-8").split()) == 2


def test_doubtful_boxes_crop_for_the_classifier_but_do_not_label_the_detector(tmp_path):
    # Las cajas poco seguras suelen ser holgadas: el detector aprendería cajas holgadas.
    person = tmp_path / "cristian"
    make_photos(person, "A", 5)
    out_cls, out_det = tmp_path / "cls", tmp_path / "det"

    summary = prepare(person, out_cls, out_det, StubDetector(), label_confidence=0.9)

    assert summary["train"]["con_mano"] == 4
    assert summary["train"]["etiquetadas"] == 0
    assert not list((out_det / "train" / "labels").glob("*.txt"))
    crops = list((out_cls / "train" / "A").glob("*.jpg"))
    assert all(cv2.imread(str(p)).shape[0] < 100 for p in crops)
    assert len((out_det / "dudosas.txt").read_text(encoding="utf-8").splitlines()) == 5


def test_mixed_data_yaml_adds_own_photos_to_roboflow(tmp_path):
    roboflow, propias = tmp_path / "roboflow_lsc", tmp_path / "propias_detector"
    (roboflow / "train" / "images").mkdir(parents=True)

    path = mixed_data_yaml(roboflow, propias, tmp_path / "mix.yaml")

    text = path.read_text(encoding="utf-8")
    assert f"- {(roboflow / 'train' / 'images').resolve().as_posix()}" in text
    assert f"- {(propias / 'train' / 'images').resolve().as_posix()}" in text
    assert f"test: {(roboflow / 'test' / 'images').resolve().as_posix()}" in text
    assert "names: ['mano']" in text


def test_missing_roboflow_dataset_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_detector"):
        mixed_data_yaml(tmp_path / "no", tmp_path / "p", tmp_path / "mix.yaml")
