import cv2
import numpy as np
import pytest

from training.roboflow import crop_box, label_names, main, prepare


def _image(path, size=(100, 200)):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((*size, 3), 128, np.uint8))


def _export(root, rows_by_image):
    """Export falso de Roboflow en formato YOLO: {(split, nombre): ["clase cx cy w h", ...]}."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(
        "train: ../train/images\nnc: 3\nnames: ['A', 'G', 'b']\n", encoding="utf-8"
    )
    for (split, name), rows in rows_by_image.items():
        _image(root / split / "images" / f"{name}.jpg")
        labels = root / split / "labels" / f"{name}.txt"
        labels.parent.mkdir(parents=True, exist_ok=True)
        labels.write_text("\n".join(rows), encoding="utf-8")
    return root


def test_label_names_reads_inline_list(tmp_path):
    _export(tmp_path, {})
    assert label_names(tmp_path / "data.yaml") == ["A", "G", "B"]


def test_crop_box_from_yolo_box_is_square_around_the_hand():
    # Caja de 40 × 20 px centrada en (100, 50) en una imagen de 200 × 100.
    x1, y1, side = crop_box([0.5, 0.5, 0.2, 0.2], width=200, height=100, scale=1.25)
    assert side == 50
    assert (x1 + side / 2, y1 + side / 2) == (100, 50)


def test_crop_box_from_polygon_uses_its_bounds():
    polygon = [0.4, 0.4, 0.6, 0.4, 0.6, 0.6, 0.4, 0.6]  # 40 × 20 px en 200 × 100
    assert crop_box(polygon, width=200, height=100, scale=1.0) == (80, 30, 40)


def test_prepare_writes_square_crops_per_split_and_letter(tmp_path):
    src = _export(
        tmp_path / "src",
        {
            ("train", "uno_jpg.rf.aaa"): ["0 0.5 0.5 0.2 0.2"],
            ("valid", "dos_jpg.rf.bbb"): ["2 0.5 0.5 0.2 0.2"],
        },
    )
    counts = prepare(src, tmp_path / "out")

    crops = list((tmp_path / "out" / "train" / "A").glob("*.jpg"))
    assert len(crops) == 1
    height, width = cv2.imread(str(crops[0])).shape[:2]
    assert height == width == 50
    assert (tmp_path / "out" / "val" / "B").is_dir()  # "valid" pasa a "val", letra en mayúscula
    assert counts == {"train": {"A": 1}, "val": {"B": 1}}


def test_prepare_skips_letters_with_movement(tmp_path):
    src = _export(tmp_path / "src", {("train", "g_jpg.rf.aaa"): ["1 0.5 0.5 0.2 0.2"]})
    assert prepare(src, tmp_path / "out") == {}
    assert not (tmp_path / "out" / "train" / "G").exists()


def test_prepare_excludes_letters_on_request(tmp_path):
    # Letras que el dataset hace con otra forma: mejor no usarlas (#45).
    src = _export(
        tmp_path / "src",
        {
            ("train", "a_jpg.rf.aaa"): ["0 0.5 0.5 0.2 0.2"],
            ("train", "b_jpg.rf.bbb"): ["2 0.5 0.5 0.2 0.2"],
        },
    )
    assert prepare(src, tmp_path / "out", exclude={"B"}) == {"train": {"A": 1}}
    assert not (tmp_path / "out" / "train" / "B").exists()


def test_main_accepts_exclude_option(tmp_path):
    src = _export(tmp_path / "src", {("train", "b_jpg.rf.bbb"): ["2 0.5 0.5 0.2 0.2"]})
    main([str(src), str(tmp_path / "out"), "--exclude", "b"])
    assert not (tmp_path / "out" / "train" / "B").exists()


def test_prepare_drops_copies_of_train_images_from_val_and_test(tmp_path):
    # Roboflow puede dejar la misma foto original en dos splits (distinto hash .rf.).
    src = _export(
        tmp_path / "src",
        {
            ("train", "foto_jpg.rf.aaa"): ["0 0.5 0.5 0.2 0.2"],
            ("valid", "foto_jpg.rf.bbb"): ["0 0.5 0.5 0.2 0.2"],
            ("test", "foto_jpg.rf.ccc"): ["0 0.5 0.5 0.2 0.2"],
        },
    )
    assert prepare(src, tmp_path / "out") == {"train": {"A": 1}}


def test_prepare_keeps_every_crop_when_two_copies_are_in_train(tmp_path):
    # Dos copias de la misma foto en train no deben pisarse: el conteo debe ser real.
    src = _export(
        tmp_path / "src",
        {
            ("train", "foto_jpg.rf.aaa"): ["0 0.5 0.5 0.2 0.2"],
            ("train", "foto_jpg.rf.bbb"): ["0 0.5 0.5 0.2 0.2"],
        },
    )
    assert prepare(src, tmp_path / "out") == {"train": {"A": 2}}
    assert len(list((tmp_path / "out" / "train" / "A").glob("*.jpg"))) == 2


def test_prepare_rejects_missing_export(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare(tmp_path / "nada", tmp_path / "out")
