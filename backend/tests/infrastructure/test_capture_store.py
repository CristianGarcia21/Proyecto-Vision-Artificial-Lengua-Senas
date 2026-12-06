import cv2
import numpy as np
import pytest

from lsc_vision.infrastructure.captures import (
    CAPTURE_LETTERS,
    CaptureStore,
    InvalidCaptureError,
)
from lsc_vision.infrastructure.image_codec import InvalidImageError


def _jpeg(width: int = 200, height: int = 100) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, width // 2 :] = 255  # mitad derecha blanca: permite ver qué se recortó
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def test_capture_letters_are_the_21_static_letters():
    assert "".join(CAPTURE_LETTERS) == "ABCDEFIKLMNOPQRTUVWXY"


def test_save_writes_center_square_crop_in_person_letter_folder(tmp_path):
    store = CaptureStore(tmp_path)

    count = store.save("cristian", "A", _jpeg(200, 100))

    assert count == 1
    files = list((tmp_path / "cristian" / "A").glob("*.jpg"))
    assert len(files) == 1
    saved = cv2.imread(str(files[0]))
    # Igual que CenterBoxDetector: cuadrado de 0,6 × el lado menor, centrado.
    assert saved.shape[:2] == (60, 60)


def test_save_counts_each_new_photo(tmp_path):
    store = CaptureStore(tmp_path)
    store.save("cristian", "B", _jpeg())
    store.save("cristian", "B", _jpeg())

    assert store.save("cristian", "B", _jpeg()) == 3
    assert len(set((tmp_path / "cristian" / "B").iterdir())) == 3


def test_counts_lists_every_letter_with_zero_by_default(tmp_path):
    store = CaptureStore(tmp_path)
    store.save("ana", "C", _jpeg())

    counts = store.counts("ana")

    assert list(counts) == list(CAPTURE_LETTERS)
    assert counts["C"] == 1
    assert counts["A"] == 0


def test_counts_of_unknown_person_are_all_zero(tmp_path):
    assert set(CaptureStore(tmp_path).counts("nadie").values()) == {0}


def test_delete_last_removes_the_newest_photo(tmp_path):
    store = CaptureStore(tmp_path)
    store.save("ana", "D", _jpeg())
    first = sorted((tmp_path / "ana" / "D").iterdir())
    store.save("ana", "D", _jpeg())

    assert store.delete_last("ana", "D") == 1
    assert sorted((tmp_path / "ana" / "D").iterdir()) == first


def test_delete_last_without_photos_raises(tmp_path):
    with pytest.raises(LookupError):
        CaptureStore(tmp_path).delete_last("ana", "D")


@pytest.mark.parametrize("person", ["", "../fuera", "Ana", "ana maria", "a" * 33, "-ana"])
def test_rejects_invalid_person(tmp_path, person):
    with pytest.raises(InvalidCaptureError):
        CaptureStore(tmp_path).save(person, "A", _jpeg())


@pytest.mark.parametrize("letter", ["G", "Z", "a", "AB", ".."])
def test_rejects_letters_outside_the_static_alphabet(tmp_path, letter):
    with pytest.raises(InvalidCaptureError):
        CaptureStore(tmp_path).save("ana", letter, _jpeg())


def test_rejects_invalid_image_without_writing(tmp_path):
    with pytest.raises(InvalidImageError):
        CaptureStore(tmp_path).save("ana", "A", b"nada")
    assert not (tmp_path / "ana").exists()


def test_save_also_keeps_the_full_frame_untouched(tmp_path):
    # Para reentrenar YOLO hace falta la mano dentro del cuadro entero (#63).
    crops, frames = tmp_path / "propias", tmp_path / "escenas"
    store = CaptureStore(crops, frames_root=frames)
    data = _jpeg(200, 100)

    store.save("ana", "B", data)

    [crop] = (crops / "ana" / "B").iterdir()
    [frame] = (frames / "ana" / "B").iterdir()
    assert frame.name == crop.name
    assert frame.read_bytes() == data  # sin recomprimir
    assert cv2.imread(str(crop)).shape[:2] == (60, 60)


def test_delete_last_also_removes_its_full_frame(tmp_path):
    crops, frames = tmp_path / "propias", tmp_path / "escenas"
    store = CaptureStore(crops, frames_root=frames)
    store.save("ana", "B", _jpeg())
    store.save("ana", "B", _jpeg())

    store.delete_last("ana", "B")

    assert [p.name for p in (frames / "ana" / "B").iterdir()] == [
        p.name for p in (crops / "ana" / "B").iterdir()
    ]


def test_without_frames_root_only_the_crop_is_saved(tmp_path):
    CaptureStore(tmp_path / "propias").save("ana", "B", _jpeg())

    assert not (tmp_path / "escenas").exists()


def test_settings_point_frames_to_their_own_folder():
    from pathlib import Path

    from lsc_vision.config import Settings

    assert Settings(_env_file=None).frames_dir == Path("data/escenas")
