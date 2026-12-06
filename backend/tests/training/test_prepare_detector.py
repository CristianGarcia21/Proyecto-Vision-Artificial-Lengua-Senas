import pytest

from training.download_roboflow import api_key
from training.prepare_detector import prepare, to_box


def make_photo(root, split, name, label):
    for folder, suffix, content in (("images", ".jpg", "x"), ("labels", ".txt", label)):
        path = root / split / folder / f"{name}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def test_remaps_every_class_to_mano_and_drops_leaked_copies(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    (src / "data.yaml").write_text("names: ['A', 'B']\n", encoding="utf-8")
    make_photo(src, "train", "uno_jpg.rf.aa", "1 0.5 0.5 0.2 0.4")
    make_photo(src, "valid", "uno_jpg.rf.bb", "1 0.5 0.5 0.2 0.4")  # misma foto que en train
    make_photo(src, "valid", "dos_jpg.rf.cc", "0 0.1 0.2 0.5 0.2 0.5 0.6\n1 0.8 0.8 0.1 0.1")

    summary = prepare(src, out)

    assert summary["train"] == {"imagenes": 1, "manos": 1, "descartadas": 0}
    assert summary["valid"] == {"imagenes": 1, "manos": 2, "descartadas": 1}
    labels = (out / "valid/labels/dos_jpg.rf.cc.txt").read_text(encoding="utf-8").splitlines()
    assert labels[0] == "0 0.300000 0.400000 0.400000 0.400000"
    assert labels[1].startswith("0 ")
    assert "names: ['mano']" in (out / "data.yaml").read_text(encoding="utf-8")


def test_box_from_polygon():
    assert to_box([0.0, 0.0, 1.0, 0.0, 1.0, 0.5]) == (0.5, 0.25, 1.0, 0.5)


def test_missing_export_or_key(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        prepare(tmp_path, tmp_path / "out")
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="ROBOFLOW_API_KEY"):
        api_key(tmp_path / ".env")
