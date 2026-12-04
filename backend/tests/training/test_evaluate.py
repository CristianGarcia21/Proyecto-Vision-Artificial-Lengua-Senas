import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import cv2  # noqa: E402
from PIL import Image  # noqa: E402

from training.classifier import CheckpointMeta, build_model, save_checkpoint  # noqa: E402
from training.evaluate_classifier import (  # noqa: E402
    confused_pairs,
    main,
    measure_latency,
    render_confusion_matrix,
    summarize,
)

LABELS = ["A", "B", "C"]


def test_summarize_accuracy_and_per_letter_f1():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 0, 1, 2, 2, 2]
    report = summarize(y_true, y_pred, LABELS)

    assert report["accuracy"] == pytest.approx(5 / 6)
    assert report["per_letter"]["A"]["f1"] == pytest.approx(1.0)
    assert report["per_letter"]["B"]["recall"] == pytest.approx(0.5)
    assert report["per_letter"]["C"]["precision"] == pytest.approx(2 / 3)
    assert report["per_letter"]["B"]["support"] == 2
    assert report["macro_f1"] == pytest.approx(np.mean([1.0, 2 / 3, 0.8]))
    assert report["confusion_matrix"] == [[2, 0, 0], [0, 1, 1], [0, 0, 2]]


def test_summarize_keeps_letters_missing_from_the_set():
    """Fotos propias pueden no tener todas las letras: la fila queda en ceros, sin romper."""
    report = summarize([0, 0], [0, 1], LABELS)
    assert report["per_letter"]["C"]["support"] == 0
    assert len(report["confusion_matrix"]) == 3


def test_confused_pairs_sorted_and_ignores_diagonal():
    cm = np.array([[9, 3, 0], [1, 8, 0], [0, 5, 4]])
    pairs = confused_pairs(cm, LABELS, top=2)
    assert pairs == [
        {"true": "C", "predicted": "B", "count": 5, "rate": pytest.approx(5 / 9)},
        {"true": "A", "predicted": "B", "count": 3, "rate": pytest.approx(3 / 12)},
    ]


def test_confused_pairs_skips_zero_counts():
    assert confused_pairs(np.eye(3, dtype=int) * 4, LABELS, top=5) == []


def test_render_confusion_matrix_writes_png(tmp_path):
    path = tmp_path / "cm.png"
    render_confusion_matrix(np.array([[3, 1, 0], [0, 4, 0], [2, 0, 2]]), LABELS, path, "Prueba")
    image = cv2.imread(str(path))
    assert image is not None and image.shape[0] > 200 and image.shape[1] > 200


def make_set(root, labels, per_class=3):
    rng = np.random.default_rng(1)
    for i, label in enumerate(labels):
        folder = root / label
        folder.mkdir(parents=True)
        for j in range(per_class):
            pixels = rng.integers(0, 60, (40, 40, 3)) + i * 90
            Image.fromarray(pixels.astype(np.uint8)).save(folder / f"{j}.jpg")
    return root


def make_checkpoint(path, labels=LABELS):
    torch.manual_seed(0)
    model = build_model("mobilenet_v3_small", len(labels), pretrained=False)
    save_checkpoint(path, model, CheckpointMeta("mobilenet_v3_small", list(labels), 64, "test", {}))
    return path


def test_cli_writes_report_matrix_and_csv(tmp_path):
    checkpoint = make_checkpoint(tmp_path / "best.pt")
    data = make_set(tmp_path / "val", LABELS)
    out = tmp_path / "eval"

    main([str(checkpoint), str(data), "--out", str(out), "--workers", "0", "--batch-size", "4"])

    report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert report["images"] == 9
    assert 0.0 <= report["accuracy"] <= 1.0
    assert set(report["per_letter"]) == set(LABELS)
    assert report["checkpoint"].endswith("best.pt")
    assert (out / "confusion_matrix.png").exists()
    rows = (out / "per_letter.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "letter,precision,recall,f1,support"
    assert len(rows) == 1 + len(LABELS)


def test_measure_latency_is_positive_milliseconds_per_image():
    model = build_model("mobilenet_v3_small", 3, pretrained=False)
    latency = measure_latency(model, image_size=64, device=torch.device("cpu"), runs=3, warmup=1)
    assert 0 < latency < 10_000


def test_cli_reports_model_size_and_latency(tmp_path):
    # #23: la comparación de backbones necesita tamaño y latencia, no solo accuracy.
    checkpoint = make_checkpoint(tmp_path / "best.pt")
    data = make_set(tmp_path / "val", LABELS)
    out = tmp_path / "eval"

    main([str(checkpoint), str(data), "--out", str(out), "--workers", "0", "--latency-runs", "3"])

    report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert report["model"]["arch"] == "mobilenet_v3_small"
    assert report["model"]["params"] > 0
    assert report["model"]["checkpoint_mb"] == pytest.approx(
        checkpoint.stat().st_size / 1e6, rel=1e-3
    )
    assert report["model"]["latency_ms"] > 0
    assert report["model"]["latency_device"] == "cpu" or "cuda" in report["model"]["latency_device"]


def test_cli_can_skip_latency(tmp_path):
    checkpoint = make_checkpoint(tmp_path / "best.pt")
    data = make_set(tmp_path / "val", LABELS)
    main([str(checkpoint), str(data), "--out", str(tmp_path / "e"), "--workers", "0",
          "--latency-runs", "0"])  # fmt: skip
    report = json.loads((tmp_path / "e" / "metrics.json").read_text(encoding="utf-8"))
    assert report["model"]["latency_ms"] is None


def test_cli_prints_on_a_windows_console(tmp_path, monkeypatch):
    """La consola de Windows usa cp1252: el resumen no puede llevar caracteres fuera de ella."""
    import io
    import sys

    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", console)
    checkpoint = make_checkpoint(tmp_path / "best.pt")
    data = make_set(tmp_path / "val", LABELS)

    main([str(checkpoint), str(data), "--out", str(tmp_path / "eval"), "--workers", "0"])


def test_cli_accepts_subset_of_letters(tmp_path):
    checkpoint = make_checkpoint(tmp_path / "best.pt")
    data = make_set(tmp_path / "fotos", ["B"])
    out = tmp_path / "eval"

    main([str(checkpoint), str(data), "--out", str(out), "--workers", "0"])

    report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert report["images"] == 3
    assert report["per_letter"]["A"]["support"] == 0


def test_cli_rejects_letters_the_model_does_not_know(tmp_path):
    checkpoint = make_checkpoint(tmp_path / "best.pt")
    data = make_set(tmp_path / "fotos", ["A", "Z"])
    with pytest.raises(SystemExit, match="Z"):
        main([str(checkpoint), str(data), "--out", str(tmp_path / "eval"), "--workers", "0"])
