import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from training.classifier import (  # noqa: E402
    CheckpointMeta,
    EarlyStopping,
    build_model,
    build_transforms,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
)
from training.train_classifier import main  # noqa: E402


def test_build_model_replaces_head_and_freezes_backbone():
    model = build_model("mobilenet_v3_small", num_classes=5, pretrained=False)
    out = model.eval()(torch.zeros(2, 3, 64, 64))
    assert out.shape == (2, 5)
    trainable, total = count_parameters(model)
    head = model.classifier[3]
    assert trainable == sum(p.numel() for p in head.parameters())
    assert trainable < total


def test_build_model_can_train_everything():
    model = build_model("mobilenet_v3_small", 5, pretrained=False, freeze_backbone=False)
    trainable, total = count_parameters(model)
    assert trainable == total


def test_build_model_rejects_unknown_arch():
    with pytest.raises(ValueError, match="Opciones"):
        build_model("vgg-gigante", 5, pretrained=False)


def test_transforms_output_shape():
    img = Image.fromarray(np.zeros((120, 120, 3), dtype=np.uint8))
    for train in (True, False):
        assert build_transforms(train, 96)(img).shape == (3, 96, 96)


def test_early_stopping():
    stopper = EarlyStopping(patience=2)
    assert stopper.step(0.5) is True
    assert stopper.step(0.4) is False
    assert not stopper.should_stop
    assert stopper.step(0.45) is False
    assert stopper.should_stop
    assert stopper.best == 0.5


def test_checkpoint_roundtrip(tmp_path):
    model = build_model("mobilenet_v3_small", 3, pretrained=False).eval()
    meta = CheckpointMeta("mobilenet_v3_small", ["A", "B", "C"], 64, "test", {"val_acc": 0.9})
    save_checkpoint(tmp_path / "m.pt", model, meta)

    loaded, loaded_meta = load_checkpoint(tmp_path / "m.pt")
    x = torch.randn(1, 3, 64, 64)
    assert loaded_meta == meta
    assert torch.allclose(model(x), loaded(x), atol=1e-5)


def make_imagefolder(root, labels=("A", "B"), per_class=4):
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        for i, label in enumerate(labels):
            folder = root / split / label
            folder.mkdir(parents=True)
            for j in range(per_class):
                pixels = rng.integers(0, 60, (32, 32, 3)) + i * 150
                Image.fromarray(pixels.astype(np.uint8)).save(folder / f"{j}.jpg")
    return root


def test_training_cli_end_to_end(tmp_path):
    data = make_imagefolder(tmp_path / "data")
    summary = main(
        [
            "--data", str(data), "--arch", "mobilenet_v3_small", "--epochs", "2",
            "--batch-size", "4", "--image-size", "32", "--workers", "0",
            "--runs-dir", str(tmp_path / "runs"), "--run-name", "t", "--no-pretrained",
        ]
    )  # fmt: skip
    run = tmp_path / "runs" / "t"
    assert (run / "best.pt").exists()
    assert (run / "history.csv").exists()
    assert (run / "metrics.json").exists()
    assert summary["labels"] == ["A", "B"]
    assert 0.0 <= summary["best_val_acc"] <= 1.0
