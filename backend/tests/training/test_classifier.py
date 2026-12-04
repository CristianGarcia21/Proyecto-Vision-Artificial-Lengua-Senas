import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from torch import nn  # noqa: E402

from training.classifier import (  # noqa: E402
    CheckpointMeta,
    EarlyStopping,
    build_model,
    build_transforms,
    configure_trainable,
    count_parameters,
    freeze_inactive_batchnorm,
    load_checkpoint,
    mix_batch,
    parameter_groups,
    save_checkpoint,
    set_dropout,
)
from training.export_classifier import export  # noqa: E402
from training.train_classifier import main  # noqa: E402

ARCH = "mobilenet_v3_small"


def test_configure_trainable_levels():
    model = build_model(ARCH, 5, pretrained=False, freeze_backbone=False)
    counts = {}
    for blocks in (0, 2, 4, -1):
        configure_trainable(model, ARCH, blocks)
        counts[blocks] = count_parameters(model)[0]
    total = count_parameters(model)[1]
    assert counts[0] < counts[2] < counts[4] < counts[-1] == total
    assert counts[0] == sum(p.numel() for p in model.classifier[3].parameters())


def test_configure_trainable_unfreezes_the_last_blocks():
    model = build_model(ARCH, 5, pretrained=False)
    configure_trainable(model, ARCH, 2)
    flags = [any(p.requires_grad for p in block.parameters()) for block in model.features]
    assert flags[-2:] == [True, True]
    assert not any(flags[:-2])


def test_configure_trainable_rejects_too_many_blocks():
    with pytest.raises(ValueError):
        configure_trainable(build_model(ARCH, 5, pretrained=False), ARCH, 99)


def test_parameter_groups_use_lower_lr_for_backbone():
    model = build_model(ARCH, 5, pretrained=False)
    configure_trainable(model, ARCH, 2)
    groups = parameter_groups(model, ARCH, head_lr=1e-3, backbone_lr=1e-4)
    assert [g["lr"] for g in groups] == [1e-3, 1e-4]
    grouped = sum(p.numel() for g in groups for p in g["params"])
    assert grouped == count_parameters(model)[0]


def test_frozen_batchnorm_stays_in_eval_mode():
    model = build_model(ARCH, 5, pretrained=False)
    configure_trainable(model, ARCH, 1)
    model.train()
    freeze_inactive_batchnorm(model)
    norms = [m for m in model.features.modules() if isinstance(m, nn.BatchNorm2d)]
    last_block = list(model.features[-1].modules())
    assert all(not m.training for m in norms if m not in last_block)
    assert all(m.training for m in norms if m in last_block)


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


@pytest.mark.parametrize("arch", ["efficientnet_b0", "resnet18"])
def test_second_backbones_get_a_new_head_and_train_in_stages(arch):
    # #23: mismo protocolo que MobileNetV3 con otro backbone.
    model = build_model(arch, num_classes=5, pretrained=False)
    assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 5)
    trainable_head, total = count_parameters(model)
    assert 0 < trainable_head < total  # etapa 1: solo la capa final

    configure_trainable(model, arch, 2)
    trainable_stage2, _ = count_parameters(model)
    assert trainable_stage2 > trainable_head

    groups = parameter_groups(model, arch, head_lr=1e-3, backbone_lr=1e-4)
    assert [g["lr"] for g in groups] == [1e-3, 1e-4]


def test_build_model_rejects_unknown_arch():
    with pytest.raises(ValueError, match="Opciones"):
        build_model("vgg-gigante", 5, pretrained=False)


def test_transforms_output_shape():
    img = Image.fromarray(np.zeros((120, 120, 3), dtype=np.uint8))
    for train in (True, False):
        assert build_transforms(train, 96)(img).shape == (3, 96, 96)


def test_strong_transforms_output_shape_and_rejects_unknown():
    img = Image.fromarray(np.zeros((120, 120, 3), dtype=np.uint8))
    assert build_transforms(True, 96, "strong")(img).shape == (3, 96, 96)
    with pytest.raises(ValueError):
        build_transforms(True, 96, "extremo")


@pytest.mark.parametrize("mode", ["mixup", "cutmix", "both"])
def test_mix_batch_keeps_shapes_and_valid_lambda(mode):
    images = torch.rand(8, 3, 32, 32)
    targets = torch.arange(8)
    mixed, ya, yb, lam = mix_batch(images, targets, mode, torch.Generator().manual_seed(0))
    assert mixed.shape == images.shape
    assert torch.equal(ya, targets)
    assert sorted(yb.tolist()) == list(range(8))  # permutación de las etiquetas
    assert 0.0 <= lam <= 1.0


def test_mix_batch_none_is_identity():
    images, targets = torch.rand(4, 3, 8, 8), torch.arange(4)
    mixed, ya, yb, lam = mix_batch(images, targets, "none")
    assert mixed is images and lam == 1.0 and torch.equal(ya, yb)


def test_set_dropout():
    model = build_model(ARCH, 5, pretrained=False)
    set_dropout(model, 0.5)
    assert all(m.p == 0.5 for m in model.modules() if isinstance(m, nn.Dropout))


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

    # Etapa 2 partiendo del checkpoint anterior, y exportación para la API.
    stage2 = main(
        [
            "--data", str(data), "--arch", "mobilenet_v3_small", "--epochs", "1",
            "--batch-size", "4", "--image-size", "32", "--workers", "0",
            "--runs-dir", str(tmp_path / "runs"), "--run-name", "t2",
            "--init-from", str(run / "best.pt"), "--trainable-blocks", "2",
            "--augment", "strong", "--mix", "both", "--dropout", "0.4",
        ]
    )  # fmt: skip
    assert stage2["stage"] == "etapa2-finetuning-2-bloques"
    assert stage2["trainable_params"] > summary["trainable_params"]

    target = export(tmp_path / "runs" / "t2" / "best.pt", tmp_path / "models")
    assert target.name == "letter_classifier.pt"
    assert (tmp_path / "models" / "labels.json").exists()


def test_training_adds_extra_data_with_a_subset_of_letters(tmp_path):
    data = make_imagefolder(tmp_path / "data", labels=("A", "B", "C"))
    extra = make_imagefolder(tmp_path / "extra", labels=("C",), per_class=3)
    summary = main(
        [
            "--data", str(data), "--extra-data", str(extra), "--arch", ARCH, "--epochs", "1",
            "--batch-size", "4", "--image-size", "32", "--workers", "0",
            "--runs-dir", str(tmp_path / "runs"), "--run-name", "x", "--no-pretrained",
        ]
    )  # fmt: skip
    assert summary["labels"] == ["A", "B", "C"]
    assert summary["train_images"] == 3 * 4 + 3
    assert summary["val_images"] == 3 * 4 + 3


def test_training_rejects_extra_data_with_unknown_letters(tmp_path):
    data = make_imagefolder(tmp_path / "data")
    extra = make_imagefolder(tmp_path / "extra", labels=("Z",))
    with pytest.raises(ValueError, match="Z"):
        main(
            [
                "--data", str(data), "--extra-data", str(extra), "--arch", ARCH,
                "--epochs", "1", "--workers", "0", "--image-size", "32",
                "--runs-dir", str(tmp_path / "runs"), "--no-pretrained",
            ]
        )  # fmt: skip


def test_stage2_rejects_checkpoint_with_other_labels(tmp_path):
    data = make_imagefolder(tmp_path / "data")
    model = build_model(ARCH, 3, pretrained=False)
    meta = CheckpointMeta(ARCH, ["X", "Y", "Z"], 32, "test", {})
    save_checkpoint(tmp_path / "otro.pt", model, meta)
    with pytest.raises(ValueError, match="no coinciden"):
        main(
            [
                "--data", str(data), "--arch", ARCH, "--epochs", "1", "--workers", "0",
                "--image-size", "32", "--runs-dir", str(tmp_path / "runs"),
                "--init-from", str(tmp_path / "otro.pt"), "--trainable-blocks", "1",
            ]
        )  # fmt: skip
