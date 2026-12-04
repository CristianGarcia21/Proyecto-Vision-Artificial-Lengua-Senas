import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import numpy as np  # noqa: E402

from lsc_vision.config import Settings  # noqa: E402
from lsc_vision.container import build_container  # noqa: E402
from lsc_vision.domain.ports import LetterClassifier  # noqa: E402
from lsc_vision.infrastructure.classification.mobilenet import (  # noqa: E402
    MobileNetLetterClassifier,
)

LABELS = ["A", "B", "C", "D"]


@pytest.fixture
def classifier() -> MobileNetLetterClassifier:
    torch.manual_seed(0)
    return MobileNetLetterClassifier(labels=LABELS, arch="mobilenet_v3_small", device="cpu")


def test_satisfies_port(classifier):
    assert isinstance(classifier, LetterClassifier)


def test_random_weights_give_valid_prediction(classifier):
    crop = np.random.default_rng(0).integers(0, 255, (150, 110, 3), dtype=np.uint8)
    prediction = classifier.classify(crop)

    assert prediction.letter in LABELS
    assert 0.0 <= prediction.confidence <= 1.0
    assert len(prediction.top_k) == 3
    assert prediction.top_k[0] == (prediction.letter, prediction.confidence)
    scores = [score for _, score in prediction.top_k]
    assert scores == sorted(scores, reverse=True)
    assert all(letter in LABELS for letter, _ in prediction.top_k)


def test_top_k_is_capped_by_number_of_labels():
    classifier = MobileNetLetterClassifier(
        labels=["A", "B"], arch="mobilenet_v3_small", device="cpu", top_k=5
    )
    prediction = classifier.classify(np.zeros((64, 64, 3), dtype=np.uint8))
    assert len(prediction.top_k) == 2
    assert sum(score for _, score in prediction.top_k) == pytest.approx(1.0, abs=1e-4)


def test_preprocess_matches_training_transform(classifier):
    """Mismo tensor que `build_transforms(train=False)` del entrenamiento, partiendo de BGR."""
    from PIL import Image

    from training.classifier import build_transforms

    rng = np.random.default_rng(1)
    bgr = rng.integers(0, 255, (90, 70, 3), dtype=np.uint8)
    expected = build_transforms(train=False, image_size=224)(Image.fromarray(bgr[:, :, ::-1]))
    assert torch.allclose(classifier.preprocess(bgr), expected)


@pytest.mark.parametrize("arch", ["efficientnet_b0", "resnet18"])
def test_loads_checkpoint_of_second_backbones(tmp_path, arch):
    # #23: si gana otro backbone, la API debe poder cargarlo.
    from training.classifier import CheckpointMeta, build_model, save_checkpoint

    model = build_model(arch, len(LABELS), pretrained=False)
    save_checkpoint(
        tmp_path / "letter_classifier.pt", model, CheckpointMeta(arch, LABELS, 224, "t", {})
    )
    (tmp_path / "labels.json").write_text(json.dumps({"labels": LABELS}), encoding="utf-8")

    loaded = MobileNetLetterClassifier.from_models_dir(tmp_path, device="cpu")
    assert loaded.classify(np.full((80, 80, 3), 128, dtype=np.uint8)).letter in LABELS


def test_loads_exported_checkpoint(tmp_path):
    from training.classifier import CheckpointMeta, build_model, save_checkpoint

    torch.manual_seed(0)
    model = build_model("mobilenet_v3_small", len(LABELS), pretrained=False)
    meta = CheckpointMeta("mobilenet_v3_small", LABELS, 224, "test", {})
    save_checkpoint(tmp_path / "letter_classifier.pt", model, meta)
    (tmp_path / "labels.json").write_text(json.dumps({"labels": LABELS}), encoding="utf-8")

    loaded = MobileNetLetterClassifier.from_models_dir(tmp_path, device="cpu")
    crop = np.full((80, 80, 3), 128, dtype=np.uint8)
    with torch.no_grad():
        expected = model.eval()(loaded.preprocess(crop).unsqueeze(0)).softmax(1)[0]
    prediction = loaded.classify(crop)
    assert prediction.letter == LABELS[int(expected.argmax())]
    assert prediction.confidence == pytest.approx(float(expected.max()), abs=1e-5)


def test_device_setting_forces_where_the_model_runs(tmp_path):
    # LSC_DEVICE=cpu: medir en CPU aunque haya GPU (#12) o correr en Docker sin GPU (#14).
    from lsc_vision.container import CLASSIFIERS
    from training.classifier import CheckpointMeta, build_model, save_checkpoint

    model = build_model("mobilenet_v3_small", len(LABELS), pretrained=False)
    meta = CheckpointMeta("mobilenet_v3_small", LABELS, 224, "t", {})
    save_checkpoint(tmp_path / "letter_classifier.pt", model, meta)
    (tmp_path / "labels.json").write_text(json.dumps({"labels": LABELS}), encoding="utf-8")

    settings = Settings(_env_file=None, classifier="mobilenet", models_dir=tmp_path, device="cpu")
    assert CLASSIFIERS["mobilenet"](settings).device == torch.device("cpu")


def test_empty_device_chooses_automatically():
    # `LSC_DEVICE=` vacío (como en .env.example) no debe romper: elige GPU o CPU solo.
    classifier = MobileNetLetterClassifier(labels=LABELS, arch="mobilenet_v3_small", device="")
    assert classifier.device.type in {"cpu", "cuda"}


def test_container_builds_mobilenet_from_models_dir(tmp_path):
    from training.classifier import CheckpointMeta, build_model, save_checkpoint

    model = build_model("mobilenet_v3_small", len(LABELS), pretrained=False)
    save_checkpoint(
        tmp_path / "letter_classifier.pt",
        model,
        CheckpointMeta("mobilenet_v3_small", LABELS, 224, "test", {}),
    )
    (tmp_path / "labels.json").write_text(json.dumps({"labels": LABELS}), encoding="utf-8")

    settings = Settings(_env_file=None, classifier="mobilenet", models_dir=tmp_path)
    container = build_container(settings)
    assert container.adapters["classifier"] == "mobilenet"
