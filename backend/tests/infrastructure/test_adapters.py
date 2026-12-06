import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest

from lsc_vision.config import Settings
from lsc_vision.container import build_container
from lsc_vision.domain.models import BoundingBox
from lsc_vision.domain.ports import HandDetector, HandSegmenter, LetterClassifier, SceneSegmenter
from lsc_vision.infrastructure.async_inference import AsyncInferenceRunner, LatestOnlyQueue
from lsc_vision.infrastructure.fakes import (
    FakeHandDetector,
    FakeHandSegmenter,
    FakeLetterClassifier,
    FakeSceneSegmenter,
)
from lsc_vision.infrastructure.segmentation.hsv import HsvSkinSegmenter


def test_fakes_satisfy_ports():
    assert isinstance(FakeHandDetector(), HandDetector)
    assert isinstance(FakeLetterClassifier(), LetterClassifier)
    assert isinstance(HsvSkinSegmenter(), HandSegmenter)
    assert isinstance(FakeSceneSegmenter(), SceneSegmenter)
    assert isinstance(FakeHandSegmenter(), HandSegmenter)


def test_fake_hand_segmenter_fills_an_ellipse_inside_the_box(image):
    # Segundo método para el laboratorio (#13) mientras llegan K-means y SAM.
    mask = FakeHandSegmenter().segment(image, BoundingBox(20, 10, 100, 110))
    assert mask.method == "fake"
    assert mask.data[60, 60]  # centro de la caja
    assert not mask.data[10, 20]  # esquina de la caja: fuera de la elipse
    assert not mask.data[:, 100:].any()


def test_fake_hand_segmenter_without_box_uses_the_center(image):
    mask = FakeHandSegmenter().segment(image)
    height, width = image.shape[:2]
    assert mask.data[height // 2, width // 2]
    assert not mask.data[0, 0]


def test_hsv_finds_skin_patch(image):
    mask = HsvSkinSegmenter().segment(image)
    assert mask.data[60, 80]  # centro del parche
    assert not mask.data[5, 5]  # fondo negro


def test_hsv_respects_box(image):
    mask = HsvSkinSegmenter().segment(image, BoundingBox(0, 0, 70, 120))
    assert not mask.data[:, 70:].any()


async def test_latest_only_queue_drops_old_items():
    queue: LatestOnlyQueue[int] = LatestOnlyQueue()
    for i in range(3):
        queue.put_latest(i)
    assert await queue.get() == 2
    assert queue.dropped == 2


async def test_runner_executes_off_event_loop():
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = await AsyncInferenceRunner(executor).run(sum, [1, 2, 3])
    assert result == 6
    assert asyncio.get_running_loop().is_running()


def test_container_rejects_unknown_adapter():
    with pytest.raises(ValueError, match="Opciones"):
        build_container(Settings(_env_file=None, detector="no-existe"))


def test_live_detection_defaults():
    # Valores medidos con las fotos propias (#59).
    settings = Settings(_env_file=None)
    assert settings.detector_confidence == 0.1
    assert settings.max_hands == 1
    assert settings.crop_margin == 0.2
    assert settings.hold_frames == 3


def test_yolo_factory_uses_the_detector_settings(monkeypatch):
    from lsc_vision.container import DETECTORS
    from lsc_vision.infrastructure.detection.yolo import YoloHandDetector

    received = {}

    def fake_from_models_dir(models_dir, **kwargs):
        received.update(kwargs)
        return "yolo"

    monkeypatch.setattr(YoloHandDetector, "from_models_dir", staticmethod(fake_from_models_dir))
    settings = Settings(_env_file=None, detector_confidence=0.07, max_hands=2, min_confidence=0.5)
    DETECTORS["yolo"](settings)

    assert received["confidence"] == 0.07
    assert received["max_hands"] == 2
