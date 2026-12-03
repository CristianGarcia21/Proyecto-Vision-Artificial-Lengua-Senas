import numpy as np

from lsc_vision.config import Settings
from lsc_vision.container import build_container
from lsc_vision.domain.ports import HandDetector
from lsc_vision.infrastructure.detection.center import CenterBoxDetector


def test_center_detector_satisfies_port():
    assert isinstance(CenterBoxDetector(), HandDetector)


def test_center_box_is_square_and_centered():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    [detection] = CenterBoxDetector(relative_size=0.5).detect(image)
    box = detection.box
    assert box.width == box.height == 240
    assert (box.x1 + box.x2) // 2 == 320
    assert (box.y1 + box.y2) // 2 == 240


def test_center_box_stays_inside_portrait_image():
    image = np.zeros((300, 100, 3), dtype=np.uint8)
    [detection] = CenterBoxDetector(relative_size=1.0).detect(image)
    assert detection.box.width == detection.box.height == 100
    assert detection.box.x1 == 0 and detection.box.x2 == 100


def test_container_registers_center_detector():
    container = build_container(Settings(_env_file=None, detector="center"))
    assert container.adapters["detector"] == "center"
