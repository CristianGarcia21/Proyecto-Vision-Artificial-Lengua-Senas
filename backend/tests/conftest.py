from __future__ import annotations

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from lsc_vision.api.app import create_app
from lsc_vision.config import Settings


@pytest.fixture
def image() -> np.ndarray:
    """Imagen sintética 120x160 con un parche color piel en el centro."""
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[40:80, 60:100] = (120, 160, 220)  # BGR, tono piel
    return img


@pytest.fixture
def jpeg_bytes(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


@pytest.fixture
def client() -> TestClient:
    settings = Settings(_env_file=None)
    with TestClient(create_app(settings)) as test_client:
        yield test_client
