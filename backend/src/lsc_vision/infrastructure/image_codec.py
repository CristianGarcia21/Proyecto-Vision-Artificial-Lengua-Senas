"""Conversión entre bytes (JPEG/PNG) y arreglos de OpenCV."""

from __future__ import annotations

import base64

import cv2
import numpy as np

from lsc_vision.domain.models import Image


class InvalidImageError(ValueError):
    pass


def decode_image(data: bytes) -> Image:
    """Decodifica bytes JPEG/PNG a una imagen BGR."""
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidImageError("No se pudo decodificar la imagen")
    return image


def mask_to_png_base64(mask: np.ndarray) -> str:
    """Codifica una máscara bool como PNG en base64 (blanco = activo)."""
    ok, encoded = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    if not ok:
        raise ValueError("No se pudo codificar la máscara")
    return base64.b64encode(encoded.tobytes()).decode("ascii")
