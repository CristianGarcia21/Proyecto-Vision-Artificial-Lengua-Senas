"""Imágenes con la caja de la mano y su máscara de referencia (SAM), para #4 y #25.

La caja sale de las etiquetas YOLO del dataset del detector (`training/prepare_detector.py`),
así que la comparación mide los segmentadores y no los errores del detector.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from lsc_vision.domain.models import BoundingBox, Image, SegmentationMask
from lsc_vision.domain.ports import HandSegmenter


def yolo_box(row: str, width: int, height: int) -> BoundingBox:
    """Caja en píxeles de una línea `clase cx cy w h`."""
    cx, cy, w, h = (float(v) for v in row.split()[1:5])
    x1, y1 = round((cx - w / 2) * width), round((cy - h / 2) * height)
    x2, y2 = round((cx + w / 2) * width), round((cy + h / 2) * height)
    x1, y1 = max(0, x1), max(0, y1)
    return BoundingBox(x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)).clip(width, height)


def hand_images(
    split_dir: Path, limit: int | None = None, seed: int = 42
) -> Iterator[tuple[str, Image, BoundingBox]]:
    """(nombre, imagen, caja de la primera mano) de `split_dir/{images,labels}`."""
    paths = sorted((split_dir / "images").glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No hay imágenes en {split_dir / 'images'}")
    random.Random(seed).shuffle(paths)
    count = 0
    for path in paths:
        label = split_dir / "labels" / f"{path.stem}.txt"
        rows = label.read_text(encoding="utf-8").split("\n") if label.exists() else []
        if not rows or not rows[0].strip():
            continue
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        yield path.stem, image, yolo_box(rows[0], width, height)
        count += 1
        if limit and count >= limit:
            return


def crop(array: np.ndarray, box: BoundingBox) -> np.ndarray:
    return array[box.y1 : box.y2, box.x1 : box.x2]


def reference_masks(
    split_dir: Path, segmenter: HandSegmenter, limit: int | None = None, seed: int = 42
) -> Iterator[tuple[str, Image, BoundingBox, SegmentationMask]]:
    for name, image, box in hand_images(split_dir, limit, seed):
        yield name, image, box, segmenter.segment(image, box)
