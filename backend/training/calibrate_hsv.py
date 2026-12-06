"""Calibra el rango HSV de piel (#4).

Automático: busca, un límite a la vez, el rango con mayor IoU medio contra las máscaras de SAM.

    python -m training.calibrate_hsv data/roboflow_lsc/train --limit 200

A mano, con deslizadores sobre una imagen (necesita una ventana; `q` para salir):

    python -m training.calibrate_hsv --trackbars foto.jpg
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from lsc_vision.infrastructure.segmentation.hsv import (
    DEFAULT_LOWER,
    DEFAULT_UPPER,
    HsvSkinSegmenter,
)
from training.segmentation_data import crop, reference_masks

Bounds = tuple[int, ...]  # (h_min, s_min, v_min, h_max, s_max, v_max)
NAMES = ("H min", "S min", "V min", "H max", "S max", "V max")
CANDIDATES = (
    (0, 2, 4, 6, 165, 170, 175),
    (0, 10, 20, 30, 40, 50, 60, 75),
    (0, 20, 40, 60, 80, 100, 120),
    (10, 13, 16, 19, 22, 25, 30, 35),
    (150, 180, 200, 220, 240, 255),
    (220, 240, 255),
)


def make_segmenter(bounds: Bounds) -> HsvSkinSegmenter:
    return HsvSkinSegmenter(lower=bounds[:3], upper=bounds[3:])


def mean_iou(bounds: Bounds, samples: list) -> float:
    segmenter = make_segmenter(bounds)
    return float(np.mean([segmenter.segment(image).iou(truth) for image, truth in samples]))


def coordinate_search(
    start: Bounds, score: Callable[[Bounds], float], candidates=CANDIDATES, rounds: int = 4
) -> tuple[Bounds, float]:
    """Mejora un límite a la vez hasta que una vuelta completa no cambia nada."""
    best, best_score = tuple(start), score(tuple(start))
    for _ in range(rounds):
        previous = best
        for index, values in enumerate(candidates):
            for value in values:
                trial = (*best[:index], value, *best[index + 1 :])
                trial_score = score(trial)
                if trial_score > best_score:
                    best, best_score = trial, trial_score
        if best == previous:
            break
    return best, best_score


def trackbars(path: Path) -> None:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"No se pudo leer {path}")
    window = "calibrar HSV (q = salir)"
    cv2.namedWindow(window)
    for index, (name, value) in enumerate(
        zip(NAMES, (*DEFAULT_LOWER, *DEFAULT_UPPER), strict=True)
    ):
        cv2.createTrackbar(name, window, value, 179 if index % 3 == 0 else 255, lambda _: None)
    while cv2.waitKey(30) & 0xFF != ord("q"):
        bounds = tuple(cv2.getTrackbarPos(name, window) for name in NAMES)
        mask = make_segmenter(bounds).segment(image).data
        cv2.imshow(window, np.hstack((image, np.where(mask[..., None], image, 0))))
    cv2.destroyAllWindows()
    print(f"LSC_HSV_LOWER={list(bounds[:3])}\nLSC_HSV_UPPER={list(bounds[3:])}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Calibra el rango HSV de piel")
    p.add_argument("path", type=Path, help="Carpeta con images/ y labels/, o una foto")
    p.add_argument("--trackbars", action="store_true")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--device", default=None)
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    args = p.parse_args(argv)
    if args.trackbars:
        trackbars(args.path)
        return

    from lsc_vision.config import Settings
    from lsc_vision.container import HAND_SEGMENTERS

    sam = HAND_SEGMENTERS["sam"](Settings(models_dir=args.models_dir, device=args.device))
    # Solo el recorte de la mano, que es donde se mide la máscara.
    samples = [
        (crop(image, box), type(truth)(crop(truth.data, box), truth.method))
        for _, image, box, truth in reference_masks(args.path, sam, args.limit)
    ]
    start = (*DEFAULT_LOWER, *DEFAULT_UPPER)
    best, best_score = coordinate_search(start, lambda b: mean_iou(b, samples))
    print(f"Imágenes: {len(samples)}")
    print(f"Inicial  {start}: IoU medio {mean_iou(start, samples):.3f}")
    print(f"Mejor    {best}: IoU medio {best_score:.3f}")
    print(f"LSC_HSV_LOWER={list(best[:3])}\nLSC_HSV_UPPER={list(best[3:])}")


if __name__ == "__main__":
    main()
