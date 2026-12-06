"""Compara YOLO-seg y Mask2Former sobre las mismas imágenes: tiempo y resultado (#7, #27).

Uso (desde `backend/`):

    python -m training.benchmark_scene foto1.jpg foto2.jpg --devices cpu cuda

Escribe en `runs/escena/`: `times.csv` (tiempo medio por imagen y por dispositivo) y una
imagen por método y foto con los segmentos coloreados.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from lsc_vision.domain.models import Image, SceneSegment
from lsc_vision.domain.ports import SceneSegmenter


def paint(image: Image, segments: list[SceneSegment], seed: int = 0) -> Image:
    """Colorea cada segmento sobre la imagen y escribe su etiqueta."""
    colors = np.random.default_rng(seed).integers(40, 255, (max(len(segments), 1), 3))
    out = image.copy()
    for segment, color in zip(segments, colors, strict=False):
        mask = segment.mask.data
        out[mask] = (0.45 * out[mask] + 0.55 * color).astype(np.uint8)
    for segment in segments:
        ys, xs = np.nonzero(segment.mask.data)
        suffix = f" {segment.instance_id}" if segment.instance_id else ""
        origin = (int(np.median(xs)), int(np.median(ys)))
        for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(
                out, segment.label + suffix, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness
            )
    return out


def time_segmenter(segmenter: SceneSegmenter, images: list[Image], repeats: int) -> float:
    """Milisegundos medios por imagen, sin contar la primera pasada (calentamiento)."""
    segmenter.segment(images[0])
    start = time.perf_counter()
    for _ in range(repeats):
        for image in images:
            segmenter.segment(image)
    return (time.perf_counter() - start) * 1000 / (repeats * len(images))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Compara los segmentadores de escena")
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--devices", nargs="+", default=["cpu"], help="cpu, cuda o mps")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=Path("runs/escena"))
    args = p.parse_args(argv)

    from lsc_vision.config import Settings
    from lsc_vision.container import SCENE_SEGMENTERS

    images = [cv2.imread(str(path)) for path in args.images]
    if any(image is None for image in images):
        raise FileNotFoundError("No se pudo leer alguna imagen")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for method in ("yolo-seg", "mask2former"):
        for device in args.devices:
            settings = Settings(models_dir=args.models_dir, device=device)
            segmenter = SCENE_SEGMENTERS[method](settings)
            ms = time_segmenter(segmenter, images, args.repeats)
            rows.append({"metodo": method, "dispositivo": device, "ms_por_imagen": round(ms, 1)})
            print(f"{method:12s} {device:5s} {ms:8.1f} ms")
        for path, image in zip(args.images, images, strict=True):
            segments = segmenter.segment(image)
            cv2.imwrite(str(args.out / f"{path.stem}_{method}.jpg"), paint(image, segments))
            print(f"  {path.name}: " + ", ".join(s.label for s in segments))

    with (args.out / "times.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
