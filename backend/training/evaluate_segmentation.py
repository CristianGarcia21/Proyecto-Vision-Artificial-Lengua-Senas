"""IoU de HSV y K-means contra SAM sobre imágenes con la mano (#25, #6).

Uso (desde `backend/`):

    python -m training.evaluate_segmentation data/roboflow_lsc/valid --device cuda

Escribe en `runs/segmentacion/<nombre>/`: `per_image.csv`, `summary.csv` y `summary.md` (IoU
medio y desviación por método), `buenos.jpg` y `malos.jpg` (galerías: original, SAM y cada
método; arriba de cada máscara su IoU).

SAM es la referencia, no una verdad anotada a mano: donde SAM se equivoque, el IoU también.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from lsc_vision.domain.models import BoundingBox, Image, SegmentationMask
from lsc_vision.domain.ports import HandSegmenter
from training.segmentation_data import crop, reference_masks

TILE = 224


def evaluate(
    split_dir: Path,
    reference: HandSegmenter,
    methods: Sequence[HandSegmenter],
    limit: int | None = None,
    seed: int = 42,
) -> list[dict]:
    """Una fila por imagen: IoU y recortes de cada método (para la galería)."""
    rows = []
    for name, image, box, truth in reference_masks(split_dir, reference, limit, seed):
        row: dict = {"imagen": name, "iou": {}, "tiles": [_tile(crop(image, box), "original")]}
        row["tiles"].append(_mask_tile(truth, box, reference.name))
        for method in methods:
            mask = method.segment(image, box)
            row["iou"][method.name] = mask.iou(truth)
            row["tiles"].append(
                _mask_tile(mask, box, f"{method.name} {row['iou'][method.name]:.2f}")
            )
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for method in rows[0]["iou"]:
        values = np.array([row["iou"][method] for row in rows])
        summary.append(
            {
                "metodo": method,
                "imagenes": len(values),
                "iou_medio": round(float(values.mean()), 3),
                "desviacion": round(float(values.std()), 3),
                "mediana": round(float(np.median(values)), 3),
            }
        )
    return sorted(summary, key=lambda s: s["iou_medio"], reverse=True)


def gallery(rows: list[dict], count: int, best: bool) -> Image:
    """Las `count` imágenes con mayor (o menor) IoU promedio entre métodos."""
    ordered = sorted(rows, key=lambda r: np.mean(list(r["iou"].values())), reverse=best)
    return np.vstack([np.hstack(row["tiles"]) for row in ordered[:count]])


def _tile(picture: Image, title: str) -> Image:
    height, width = picture.shape[:2]
    scale = TILE / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cv2.resize(picture, size)
    tile = np.full((TILE, TILE, 3), 40, dtype=np.uint8)
    tile[: resized.shape[0], : resized.shape[1]] = resized
    for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(tile, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, thickness)
    return tile


def _mask_tile(mask: SegmentationMask, box: BoundingBox, title: str) -> Image:
    gray = crop(mask.data, box).astype(np.uint8) * 255
    return _tile(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), title)


def write_report(rows: list[dict], out: Path, examples: int = 6) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)
    with (out / "per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["imagen", *rows[0]["iou"]])
        for row in rows:
            writer.writerow([row["imagen"], *(f"{v:.4f}" for v in row["iou"].values())])
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    table = [
        "| Método | Imágenes | IoU medio | Desviación | Mediana |",
        "|---|---:|---:|---:|---:|",
    ]
    table += [
        f"| `{s['metodo']}` | {s['imagenes']} | {s['iou_medio']:.3f} | {s['desviacion']:.3f} "
        f"| {s['mediana']:.3f} |"
        for s in summary
    ]
    (out / "summary.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    cv2.imwrite(str(out / "buenos.jpg"), gallery(rows, examples, best=True))
    cv2.imwrite(str(out / "malos.jpg"), gallery(rows, examples, best=False))
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="IoU de HSV y K-means contra SAM")
    p.add_argument("split_dir", type=Path, help="Carpeta con images/ y labels/ (YOLO)")
    p.add_argument("--methods", nargs="+", default=["hsv", "kmeans", "kmeans_gray"])
    p.add_argument("--reference", default="sam")
    p.add_argument("--limit", type=int, default=None, help="Cuántas imágenes (todas si no)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, help="cpu, cuda o mps")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    from lsc_vision.config import Settings
    from lsc_vision.container import HAND_SEGMENTERS

    settings = Settings(models_dir=args.models_dir, device=args.device)
    reference = HAND_SEGMENTERS[args.reference](settings)
    methods = [HAND_SEGMENTERS[name](settings) for name in args.methods]
    rows = evaluate(args.split_dir, reference, methods, args.limit, args.seed)
    out = args.out or Path("runs/segmentacion") / args.split_dir.name
    write_report(rows, out)
    print((out / "summary.md").read_text(encoding="utf-8"))
    print(f"Resultados en {out}")


if __name__ == "__main__":
    main()
