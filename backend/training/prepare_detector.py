"""Prepara el dataset del detector: todas las clases de un export YOLO pasan a `mano` (#1).

Uso (desde `backend/`):

    python -m training.prepare_detector data/roboflow/alejo_v1 data/roboflow_lsc

Cada etiqueta (caja o polígono) queda como una caja de la clase 0. Si la misma foto original
está en train y en valid/test, la copia de valid/test se descarta (fuga de datos). Las fotos sin
ninguna mano etiquetada se conservan como fondo.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from training.roboflow import SPLITS, original_name

CLASS_NAME = "mano"


def to_box(values: list[float]) -> tuple[float, float, float, float]:
    """Caja YOLO (cx, cy, w, h) normalizada a partir de una caja o de un polígono."""
    if len(values) == 4:
        cx, cy, w, h = values
        return cx, cy, w, h
    xs, ys = values[0::2], values[1::2]
    return (
        (min(xs) + max(xs)) / 2,
        (min(ys) + max(ys)) / 2,
        max(xs) - min(xs),
        max(ys) - min(ys),
    )


def prepare(src: Path, out: Path) -> dict[str, dict[str, int]]:
    """Copia imágenes y reescribe etiquetas; devuelve imágenes y manos por partición."""
    if not (src / "data.yaml").exists():
        raise FileNotFoundError(f"No hay export de Roboflow en {src}")
    in_train: set[str] = set()
    summary: dict[str, dict[str, int]] = {}
    for split in SPLITS:  # train primero, para detectar copias
        images_dir, labels_dir = out / split / "images", out / split / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        counts = {"imagenes": 0, "manos": 0, "descartadas": 0}
        for image in sorted((src / split / "images").glob("*.jpg")):
            original = original_name(image.stem)
            if split == "train":
                in_train.add(original)
            elif original in in_train:
                counts["descartadas"] += 1
                continue
            label = src / split / "labels" / f"{image.stem}.txt"
            text = label.read_text(encoding="utf-8") if label.exists() else ""
            rows = [line.split() for line in text.splitlines() if line.strip()]
            boxes = [to_box([float(v) for v in row[1:]]) for row in rows]
            lines = ["0 " + " ".join(f"{v:.6f}" for v in box) for box in boxes]
            (labels_dir / f"{image.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            shutil.copyfile(image, images_dir / image.name)
            counts["imagenes"] += 1
            counts["manos"] += len(boxes)
        summary[split] = counts
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: train/images\nval: valid/images\n"
        f"test: test/images\nnc: 1\nnames: ['{CLASS_NAME}']\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Re-mapea un export YOLO a la clase única 'mano'")
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args(argv)
    for split, counts in prepare(args.src, args.out).items():
        print(f"{split}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
