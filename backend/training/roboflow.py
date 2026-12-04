"""Prepara un dataset de Roboflow (export YOLO) como recortes de mano por letra (#43).

Roboflow trae fotos completas con una caja (o un polígono) por mano. El clasificador espera la
mano recortada, como en LSC70, así que cada etiqueta se recorta en un cuadrado de `scale` × el
lado mayor de la caja, centrado en la mano. Solo se guardan las 21 letras estáticas.

Uso (desde `backend/`), con el export descargado en `data/roboflow/alejo_v1`:

    python -m training.roboflow data/roboflow/alejo_v1 data/roboflow_alejo

Con `--exclude F Q T X` se omiten letras que ese dataset hace con otra forma (#45).

Salida en formato ImageFolder: `<salida>/{train,val,test}/<LETRA>/*.jpg`. Si Roboflow dejó la
misma foto original en train y en valid/test, la copia de valid/test se descarta (fuga de datos).
Los datos no se suben al repo.
"""

from __future__ import annotations

import argparse
import ast
import re
from collections import defaultdict
from pathlib import Path

import cv2

from training.lsc70 import STATIC_LETTERS

SPLITS = {"train": "train", "valid": "val", "test": "test"}  # nombre en Roboflow → nuestro
_RF_SUFFIX = re.compile(r"\.rf\.[0-9a-f]+$")


def label_names(data_yaml: Path) -> list[str]:
    """Nombres de clase de `data.yaml` (línea `names: [...]`), en mayúscula."""
    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        if line.startswith("names:"):
            return [str(n).upper() for n in ast.literal_eval(line.split(":", 1)[1].strip())]
    raise ValueError(f"{data_yaml} no tiene la lista 'names'")


def crop_box(values: list[float], width: int, height: int, scale: float) -> tuple[int, int, int]:
    """Cuadrado (x1, y1, lado) alrededor de una caja YOLO (cx cy w h) o de un polígono."""
    if len(values) == 4:
        cx, cy = values[0] * width, values[1] * height
        bw, bh = values[2] * width, values[3] * height
    else:
        xs = [x * width for x in values[0::2]]
        ys = [y * height for y in values[1::2]]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        bw, bh = max(xs) - min(xs), max(ys) - min(ys)
    side = round(scale * max(bw, bh))
    return round(cx - side / 2), round(cy - side / 2), side


def original_name(stem: str) -> str:
    """`foto_jpg.rf.<hash>` → `foto_jpg`: Roboflow agrega un hash por cada copia."""
    return _RF_SUFFIX.sub("", stem)


def prepare(
    src: Path, out: Path, scale: float = 1.25, exclude: set[str] | frozenset[str] = frozenset()
) -> dict[str, dict[str, int]]:
    """Recorta todas las manos del export; devuelve cuántos recortes hay por split y letra.

    `exclude`: letras que no se guardan, p. ej. las que el dataset hace con otra forma (#45).
    """
    keep = set(STATIC_LETTERS) - {letter.upper() for letter in exclude}
    data_yaml = src / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"No hay export de Roboflow en {src}")
    names = label_names(data_yaml)
    in_train: set[str] = set()
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for rf_split, split in SPLITS.items():  # train primero, para detectar copias
        for image_path in sorted((src / rf_split / "images").glob("*.jpg")):
            original = original_name(image_path.stem)
            if split == "train":
                in_train.add(original)
            elif original in in_train:
                continue
            labels = src / rf_split / "labels" / f"{image_path.stem}.txt"
            rows = labels.read_text(encoding="utf-8").split("\n") if labels.exists() else []
            image = None
            for k, row in enumerate(r.split() for r in rows if r.strip()):
                letter = names[int(row[0])]
                if letter not in keep:
                    continue
                if image is None:
                    image = cv2.imread(str(image_path))
                height, width = image.shape[:2]
                x1, y1, side = crop_box([float(v) for v in row[1:]], width, height, scale)
                # Bordes replicados: la mano puede estar pegada al borde de la foto.
                padded = cv2.copyMakeBorder(image, side, side, side, side, cv2.BORDER_REPLICATE)
                crop = padded[y1 + side : y1 + 2 * side, x1 + side : x1 + 2 * side]
                folder = out / split / letter
                folder.mkdir(parents=True, exist_ok=True)
                # El nombre completo (con el hash de Roboflow) evita que una copia pise a otra.
                cv2.imwrite(str(folder / f"{image_path.stem}_{k}.jpg"), crop)
                counts[split][letter] += 1

    return {split: dict(letters) for split, letters in counts.items()}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Recorta la mano de un export YOLO de Roboflow")
    p.add_argument("src", type=Path, help="Carpeta del export (con data.yaml)")
    p.add_argument("out", type=Path, help="Carpeta de salida (formato ImageFolder)")
    p.add_argument("--scale", type=float, default=1.25, help="Lado del recorte / lado de la caja")
    p.add_argument("--exclude", nargs="*", default=[], help="Letras que no se usan")
    args = p.parse_args(argv)
    counts = prepare(args.src, args.out, args.scale, set(args.exclude))
    for split, letters in counts.items():
        detail = " ".join(f"{k}={v}" for k, v in sorted(letters.items()))
        print(f"{split}: {sum(letters.values())} recortes | {detail}")


if __name__ == "__main__":
    main()
