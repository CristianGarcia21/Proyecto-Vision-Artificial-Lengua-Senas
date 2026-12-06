"""Prepara las fotos propias de una persona para entrenar el clasificador y el detector (#59).

Uso (desde `backend/`), con el detector actual en `models/hand_detector.pt`:

    python -m training.prepare_propias data/propias/cristian

Por cada letra, el último 20 % de las fotos (las más recientes) va a validación y el resto a
entrenamiento. El detector busca la mano en cada foto, igual que la app en vivo:

- **Clasificador** (`data/propias_split/<train|val>/<letra>/`): recorte cuadrado con margen
  alrededor de la caja (el mismo que recibe en vivo). Sin mano, se usa la foto entera.
- **Detector** (`data/propias_detector/<train|val>/{images,labels}/`): la foto con la caja como
  etiqueta YOLO de la clase `mano`, solo si la confianza llega a `--label-confidence` (0,15).
  Las fotos sin mano van a `sin_mano.txt`, las de caja poco segura a `dudosas.txt`, y en
  `revision/` queda cada foto con su caja dibujada.
- `data/detector_mix.yaml` suma estas fotos al dataset de Roboflow para `train_detector`.

Las fotos de la persona que se use aquí ya no sirven para evaluar: la evaluación final (#15)
debe hacerse con otras personas.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Protocol

import cv2

from lsc_vision.domain.models import HandDetection, Image

LETTERS = frozenset("ABCDEFIKLMNOPQRTUVWXY")
SPLITS = ("train", "val")


class Detector(Protocol):
    def detect(self, image: Image) -> list[HandDetection]: ...


def split_by_letter(
    person_dir: Path, val_fraction: float = 0.2
) -> dict[str, list[tuple[str, Path]]]:
    """Las fotos de cada letra en orden cronológico; las últimas van a validación."""
    split: dict[str, list[tuple[str, Path]]] = {"train": [], "val": []}
    for folder in sorted(p for p in person_dir.iterdir() if p.is_dir() and p.name in LETTERS):
        photos = sorted(folder.glob("*.jpg"))  # el nombre empieza por la fecha
        n_val = math.ceil(len(photos) * val_fraction)
        cut = len(photos) - n_val
        split["train"] += [(folder.name, p) for p in photos[:cut]]
        split["val"] += [(folder.name, p) for p in photos[cut:]]
    return split


def yolo_label(detection: HandDetection, width: int, height: int) -> str:
    box = detection.box.clip(width, height)
    cx, cy = (box.x1 + box.x2) / 2 / width, (box.y1 + box.y2) / 2 / height
    return f"0 {cx:.6f} {cy:.6f} {box.width / width:.6f} {box.height / height:.6f}"


def prepare(
    person_dir: Path,
    out_classifier: Path,
    out_detector: Path,
    detector: Detector,
    margin: float = 0.2,
    val_fraction: float = 0.2,
    label_confidence: float = 0.0,
) -> dict[str, dict[str, int]]:
    """Escribe los dos conjuntos; devuelve cuántas fotos tuvieron mano en cada partición.

    Solo las cajas con confianza ≥ `label_confidence` se vuelven etiquetas del detector: las
    poco seguras suelen ser holgadas y le enseñarían a dibujar cajas holgadas.
    """
    summary: dict[str, dict[str, int]] = {}
    missing: list[str] = []
    doubtful: list[str] = []
    manifest: dict[str, list[str]] = {}
    review = out_detector / "revision"
    review.mkdir(parents=True, exist_ok=True)
    for split, photos in split_by_letter(person_dir, val_fraction).items():
        counts = {"fotos": 0, "con_mano": 0, "sin_mano": 0, "etiquetadas": 0}
        images_dir, labels_dir = out_detector / split / "images", out_detector / split / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        manifest[split] = []
        for letter, path in photos:
            image = cv2.imread(str(path))
            height, width = image.shape[:2]
            name = f"{letter}_{path.stem}"
            manifest[split].append(f"{letter}/{path.name}")
            counts["fotos"] += 1
            detections = detector.detect(image)
            crop = image
            if detections:
                counts["con_mano"] += 1
                hand = detections[0]
                square = hand.box.square_around(margin).clip(width, height)
                crop = image[square.y1 : square.y2, square.x1 : square.x2]
                if hand.confidence >= label_confidence:
                    counts["etiquetadas"] += 1
                    shutil.copyfile(path, images_dir / f"{name}.jpg")  # sin recomprimir
                    (labels_dir / f"{name}.txt").write_text(
                        yolo_label(hand, width, height), encoding="utf-8"
                    )
                else:
                    doubtful.append(f"{letter}/{path.name} {hand.confidence:.3f}")
                box = hand.box
                preview = image.copy()
                cv2.rectangle(preview, (box.x1, box.y1), (box.x2, box.y2), (0, 255, 0), 2)
                cv2.imwrite(str(review / f"{name}.jpg"), preview)
            else:
                counts["sin_mano"] += 1
                missing.append(f"{letter}/{path.name}")
            letter_dir = out_classifier / split / letter
            letter_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(letter_dir / f"{path.stem}.jpg"), crop)
        summary[split] = counts
    (out_detector / "sin_mano.txt").write_text("\n".join(missing), encoding="utf-8")
    (out_detector / "dudosas.txt").write_text("\n".join(doubtful), encoding="utf-8")
    (out_classifier / "split_manifest.json").write_text(
        json.dumps({"persona": person_dir.name, **manifest}, indent=2), encoding="utf-8"
    )
    return summary


def mixed_data_yaml(roboflow_dir: Path, propias_dir: Path, out: Path) -> Path:
    """`data.yaml` de Ultralytics con Roboflow + fotos propias en train y val (test: Roboflow)."""
    if not (roboflow_dir / "train" / "images").is_dir():
        raise FileNotFoundError(
            f"No está {roboflow_dir}. Corre `python -m training.prepare_detector "
            "data/roboflow/alejo_v1 data/roboflow_lsc`"
        )

    def path(root: Path, *parts: str) -> str:
        return root.joinpath(*parts).resolve().as_posix()

    out.write_text(
        "train:\n"
        f"  - {path(roboflow_dir, 'train', 'images')}\n"
        f"  - {path(propias_dir, 'train', 'images')}\n"
        "val:\n"
        f"  - {path(roboflow_dir, 'valid', 'images')}\n"
        f"  - {path(propias_dir, 'val', 'images')}\n"
        f"test: {path(roboflow_dir, 'test', 'images')}\n"
        "nc: 1\nnames: ['mano']\n",
        encoding="utf-8",
    )
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Fotos propias → datos de entrenamiento")
    p.add_argument("person_dir", type=Path, help="Carpeta data/propias/<persona>")
    p.add_argument("--out-classifier", type=Path, default=Path("data/propias_split"))
    p.add_argument("--out-detector", type=Path, default=Path("data/propias_detector"))
    p.add_argument("--roboflow-detector", type=Path, default=Path("data/roboflow_lsc"))
    p.add_argument("--mix-yaml", type=Path, default=Path("data/detector_mix.yaml"))
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--confidence", type=float, default=0.05, help="Umbral del detector")
    p.add_argument(
        "--label-confidence",
        type=float,
        default=0.15,
        help="Confianza mínima para que la caja sea etiqueta del detector",
    )
    p.add_argument("--margin", type=float, default=0.2, help="Margen del recorte cuadrado")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    from lsc_vision.infrastructure.detection.yolo import YoloHandDetector

    detector = YoloHandDetector.from_models_dir(
        args.models_dir, confidence=args.confidence, max_hands=1, device=args.device
    )
    summary = prepare(
        args.person_dir,
        args.out_classifier,
        args.out_detector,
        detector,
        margin=args.margin,
        val_fraction=args.val_fraction,
        label_confidence=args.label_confidence,
    )
    for split, counts in summary.items():
        print(f"{split}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"Clasificador: {args.out_classifier} | detector: {args.out_detector}")
    if args.roboflow_detector.is_dir():
        mix = mixed_data_yaml(args.roboflow_detector, args.out_detector, args.mix_yaml)
        print(f"Dataset mixto: {mix}")


if __name__ == "__main__":
    main()
