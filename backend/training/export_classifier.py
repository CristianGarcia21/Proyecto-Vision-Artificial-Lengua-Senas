"""Exporta un checkpoint elegido como el modelo que usa la API.

Uso (desde `backend/`):

    python -m training.export_classifier runs/mnv3l_ft4/best.pt

Escribe `models/letter_classifier.pt` y `models/labels.json` (letras y cómo mostrarlas).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from training.classifier import CheckpointMeta, write_json
from training.lsc70 import DISPLAY_NAMES


def export(checkpoint: Path, models_dir: Path) -> Path:
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = CheckpointMeta(**data["meta"])
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / "letter_classifier.pt"
    shutil.copy2(checkpoint, target)
    write_json(
        models_dir / "labels.json",
        {
            "labels": meta.labels,
            "display": {x: DISPLAY_NAMES.get(x, x) for x in meta.labels},
            "arch": meta.arch,
            "image_size": meta.image_size,
            "stage": meta.stage,
            "metrics": meta.metrics,
        },
    )
    return target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Exporta el clasificador para la API")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args(argv)
    target = export(args.checkpoint, args.models_dir)
    print(f"Exportado a {target.resolve()}")


if __name__ == "__main__":
    main()
