"""Entrena el detector de la mano con Ultralytics partiendo de pesos de COCO (#2).

Uso (desde `backend/`), con el dataset de `training/prepare_detector.py`:

    python -m training.train_detector --device 0          # GPU NVIDIA (mps en Mac, cpu)

Guarda curvas y métricas en `runs/detector/<run-name>/`, copia el mejor modelo a
`models/hand_detector.pt` y escribe `metrics.json` con mAP en validación y en test.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entrena YOLO para detectar la mano")
    p.add_argument("--data", type=Path, default=Path("data/roboflow_lsc/data.yaml"))
    p.add_argument("--model", default="yolo11n.pt", help="Pesos de partida")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8, help="8 cabe en 4 GB de VRAM")
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, help="0, cpu o mps; vacío = elegir solo")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--run-name", default="yolo11n_mano")
    p.add_argument("--runs-dir", type=Path, default=Path("runs/detector"))
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    return p.parse_args(argv)


def train_options(args: argparse.Namespace) -> dict:
    """Argumentos para `YOLO.train`."""
    options = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "seed": args.seed,
        "deterministic": True,
        "workers": args.workers,
        "project": str(args.runs_dir.resolve()),
        "name": args.run_name,
        "exist_ok": True,
    }
    if args.device:
        options["device"] = args.device
    return options


def summarize(metrics) -> dict[str, float]:
    box = metrics.box
    return {
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.data.exists():
        raise FileNotFoundError(f"No está {args.data}. Corre `python -m training.prepare_detector`")
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(**train_options(args))
    run_dir = Path(model.trainer.save_dir)
    best = run_dir / "weights" / "best.pt"

    args.models_dir.mkdir(parents=True, exist_ok=True)
    target = args.models_dir / "hand_detector.pt"
    shutil.copyfile(best, target)

    report = {"config": {k: str(v) for k, v in vars(args).items()}}
    for split in ("val", "test"):
        options = {"data": str(args.data.resolve()), "split": split, "imgsz": args.imgsz}
        if args.device:
            options["device"] = args.device
        options |= {"project": str(run_dir.resolve()), "name": f"eval_{split}", "exist_ok": True}
        report[split] = summarize(YOLO(str(best)).val(**options))
    (run_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("val", "test")}, indent=2))
    print(f"Modelo: {target} | resultados: {run_dir}")


if __name__ == "__main__":
    main()
