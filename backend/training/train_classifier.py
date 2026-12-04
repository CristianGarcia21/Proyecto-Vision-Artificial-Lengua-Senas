"""Entrena el clasificador de letras con transfer learning.

- Etapa 1 (#20): backbone congelado, solo se entrena la capa final.
- Etapa 2 (#21): fine-tuning, partiendo del checkpoint de la etapa 1, se entrenan además los
  últimos bloques del backbone con una tasa de aprendizaje más baja.

Uso (desde `backend/`, después de `python -m training.prepare_lsc70`):

    # etapa 1
    python -m training.train_classifier --run-name mnv3l_etapa1
    # etapa 2: últimos 4 bloques (usar -1 para entrenar toda la red)
    python -m training.train_classifier --init-from runs/mnv3l_etapa1/best.pt \\
        --trainable-blocks 4 --lr 1e-3 --backbone-lr 1e-4 --run-name mnv3l_ft4

`--extra-data` suma otras carpetas con train/ y val/ (p. ej. los recortes de Roboflow de
`training/roboflow.py`, #43). Pueden traer solo algunas letras; las letras las define `--data`.

Salida en `runs/<run-name>/`:
    best.pt          mejor checkpoint según accuracy de validación (pesos + metadatos)
    history.csv      pérdida y accuracy por época
    metrics.json     configuración y mejores métricas
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision.datasets import ImageFolder

from training.classifier import (
    ARCHITECTURES,
    AUGMENTATIONS,
    MIXES,
    CheckpointMeta,
    EarlyStopping,
    build_model,
    build_transforms,
    configure_trainable,
    count_parameters,
    load_checkpoint,
    parameter_groups,
    run_epoch,
    save_checkpoint,
    set_dropout,
    write_json,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entrena el clasificador de letras (transfer learning)")
    p.add_argument("--data", type=Path, default=Path("data/lsc70_split"))
    p.add_argument(
        "--extra-data",
        type=Path,
        nargs="*",
        default=[],
        help="Otras carpetas con train/ y val/ que se suman (solo letras de --data)",
    )
    p.add_argument("--arch", choices=sorted(ARCHITECTURES), default="mobilenet_v3_large")
    p.add_argument("--init-from", type=Path, default=None, help="Checkpoint de partida (etapa 2)")
    p.add_argument(
        "--trainable-blocks",
        type=int,
        default=0,
        help="0 = solo la capa final; n = últimos n bloques + clasificador; -1 = toda la red",
    )
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3, help="Tasa del clasificador")
    p.add_argument("--backbone-lr", type=float, default=None, help="Por defecto: lr / 10")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--augment", choices=AUGMENTATIONS, default="base")
    p.add_argument("--mix", choices=MIXES, default="none", help="Mixup / CutMix por batch")
    p.add_argument("--dropout", type=float, default=None, help="Probabilidad de dropout")
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--run-name", default=None)
    p.add_argument("--no-pretrained", action="store_true", help="Solo para pruebas")
    return p.parse_args(argv)


def stage_name(trainable_blocks: int) -> str:
    if trainable_blocks == 0:
        return "etapa1-backbone-congelado"
    if trainable_blocks < 0:
        return "etapa2-finetuning-completo"
    return f"etapa2-finetuning-{trainable_blocks}-bloques"


class LetterFolder(ImageFolder):
    """ImageFolder con las letras fijas: una carpeta extra puede traer solo algunas."""

    def __init__(self, root: Path, classes: list[str], transform) -> None:
        self._fixed = list(classes)
        super().__init__(root, transform=transform, allow_empty=True)

    def find_classes(self, directory: str) -> tuple[list[str], dict[str, int]]:
        present = sorted(e.name for e in os.scandir(directory) if e.is_dir())
        unknown = [c for c in present if c not in self._fixed]
        if unknown:
            raise ValueError(f"{directory} tiene letras que no están en --data: {unknown}")
        return self._fixed, {c: i for i, c in enumerate(self._fixed)}


def make_loader(
    roots: list[Path], split: str, args: argparse.Namespace
) -> tuple[DataLoader, list[str]]:
    """Une `<raíz>/<split>` de todas las raíces; las letras salen de la primera."""
    train = split == "train"
    transform = build_transforms(train, args.image_size, args.augment)
    first = ImageFolder(roots[0] / split, transform=transform)
    parts: list[Dataset] = [first]
    for root in roots[1:]:
        if (root / split).is_dir():
            parts.append(LetterFolder(root / split, first.classes, transform))
    dataset = parts[0] if len(parts) == 1 else ConcatDataset(parts)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=train,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0,
    )
    return loader, first.classes


def build(args: argparse.Namespace, labels: list[str], device: torch.device) -> torch.nn.Module:
    if args.init_from:
        model, meta = load_checkpoint(args.init_from, device)
        if meta.arch != args.arch:
            raise ValueError(f"El checkpoint es {meta.arch}, no {args.arch}")
        if meta.labels != labels:
            raise ValueError("Las letras del checkpoint no coinciden con las del dataset")
    else:
        model = build_model(args.arch, len(labels), pretrained=not args.no_pretrained)
    configure_trainable(model, args.arch, args.trainable_blocks)
    if args.dropout is not None:
        set_dropout(model, args.dropout)
    return model.to(device)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage = stage_name(args.trainable_blocks)
    run_dir = args.runs_dir / (
        args.run_name or f"{args.arch}_{stage}_{time.strftime('%Y%m%d-%H%M%S')}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    roots = [args.data, *args.extra_data]
    train_loader, labels = make_loader(roots, "train", args)
    val_loader, val_labels = make_loader(roots, "val", args)
    if val_labels != labels:
        raise ValueError("train y val tienen clases distintas")

    model = build(args, labels, device)
    trainable, total = count_parameters(model)
    backbone_lr = args.backbone_lr if args.backbone_lr is not None else args.lr / 10
    print(f"Dispositivo: {device} | {args.arch} | {stage} | clases: {len(labels)}")
    print(f"Parámetros entrenables: {trainable:,} de {total:,} ({100 * trainable / total:.1f} %)")
    print(f"Imágenes: train {len(train_loader.dataset)} | val {len(val_loader.dataset)}")
    print(f"lr clasificador {args.lr} | lr backbone {backbone_lr}", flush=True)

    optimizer = torch.optim.AdamW(
        parameter_groups(model, args.arch, args.lr, backbone_lr), weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    stopper = EarlyStopping(patience=args.patience)

    history: list[dict] = []
    best_epoch = 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_m = run_epoch(model, train_loader, device, optimizer, scaler, mix=args.mix)
        val_m = run_epoch(model, val_loader, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": round(train_m.loss, 4),
            "train_acc": round(train_m.accuracy, 4),
            "val_loss": round(val_m.loss, 4),
            "val_acc": round(val_m.accuracy, 4),
            "seconds": round(time.time() - t0, 1),
        }
        history.append(row)
        improved = stopper.step(val_m.accuracy)
        if improved:
            best_epoch = epoch
            save_checkpoint(
                run_dir / "best.pt",
                model,
                CheckpointMeta(
                    arch=args.arch,
                    labels=labels,
                    image_size=args.image_size,
                    stage=stage,
                    metrics={"val_acc": val_m.accuracy, "val_loss": val_m.loss, "epoch": epoch},
                ),
            )
        print(
            f"Época {epoch:3d} | train loss {train_m.loss:.3f} acc {train_m.accuracy:.3f} | "
            f"val loss {val_m.loss:.3f} acc {val_m.accuracy:.3f} | {row['seconds']}s"
            + ("  * mejor" if improved else ""),
            flush=True,
        )
        if stopper.should_stop:
            print(f"Early stopping: {args.patience} épocas sin mejorar")
            break

    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    summary = {
        "arch": args.arch,
        "stage": stage,
        "device": str(device),
        "labels": labels,
        "trainable_params": trainable,
        "total_params": total,
        "train_images": len(train_loader.dataset),
        "val_images": len(val_loader.dataset),
        "best_epoch": best_epoch,
        "best_val_acc": stopper.best,
        "epochs_run": len(history),
        "minutes": round((time.time() - start) / 60, 2),
        "config": {k: str(v) for k, v in vars(args).items()},
    }
    write_json(run_dir / "metrics.json", summary)
    print(f"\nMejor val acc: {stopper.best:.4f} (época {best_epoch}) | resultados en {run_dir}")
    return summary


if __name__ == "__main__":
    main()
