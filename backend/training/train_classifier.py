"""Entrena el clasificador de letras con transfer learning.

Etapa 1 (#20): backbone congelado, solo se entrena la capa final.

Uso (desde `backend/`, despuÃ©s de `python -m training.prepare_lsc70`):

    python -m training.train_classifier --run-name mnv3l_etapa1
    python -m training.train_classifier --arch mobilenet_v3_small --epochs 20 --batch-size 128

Salida en `runs/<run-name>/`:
    best.pt          mejor checkpoint segÃºn accuracy de validaciÃ³n (pesos + metadatos)
    history.csv      pÃ©rdida y accuracy por Ã©poca
    metrics.json     configuraciÃ³n y mejores mÃ©tricas
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from training.classifier import (
    ARCHITECTURES,
    CheckpointMeta,
    EarlyStopping,
    build_model,
    build_transforms,
    count_parameters,
    run_epoch,
    save_checkpoint,
    write_json,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entrena el clasificador de letras (transfer learning)")
    p.add_argument("--data", type=Path, default=Path("data/lsc70_split"))
    p.add_argument("--arch", choices=sorted(ARCHITECTURES), default="mobilenet_v3_large")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--run-name", default=None)
    p.add_argument("--no-pretrained", action="store_true", help="Solo para pruebas")
    return p.parse_args(argv)


def make_loader(root: Path, train: bool, args: argparse.Namespace) -> DataLoader:
    dataset = ImageFolder(root, transform=build_transforms(train, args.image_size))
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=train,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0,
    )


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = args.runs_dir / (
        args.run_name or f"{args.arch}_etapa1_{time.strftime('%Y%m%d-%H%M%S')}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    train_loader = make_loader(args.data / "train", True, args)
    val_loader = make_loader(args.data / "val", False, args)
    labels = train_loader.dataset.classes
    if val_loader.dataset.classes != labels:
        raise ValueError("train y val tienen clases distintas")

    model = build_model(args.arch, len(labels), pretrained=not args.no_pretrained).to(device)
    trainable, total = count_parameters(model)
    print(f"Dispositivo: {device} | {args.arch} | clases: {len(labels)}")
    print(f"ParÃ¡metros entrenables: {trainable:,} de {total:,} ({100 * trainable / total:.1f} %)")
    print(f"ImÃ¡genes: train {len(train_loader.dataset)} | val {len(val_loader.dataset)}")

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    stopper = EarlyStopping(patience=args.patience)

    history: list[dict] = []
    best_epoch = 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_m = run_epoch(model, train_loader, device, optimizer, scaler)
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
                    stage="etapa1-backbone-congelado",
                    metrics={"val_acc": val_m.accuracy, "val_loss": val_m.loss, "epoch": epoch},
                ),
            )
        print(
            f"Ã‰poca {epoch:3d} | train loss {train_m.loss:.3f} acc {train_m.accuracy:.3f} | "
            f"val loss {val_m.loss:.3f} acc {val_m.accuracy:.3f} | {row['seconds']}s"
            + ("  * mejor" if improved else ""),
            flush=True,
        )
        if stopper.should_stop:
            print(f"Early stopping: {args.patience} Ã©pocas sin mejorar")
            break

    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    summary = {
        "arch": args.arch,
        "stage": "etapa1-backbone-congelado",
        "device": str(device),
        "labels": labels,
        "trainable_params": trainable,
        "total_params": total,
        "best_epoch": best_epoch,
        "best_val_acc": stopper.best,
        "epochs_run": len(history),
        "minutes": round((time.time() - start) / 60, 2),
        "config": {k: str(v) for k, v in vars(args).items()},
    }
    write_json(run_dir / "metrics.json", summary)
    print(f"\nMejor val acc: {stopper.best:.4f} (Ã©poca {best_epoch}) | resultados en {run_dir}")
    return summary


if __name__ == "__main__":
    main()
