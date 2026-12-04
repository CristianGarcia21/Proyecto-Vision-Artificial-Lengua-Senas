"""Evalúa un checkpoint del clasificador en un conjunto de imágenes (#22).

El conjunto es una carpeta con una subcarpeta por letra (formato ImageFolder), por ejemplo
`data/lsc70_split/val` o las fotos propias del #19. Puede tener solo algunas de las letras del
modelo, pero no letras que el modelo no conozca.

Uso (desde `backend/`):

    python -m training.evaluate_classifier runs/mnv3l_r1_strong/best.pt data/lsc70_split/val

Salida en `--out` (por defecto `<carpeta del checkpoint>/eval_<nombre del conjunto>/`):
    metrics.json           accuracy, F1 macro, métricas por letra, matriz y pares confundidos
    per_letter.csv         precisión, recall, F1 y soporte por letra
    confusion_matrix.png   matriz de confusión normalizada por fila (lo real)

`metrics.json` incluye también el tamaño del modelo y la latencia por imagen (batch de 1), para
comparar backbones (#23). `--latency-runs 0` la omite.

El split `test` de LSC70 se reserva para la evaluación final (#15): úsalo una sola vez.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from training.classifier import build_transforms, load_checkpoint, write_json


def summarize(y_true: list[int], y_pred: list[int], labels: list[str]) -> dict:
    """Accuracy, F1 macro, métricas por letra y matriz de confusión (filas = lo real)."""
    indices = list(range(len(labels)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=indices, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=indices)
    present = support > 0
    return {
        "images": len(y_true),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))) if y_true else 0.0,
        # Promedio solo sobre las letras que aparecen en el conjunto.
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "per_letter": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
        "confusion_matrix": cm.tolist(),
    }


def confused_pairs(cm: np.ndarray, labels: list[str], top: int = 10) -> list[dict]:
    """Los pares (real → predicha) más frecuentes fuera de la diagonal.

    `rate` es la fracción de las imágenes de esa letra que se confundieron con la otra.
    """
    cm = np.asarray(cm)
    totals = cm.sum(axis=1)
    pairs = [
        {
            "true": labels[i],
            "predicted": labels[j],
            "count": int(cm[i, j]),
            "rate": float(cm[i, j] / totals[i]),
        }
        for i in range(len(labels))
        for j in range(len(labels))
        if i != j and cm[i, j] > 0
    ]
    pairs.sort(key=lambda p: (-p["count"], -p["rate"]))
    return pairs[:top]


def render_confusion_matrix(cm: np.ndarray, labels: list[str], path: Path, title: str) -> None:
    """Dibuja la matriz normalizada por fila: el color es la fracción, el número es el conteo."""
    cm = np.asarray(cm)
    n = len(labels)
    cell, margin_left, margin_top = 40, 70, 90
    width, height = margin_left + n * cell + 20, margin_top + n * cell + 60
    image = np.full((height, width, 3), 255, np.uint8)
    rows = cm.sum(axis=1, keepdims=True)
    fraction = np.divide(cm, rows, out=np.zeros(cm.shape, float), where=rows > 0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for i in range(n):
        for j in range(n):
            x, y = margin_left + j * cell, margin_top + i * cell
            f = fraction[i, j]
            # Blanco → azul de Deletrea (#2346FF), en BGR.
            color = tuple(int(255 - f * (255 - c)) for c in (255, 70, 35))
            cv2.rectangle(image, (x, y), (x + cell, y + cell), color, -1)
            cv2.rectangle(image, (x, y), (x + cell, y + cell), (230, 230, 230), 1)
            if cm[i, j]:
                text = str(int(cm[i, j]))
                ink = (255, 255, 255) if f > 0.5 else (40, 40, 40)
                (tw, th), _ = cv2.getTextSize(text, font, 0.4, 1)
                org = (x + (cell - tw) // 2, y + (cell + th) // 2)
                cv2.putText(image, text, org, font, 0.4, ink, 1, cv2.LINE_AA)

    for k, label in enumerate(labels):
        text = label.encode("ascii", "replace").decode()
        (tw, th), _ = cv2.getTextSize(text, font, 0.5, 1)
        cx = margin_left + k * cell + (cell - tw) // 2
        cv2.putText(image, text, (cx, margin_top - 10), font, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
        cy = margin_top + k * cell + (cell + th) // 2
        cv2.putText(
            image, text, (margin_left - 15 - tw, cy), font, 0.5, (20, 20, 20), 1, cv2.LINE_AA
        )

    cv2.putText(image, title, (margin_left, 30), font, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(image, "predicha", (margin_left, 60), font, 0.45, (90, 90, 95), 1, cv2.LINE_AA)
    cv2.putText(image, "real", (10, margin_top + 15), font, 0.45, (90, 90, 95), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def measure_latency(
    model: torch.nn.Module,
    image_size: int,
    device: torch.device,
    runs: int = 50,
    warmup: int = 10,
) -> float:
    """Milisegundos promedio por imagen con batch de 1, como en el reconocimiento en vivo."""
    model.eval()
    image = torch.zeros(1, 3, image_size, image_size, device=device)

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    with torch.inference_mode():
        for _ in range(warmup):
            model(image)
        sync()
        start = time.perf_counter()
        for _ in range(runs):
            model(image)
        sync()
    return (time.perf_counter() - start) / runs * 1000


def predict(
    model: torch.nn.Module, loader: DataLoader, to_model: list[int], device: torch.device
) -> tuple[list[int], list[int]]:
    """Etiquetas reales y predichas, ambas en el orden de letras del checkpoint."""
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.inference_mode():
        for images, targets in loader:
            logits = model(images.to(device))
            y_pred += logits.argmax(1).cpu().tolist()
            y_true += [to_model[int(t)] for t in targets]
    return y_true, y_pred


def write_per_letter(path: Path, per_letter: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["letter", "precision", "recall", "f1", "support"])
        for letter, m in per_letter.items():
            writer.writerow(
                [
                    letter,
                    f"{m['precision']:.4f}",
                    f"{m['recall']:.4f}",
                    f"{m['f1']:.4f}",
                    m["support"],
                ]
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evalúa un checkpoint del clasificador de letras")
    p.add_argument("checkpoint", type=Path, help="Archivo .pt de training/train_classifier.py")
    p.add_argument("data", type=Path, help="Carpeta con una subcarpeta por letra")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--top-pairs", type=int, default=10)
    p.add_argument("--latency-runs", type=int, default=50, help="0 = no medir la latencia")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(args.checkpoint, device)

    dataset = ImageFolder(args.data, transform=build_transforms(False, meta.image_size))
    unknown = [c for c in dataset.classes if c not in meta.labels]
    if unknown:
        raise SystemExit(f"El modelo no conoce estas letras del conjunto: {', '.join(unknown)}")
    to_model = [meta.labels.index(c) for c in dataset.classes]
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)

    y_true, y_pred = predict(model, loader, to_model, device)
    report = summarize(y_true, y_pred, meta.labels)
    report["confused_pairs"] = confused_pairs(
        np.array(report["confusion_matrix"]), meta.labels, args.top_pairs
    )
    report["checkpoint"] = str(args.checkpoint)
    latency = (
        measure_latency(model, meta.image_size, device, args.latency_runs)
        if args.latency_runs > 0
        else None
    )
    report["model"] = {
        "arch": meta.arch,
        "params": sum(p.numel() for p in model.parameters()),
        "checkpoint_mb": args.checkpoint.stat().st_size / 1e6,
        "latency_ms": latency,
        "latency_device": str(device) if latency is not None else None,
    }
    report["data"] = str(args.data)

    out = args.out or args.checkpoint.parent / f"eval_{args.data.name}"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics.json", report)
    write_per_letter(out / "per_letter.csv", report["per_letter"])
    title = f"{args.checkpoint.parent.name} en {args.data.name}: accuracy {report['accuracy']:.1%}"
    render_confusion_matrix(
        np.array(report["confusion_matrix"]), meta.labels, out / "confusion_matrix.png", title
    )

    accuracy, macro_f1 = report["accuracy"], report["macro_f1"]
    print(f"{report['images']} imágenes · accuracy {accuracy:.2%} · F1 macro {macro_f1:.3f}")
    print("Letras con menor F1:")
    present = [(k, v) for k, v in report["per_letter"].items() if v["support"]]
    for letter, m in sorted(present, key=lambda kv: kv[1]["f1"])[:5]:
        print(f"  {letter}: F1 {m['f1']:.3f} (recall {m['recall']:.2f}, {m['support']} imágenes)")
    print("Pares más confundidos (real -> predicha):")
    for pair in report["confused_pairs"]:
        print(f"  {pair['true']} -> {pair['predicted']}: {pair['count']} ({pair['rate']:.0%})")
    m = report["model"]
    size = f"{m['arch']}: {m['params'] / 1e6:.1f} M parámetros, {m['checkpoint_mb']:.1f} MB"
    if m["latency_ms"] is not None:
        size += f", {m['latency_ms']:.1f} ms por imagen en {m['latency_device']}"
    print(size)
    print(f"Resultados en {out.resolve()}")
    return report


if __name__ == "__main__":
    main()
