"""Divide LSC70 (parte LSC70ANH) en train/val/test por persona, sin fuga de datos.

Uso (desde `backend/`):

    python -m training.prepare_lsc70
    python -m training.prepare_lsc70 --src data/lsc70/LSC70ANH --out data/lsc70_split --seed 42
    python -m training.prepare_lsc70 --letters A B C --overwrite

Resultado (formato ImageFolder de torchvision):

    data/lsc70_split/
      train/A/*.jpg ... val/... test/...
      labels.json            orden de las clases
      split_manifest.json    personas y conteos de cada partición
"""

from __future__ import annotations

import argparse
from pathlib import Path

from training.lsc70 import SPLITS, STATIC_LETTERS, materialize, scan, split_by_person


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=Path("data/lsc70/LSC70ANH"))
    parser.add_argument("--out", type=Path, default=Path("data/lsc70_split"))
    parser.add_argument("--letters", nargs="+", default=list(STATIC_LETTERS))
    parser.add_argument("--ratios", nargs=3, type=float, default=[0.7, 0.15, 0.15])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    samples = scan(args.src, args.letters)
    persons = split_by_person([s.person for s in samples], tuple(args.ratios), args.seed)
    summary = materialize(samples, persons, args.out, overwrite=args.overwrite)

    labels = sorted({s.label for s in samples})
    print(f"Letras ({len(labels)}): {' '.join(labels)}")
    print(f"{'partición':<10}{'personas':>10}{'imágenes':>10}")
    for split in SPLITS:
        print(f"{split:<10}{len(summary.persons[split]):>10}{summary.total(split):>10}")
    print(f"\nGuardado en {args.out.resolve()}")


if __name__ == "__main__":
    main()
