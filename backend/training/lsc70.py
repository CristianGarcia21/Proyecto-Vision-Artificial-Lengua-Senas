"""Utilidades del dataset LSC70 (Universidad del Cauca, Mendeley Data, DOI 10.17632/9ssyn8tff5.2).

Estructura esperada de la parte recortada a la mano (LSC70ANH)::

    LSC70ANH/
      Per01/
        A/  Per01_A_0.jpg ... Per01_A_5.jpg   (6 frames por seña, 120x120)
        B/  ...
      ...
      Per70/

La división se hace **por persona**: ningún voluntario aparece en dos particiones. Si se
dividiera por imagen, los frames casi idénticos de una misma persona quedarían en train y en
test, y la precisión medida sería mucho mayor que la real con personas nuevas.
"""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

# Letras con movimiento, excluidas por defecto. Se identificaron midiendo la diferencia media
# entre frames consecutivos de cada seña (promedio de las 70 personas): estas seis quedan muy
# por encima del resto (Z 36, S 29, Ñ 27, J 22, H 21, G 15 frente a 6-11 de las demás) y en
# la inspección visual la forma de la mano cambia o se desplaza a lo largo de los frames.
DYNAMIC_LETTERS: frozenset[str] = frozenset({"G", "H", "J", "NN", "S", "Z"})

ALL_LETTERS: tuple[str, ...] = (
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "NN",
    "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
)  # fmt: skip

STATIC_LETTERS: tuple[str, ...] = tuple(x for x in ALL_LETTERS if x not in DYNAMIC_LETTERS)

# En LSC70 la Ñ se guarda como "NN"; para mostrarla se usa el carácter real.
DISPLAY_NAMES: dict[str, str] = {"NN": "Ñ"}

SPLITS: tuple[str, ...] = ("train", "val", "test")


@dataclass(frozen=True, slots=True)
class Sample:
    person: str
    label: str
    path: Path


def scan(root: Path, labels: Iterable[str] = STATIC_LETTERS) -> list[Sample]:
    """Recorre `root/PerXX/<seña>/*.jpg` y devuelve las imágenes de las señas pedidas."""
    wanted = set(labels)
    unknown = wanted - set(ALL_LETTERS)
    if unknown:
        raise ValueError(f"Letras desconocidas: {sorted(unknown)}. Opciones: {ALL_LETTERS}")
    if not root.is_dir():
        raise FileNotFoundError(f"No existe la carpeta del dataset: {root}")

    samples: list[Sample] = []
    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for sign_dir in sorted(s for s in person_dir.iterdir() if s.is_dir()):
            if sign_dir.name not in wanted:
                continue
            samples.extend(
                Sample(person=person_dir.name, label=sign_dir.name, path=img)
                for img in sorted(sign_dir.glob("*.jpg"))
            )
    if not samples:
        raise ValueError(f"No se encontraron imágenes en {root} para {sorted(wanted)}")
    return samples


def split_by_person(
    persons: Sequence[str],
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[str]]:
    """Reparte las personas entre train/val/test de forma reproducible y sin repetir ninguna."""
    if len(ratios) != 3 or any(r <= 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-6:
        raise ValueError("Las proporciones deben ser 3 valores positivos que sumen 1")
    unique = sorted(set(persons))
    if len(unique) < 3:
        raise ValueError("Se necesitan al menos 3 personas para dividir en train/val/test")

    shuffled = unique.copy()
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    n_val = max(1, round(n * ratios[1]))
    n_test = max(1, round(n * ratios[2]))
    n_train = n - n_val - n_test
    return {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train : n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val :]),
    }


@dataclass(frozen=True, slots=True)
class SplitSummary:
    persons: dict[str, list[str]]
    counts: dict[str, dict[str, int]]  # partición -> letra -> imágenes

    def total(self, split: str) -> int:
        return sum(self.counts[split].values())


def materialize(
    samples: Sequence[Sample],
    persons_by_split: dict[str, list[str]],
    out_dir: Path,
    overwrite: bool = False,
) -> SplitSummary:
    """Copia las imágenes en formato ImageFolder: `out_dir/<partición>/<letra>/<archivo>.jpg`.

    También escribe `split_manifest.json` (qué personas quedaron en cada partición, para poder
    reproducir y auditar la división) y `labels.json` (orden de clases para el clasificador).
    """
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out_dir} no está vacía (usa --overwrite para reemplazarla)")
        shutil.rmtree(out_dir)

    split_of = {p: split for split, people in persons_by_split.items() for p in people}
    counts: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    for sample in samples:
        split = split_of.get(sample.person)
        if split is None:
            raise ValueError(f"La persona {sample.person} no está asignada a ninguna partición")
        target = out_dir / split / sample.label / sample.path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sample.path, target)
        counts[split][sample.label] += 1

    labels = sorted({s.label for s in samples})
    summary = SplitSummary(
        persons={k: list(v) for k, v in persons_by_split.items()},
        counts={split: dict(sorted(c.items())) for split, c in counts.items()},
    )
    (out_dir / "labels.json").write_text(
        json.dumps(
            {"labels": labels, "display": {x: DISPLAY_NAMES.get(x, x) for x in labels}},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "split_manifest.json").write_text(
        json.dumps(
            {
                "dataset": "LSC70ANH",
                "persons": summary.persons,
                "counts": summary.counts,
                "totals": {split: summary.total(split) for split in SPLITS},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary
