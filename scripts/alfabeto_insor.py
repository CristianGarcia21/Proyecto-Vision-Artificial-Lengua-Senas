"""Recorta el alfabeto manual de la LSC del Diccionario Básico de INSOR en un PNG por letra.

Fuente: Diccionario Básico de la Lengua de Señas Colombiana, INSOR y Ministerio de Educación
Nacional (2006), anexo "Alfabeto manual" (página 573 del libro, 625 del PDF). Uso académico y
local: las imágenes no se suben al repositorio (ver .gitignore); este script las regenera.

Uso (desde la raíz del repo, con numpy, opencv-python y pymupdf instalados):

    python scripts/alfabeto_insor.py

Escribe `frontend/public/senas/<letra>.png` (la Ñ como `enie.png`): trazo oscuro sobre fondo
transparente, sin la letra impresa al lado del dibujo.
"""

from __future__ import annotations

import argparse
import itertools
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pymupdf

PDF_URL = (
    "https://colombiaaprende.edu.co/sites/default/files/files_public/2022-04/"
    "Diccionario-lengua-de-senas.pdf"
)
PAGE = 625  # página del PDF (1 = primera)
DPI = 300

# Filas del cuadro tal como aparecen en la página.
ROWS = ["ABCD", "EFGH", "IJKL", "MNÑO", "PQRS", "TUVW", "XYZ"]
INK = (11, 11, 12)  # color del trazo: --ink de Deletrea


def download(url: str, target: Path) -> Path:
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0 (academic)"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            target.write_bytes(response.read())
    return target


def render_page(pdf: Path) -> np.ndarray:
    page = pymupdf.open(pdf)[PAGE - 1]
    pix = page.get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)


def find_frame(gray: np.ndarray) -> tuple[int, int, int, int]:
    """Caja del recuadro que rodea el alfabeto (el contorno más grande)."""
    ink = (gray < 160).astype(np.uint8)
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    margin = int(0.012 * w)  # deja fuera la línea del recuadro
    return x + margin, y + margin, x + w - margin, y + h - margin


def split_rows(ink: np.ndarray, count: int) -> list[tuple[int, int]]:
    """Corta en `count` bandas horizontales usando los huecos sin tinta entre filas."""
    profile = ink.sum(axis=1)
    h = len(profile)
    cuts = [0]
    for k in range(1, count):
        center = k * h // count
        window = slice(max(center - h // (3 * count), 0), center + h // (3 * count))
        cuts.append(window.start + int(np.argmin(profile[window])))
    cuts.append(h)
    return list(itertools.pairwise(cuts))


def split_cells(band: np.ndarray, count: int) -> list[tuple[int, int]]:
    """Agrupa la tinta de una fila en `count` celdas separadas por los huecos más anchos.

    Un corte que deje una celda más angosta que la mitad de lo esperado se descarta: así la
    letra impresa (pequeña y separada del dibujo) no queda como una celda propia.
    """
    cols = np.flatnonzero(band.sum(axis=0) > 0)
    gaps = np.diff(cols)
    min_width = 0.5 * (cols[-1] - cols[0]) / count
    cuts: list[int] = []
    for i in np.argsort(gaps)[::-1]:
        trial = sorted([*cuts, int(i)])
        edges = [cols[0], *(cols[j] for j in trial), cols[-1]]
        if all(b - a >= min_width for a, b in itertools.pairwise(edges)):
            cuts = trial
        if len(cuts) == count - 1:
            break
    starts = [cols[0], *(cols[i + 1] for i in cuts)]
    ends = [*(cols[i] for i in cuts), cols[-1]]
    return [(int(s), int(e) + 1) for s, e in zip(starts, ends, strict=True)]


def drop_label(cell: np.ndarray) -> np.ndarray:
    """Quita la letra impresa: el grupo de trazos más a la izquierda, si es bajo y está aislado.

    Los trazos que se solapan en horizontal forman un grupo (la Ñ y su virgulilla).
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cell, connectivity=8)
    parts = sorted(
        (i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 15),
        key=lambda i: stats[i, cv2.CC_STAT_LEFT],
    )
    groups: list[list[int]] = []
    for i in parts:
        left = stats[i, cv2.CC_STAT_LEFT]
        if groups and left <= max(
            stats[j, cv2.CC_STAT_LEFT] + stats[j, cv2.CC_STAT_WIDTH] for j in groups[-1]
        ):
            groups[-1].append(i)
        else:
            groups.append([i])
    if len(groups) < 2:
        return cell
    first = groups[0]
    top = min(stats[i, cv2.CC_STAT_TOP] for i in first)
    bottom = max(
        stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in first
    )
    if bottom - top < 0.3 * cell.shape[0]:
        cell = cell.copy()
        cell[np.isin(labels, first)] = 0
    return cell


def to_png(gray_cell: np.ndarray, ink_cell: np.ndarray, pad: int = 24) -> np.ndarray:
    ys, xs = np.nonzero(ink_cell)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    alpha = (255 - gray_cell[y1:y2, x1:x2]).astype(np.float32)
    alpha[ink_cell[y1:y2, x1:x2] == 0] = (
        0  # borra lo que no es dibujo (la letra quitada)
    )
    alpha = np.clip((alpha - 25) * 1.6, 0, 255).astype(np.uint8)
    side = max(y2 - y1, x2 - x1) + 2 * pad  # cuadrado, dibujo centrado
    out = np.zeros((side, side, 4), dtype=np.uint8)
    out[..., 0], out[..., 1], out[..., 2] = INK[2], INK[1], INK[0]  # BGR
    oy, ox = (side - (y2 - y1)) // 2, (side - (x2 - x1)) // 2
    out[oy : oy + y2 - y1, ox : ox + x2 - x1, 3] = alpha
    return out


def file_name(letter: str) -> str:
    return "enie" if letter == "Ñ" else letter.lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("frontend/public/senas"))
    parser.add_argument(
        "--cache", type=Path, default=Path(".cache/diccionario-insor.pdf")
    )
    args = parser.parse_args()

    gray = render_page(download(PDF_URL, args.cache))
    x1, y1, x2, y2 = find_frame(gray)
    gray = gray[y1:y2, x1:x2]
    ink = (gray < 170).astype(np.uint8)
    ink = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)
    )  # quita puntos sueltos

    args.out.mkdir(parents=True, exist_ok=True)
    for letters, (top, bottom) in zip(ROWS, split_rows(ink, len(ROWS)), strict=True):
        band = ink[top:bottom]
        for letter, (left, right) in zip(
            letters, split_cells(band, len(letters)), strict=True
        ):
            cell = drop_label(band[:, left:right])
            png = to_png(gray[top:bottom, left:right], cell)
            cv2.imwrite(str(args.out / f"{file_name(letter)}.png"), png)
            print(letter, png.shape[1], "px")


if __name__ == "__main__":
    main()
