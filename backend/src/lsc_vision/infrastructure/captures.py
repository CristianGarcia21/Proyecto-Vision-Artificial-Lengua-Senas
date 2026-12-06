"""Guarda las fotos propias del alfabeto (#19) para el conjunto de prueba.

Cada foto queda en `<raíz>/<persona>/<letra>/<fecha>.jpg`, el formato que lee
`training/evaluate_classifier.py`. Se guarda el mismo recorte que clasifica la app con el
detector `center`: un cuadrado centrado de 0,6 × el lado menor (el marco de la pantalla).
Las fotos no se suben al repo. Sirven para evaluar, salvo las de las personas que se usen para
entrenar (`training/prepare_propias.py`, #59): la evaluación final (#15) va con otras personas.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import cv2

from lsc_vision.infrastructure.detection.center import CenterBoxDetector
from lsc_vision.infrastructure.image_codec import decode_image

# Las 21 letras estáticas que reconoce el modelo (G, H, J, Ñ, S y Z tienen movimiento).
CAPTURE_LETTERS: tuple[str, ...] = tuple("ABCDEFIKLMNOPQRTUVWXY")

_PERSON = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
_JPEG_QUALITY = 95


class InvalidCaptureError(ValueError):
    pass


class CaptureStore:
    def __init__(self, root: Path, relative_size: float = 0.6) -> None:
        self._root = Path(root)
        self._crop = CenterBoxDetector(relative_size=relative_size)

    def save(self, person: str, letter: str, data: bytes) -> int:
        """Recorta y guarda la foto; devuelve cuántas fotos tiene ahora esa letra."""
        folder = self._folder(person, letter)
        image = decode_image(data)
        box = self._crop.detect(image)[0].box
        crop = image[box.y1 : box.y2, box.x1 : box.x2]
        ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
        if not ok:
            raise ValueError("No se pudo codificar la foto")
        folder.mkdir(parents=True, exist_ok=True)
        self._new_path(folder).write_bytes(encoded.tobytes())
        return len(self._photos(folder))

    def counts(self, person: str) -> dict[str, int]:
        return {
            letter: len(self._photos(self._folder(person, letter))) for letter in CAPTURE_LETTERS
        }

    def delete_last(self, person: str, letter: str) -> int:
        """Borra la foto más reciente de la letra; devuelve cuántas quedan."""
        photos = self._photos(self._folder(person, letter))
        if not photos:
            raise LookupError(f"No hay fotos de {letter} para {person}")
        photos[-1].unlink()
        return len(photos) - 1

    def _folder(self, person: str, letter: str) -> Path:
        if not _PERSON.fullmatch(person):
            raise InvalidCaptureError(
                "La persona debe ir en minúsculas, sin espacios ni tildes (máx. 32 caracteres)"
            )
        if letter not in CAPTURE_LETTERS:
            raise InvalidCaptureError(f"Letra no válida: {letter!r}. Solo las 21 estáticas.")
        return self._root / person / letter

    @staticmethod
    def _photos(folder: Path) -> list[Path]:
        # El nombre empieza por la fecha, así que el orden alfabético es el cronológico.
        return sorted(folder.glob("*.jpg")) if folder.is_dir() else []

    @staticmethod
    def _new_path(folder: Path) -> Path:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path, n = folder / f"{stamp}.jpg", 1
        while path.exists():
            path, n = folder / f"{stamp}-{n}.jpg", n + 1
        return path
