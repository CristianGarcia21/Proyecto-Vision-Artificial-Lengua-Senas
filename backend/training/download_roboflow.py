"""Descarga un dataset de Roboflow Universe en formato YOLO (#1).

La API key (gratuita) se lee de la variable de entorno `ROBOFLOW_API_KEY` o del `.env` de la
raíz del repo; nunca se escribe en la salida. Uso (desde `backend/`):

    python -m training.download_roboflow          # lenguaje de señas Colombia v1 (CC BY 4.0)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_PROJECT = "alejo071526/lenguaje-de-senas-colombia"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def api_key(env_file: Path = ENV_FILE) -> str:
    key = os.environ.get("ROBOFLOW_API_KEY", "")
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("ROBOFLOW_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("\"'")
    if not key:
        raise SystemExit("Falta ROBOFLOW_API_KEY en el entorno o en el .env de la raíz")
    return key


def _read(url: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        # El mensaje original incluye la URL con la clave: no se propaga.
        raise SystemExit(f"Roboflow respondió HTTP {exc.code}") from None


def download(project: str, version: int, out: Path, key: str) -> dict:
    """Descarga y descomprime el export; devuelve los metadatos del proyecto."""
    query = urllib.parse.urlencode({"api_key": key})
    info = json.loads(_read(f"https://api.roboflow.com/{project}/{version}/yolov8?{query}"))
    link = info.get("export", {}).get("link")
    if not link:
        raise SystemExit("El export todavía se está generando; vuelve a intentarlo en un minuto")
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(_read(link))) as archive:
        archive.extractall(out)  # zipfile descarta rutas absolutas y con ".."
    return info


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Descarga un dataset de Roboflow (formato YOLOv8)")
    p.add_argument("--project", default=DEFAULT_PROJECT, help="espacio/proyecto")
    p.add_argument("--version", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("data/roboflow/alejo_v1"))
    args = p.parse_args(argv)
    info = download(args.project, args.version, args.out, api_key())
    meta = info.get("project", {})
    print(f"{meta.get('name')} | licencia: {meta.get('license')} | en {args.out}")


if __name__ == "__main__":
    main()
