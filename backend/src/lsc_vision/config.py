"""Configuración por variables de entorno (prefijo LSC_)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from lsc_vision.infrastructure.segmentation.hsv import DEFAULT_LOWER, DEFAULT_UPPER


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LSC_", env_file=".env", extra="ignore")

    # Qué adaptador usar para cada puerto. Ver `lsc_vision.container` para las opciones.
    detector: str = "fake"
    classifier: str = "fake"
    hand_segmenters: list[str] = ["hsv"]
    scene_segmenter: str = "fake"

    # Rango de piel (H, S, V) de la máscara HSV (#4).
    hsv_lower: tuple[int, int, int] = DEFAULT_LOWER
    hsv_upper: tuple[int, int, int] = DEFAULT_UPPER
    # Número de grupos de K-means (#5).
    kmeans_k: int = 3

    models_dir: Path = Path("models")
    # Cuadros completos de las fotos propias (`captures_dir`), para reentrenar el detector (#63).
    frames_dir: Path = Path("data/escenas")
    # Dónde corren los modelos de PyTorch: "cpu", "cuda" o vacío para elegir solo.
    device: str | None = None
    # Fotos propias del alfabeto (#19), solo para evaluar.
    captures_dir: Path = Path("data/propias")
    # Umbral del segmentador de escena.
    min_confidence: float = 0.25
    # Detección en vivo (#59), medido con las fotos propias: umbral del detector de la mano,
    # cuántas manos se analizan (las más seguras), margen del recorte cuadrado que ve el
    # clasificador (vacío = la caja tal cual) y frames que se mantiene la última mano.
    detector_confidence: float = 0.1
    max_hands: int = 1
    crop_margin: float | None = 0.2
    hold_frames: int = 3
    inference_workers: int = 1
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:8080"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
