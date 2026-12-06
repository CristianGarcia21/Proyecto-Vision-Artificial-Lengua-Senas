"""Segmentación de la mano agrupando píxeles con K-means (#5).

Se agrupan los píxeles de la caja detectada (o de la imagen completa) por su intensidad en
grises (`variant="gray"`) o por su color en Lab (`variant="color"`).

K-means no sabe qué grupo es la mano. Heurística: la mano llena el centro de la caja y casi no
toca el borde, así que se elige el grupo con mayor diferencia entre la fracción del centro que
ocupa (mitad central de la región) y la fracción del borde que ocupa. De ese grupo se conserva
la mancha conectada más grande.

Limitación: si la mano y el fondo tienen intensidad o color parecidos caen en el mismo grupo, y
con la imagen completa (sin caja) la mano debe estar cerca del centro.
"""

from __future__ import annotations

import cv2
import numpy as np

from lsc_vision.domain.models import BoundingBox, Image, SegmentationMask

VARIANTS = {"color": "kmeans", "gray": "kmeans_gray"}  # variante → nombre del método
# La luminancia pesa menos que la cromaticidad para que las sombras no partan la mano en dos.
_LAB_WEIGHTS = np.array((0.5, 1.0, 1.0), dtype=np.float32)


class KMeansHandSegmenter:
    """Cumple el puerto `HandSegmenter`."""

    def __init__(
        self,
        variant: str = "color",
        k: int = 3,
        max_side: int = 160,
        kernel_size: int = 3,
        seed: int = 42,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"Variante desconocida: {variant}. Opciones: {', '.join(VARIANTS)}")
        if k < 2:
            raise ValueError("k debe ser al menos 2")
        self.name = VARIANTS[variant]
        self._variant = variant
        self._k = k
        self._max_side = max_side
        self._seed = seed
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    def segment(self, image: Image, box: BoundingBox | None = None) -> SegmentationMask:
        height, width = image.shape[:2]
        box = BoundingBox(0, 0, width, height) if box is None else box.clip(width, height)
        region = image[box.y1 : box.y2, box.x1 : box.x2]

        # Se agrupa sobre una copia reducida: es mucho más rápido y la máscara casi no cambia.
        scale = min(1.0, self._max_side / max(region.shape[:2]))
        size = (max(1, round(box.width * scale)), max(1, round(box.height * scale)))
        small = cv2.resize(region, size, interpolation=cv2.INTER_AREA)

        mask = np.zeros((height, width), dtype=bool)
        hand = self._hand_cluster(small)
        if hand is not None:
            full = cv2.resize(hand, (box.width, box.height), interpolation=cv2.INTER_NEAREST)
            mask[box.y1 : box.y2, box.x1 : box.x2] = full > 0
        return SegmentationMask(mask, self.name)

    def _features(self, region: Image) -> np.ndarray:
        if self._variant == "gray":
            return cv2.cvtColor(region, cv2.COLOR_BGR2GRAY).reshape(-1, 1).astype(np.float32)
        lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        return lab * _LAB_WEIGHTS

    def _hand_cluster(self, region: Image) -> np.ndarray | None:
        """Máscara uint8 del grupo que se toma como la mano, o None si no hay qué agrupar."""
        features = self._features(region)
        if len(np.unique(features, axis=0)) < self._k:
            return None
        cv2.setRNGSeed(self._seed)  # mismo resultado en cada corrida
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, labels, _ = cv2.kmeans(features, self._k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        labels = labels.reshape(region.shape[:2])

        height, width = labels.shape
        center = labels[height // 4 : height - height // 4, width // 4 : width - width // 4]
        border = np.concatenate((labels[0], labels[-1], labels[1:-1, 0], labels[1:-1, -1]))
        scores = [np.mean(center == i) - np.mean(border == i) for i in range(self._k)]

        mask = (labels == int(np.argmax(scores))).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
        count, components, stats, _ = cv2.connectedComponentsWithStats(mask)
        if count <= 1:
            return None
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return (components == largest).astype(np.uint8)
