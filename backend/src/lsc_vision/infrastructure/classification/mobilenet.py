"""Clasificador de letras con MobileNetV3 entrenado por transfer learning (#20, #21).

Reconstruye la red a partir del checkpoint que escribe `training/export_classifier.py`
(`models/letter_classifier.pt` + `models/labels.json`) y aplica el mismo preprocesamiento que
la evaluación del entrenamiento: BGR→RGB, redimensionar a `image_size`×`image_size` y
normalizar con la media y desviación de ImageNet.

Este módulo importa PyTorch, así que solo se carga cuando se elige `LSC_CLASSIFIER=mobilenet`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image as PILImage
from torch import nn
from torchvision import models, transforms

from lsc_vision.domain.models import Image, LetterPrediction

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Arquitectura → (constructor de torchvision, (módulo padre, atributo) de la capa final).
# Debe coincidir con `training/classifier.py`, que es donde se entrenan.
_ARCHITECTURES = {
    "mobilenet_v3_large": (models.mobilenet_v3_large, lambda m: (m.classifier, "3")),
    "mobilenet_v3_small": (models.mobilenet_v3_small, lambda m: (m.classifier, "3")),
    "efficientnet_b0": (models.efficientnet_b0, lambda m: (m.classifier, "1")),
    "resnet18": (models.resnet18, lambda m: (m, "fc")),
}


def _build_network(arch: str, num_classes: int) -> nn.Module:
    try:
        factory, head = _ARCHITECTURES[arch]
    except KeyError:
        options = ", ".join(sorted(_ARCHITECTURES))
        raise ValueError(f"Arquitectura desconocida: {arch}. Opciones: {options}") from None
    model = factory(weights=None)
    parent, attr = head(model)
    old: nn.Linear = getattr(parent, attr)
    setattr(parent, attr, nn.Linear(old.in_features, num_classes))
    return model


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MobileNetLetterClassifier:
    """Cumple el puerto `LetterClassifier`.

    Sin `state_dict` la red queda con pesos aleatorios (útil en tests, sin archivo de pesos).
    """

    def __init__(
        self,
        labels: list[str],
        arch: str = "mobilenet_v3_large",
        image_size: int = 224,
        state_dict: dict | None = None,
        device: str | torch.device | None = None,
        top_k: int = 3,
    ) -> None:
        if not labels:
            raise ValueError("Se necesita al menos una letra")
        self._labels = list(labels)
        self._top_k = max(1, min(top_k, len(self._labels)))
        self._device = torch.device(device) if device else _default_device()
        model = _build_network(arch, len(self._labels))
        if state_dict is not None:
            model.load_state_dict(state_dict)
        self._model = model.to(self._device).eval()
        self._transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    @property
    def device(self) -> torch.device:
        return self._device

    @classmethod
    def from_models_dir(
        cls, models_dir: Path, device: str | torch.device | None = None, top_k: int = 3
    ) -> MobileNetLetterClassifier:
        """Carga `letter_classifier.pt` y `labels.json` desde la carpeta de modelos."""
        weights = Path(models_dir) / "letter_classifier.pt"
        if not weights.exists():
            raise FileNotFoundError(
                f"No está {weights}. Exporta el modelo con "
                "`python -m training.export_classifier <checkpoint>`."
            )
        data = torch.load(weights, map_location="cpu", weights_only=True)
        meta = data["meta"]
        labels_file = Path(models_dir) / "labels.json"
        labels = meta["labels"]
        if labels_file.exists():
            labels = json.loads(labels_file.read_text(encoding="utf-8")).get("labels", labels)
        return cls(
            labels=labels,
            arch=meta["arch"],
            image_size=meta["image_size"],
            state_dict=data["state_dict"],
            device=device,
            top_k=top_k,
        )

    def preprocess(self, hand_crop: Image) -> torch.Tensor:
        """Recorte BGR (OpenCV) → tensor normalizado (3, alto, ancho), como en el entrenamiento."""
        rgb = np.ascontiguousarray(np.asarray(hand_crop)[:, :, ::-1])
        return self._transform(PILImage.fromarray(rgb))

    @torch.inference_mode()
    def classify(self, hand_crop: Image) -> LetterPrediction:
        batch = self.preprocess(hand_crop).unsqueeze(0).to(self._device)
        probabilities = self._model(batch).softmax(dim=1)[0].float().cpu()
        scores, indices = probabilities.topk(self._top_k)
        top_k = tuple(
            (self._labels[int(i)], float(s)) for s, i in zip(scores, indices, strict=True)
        )
        letter, confidence = top_k[0]
        return LetterPrediction(letter=letter, confidence=confidence, top_k=top_k)
