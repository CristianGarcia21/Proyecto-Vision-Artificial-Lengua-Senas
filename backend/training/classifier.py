"""Clasificador de letras con transfer learning (torchvision).

Piezas reutilizables por el entrenamiento (#20, #21, #23), la evaluación (#22) y el adaptador
de la API (#10): construcción del modelo, transformaciones, bucle de entrenamiento, early
stopping y formato del checkpoint.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Architecture:
    """Cómo construir un backbone de torchvision y dónde está su capa final."""

    factory: Callable[..., nn.Module]
    weights: object
    head: Callable[[nn.Module], tuple[nn.Module, str]]  # (módulo padre, atributo de la capa)
    blocks: Callable[[nn.Module], nn.Sequential]  # bloques del backbone, de entrada a salida
    classifier: Callable[[nn.Module], nn.Module]  # toda la parte clasificadora


def _mobilenet_head(model: nn.Module) -> tuple[nn.Module, str]:
    return model.classifier, "3"


ARCHITECTURES: dict[str, Architecture] = {
    "mobilenet_v3_large": Architecture(
        models.mobilenet_v3_large,
        models.MobileNet_V3_Large_Weights.DEFAULT,
        _mobilenet_head,
        blocks=lambda m: m.features,
        classifier=lambda m: m.classifier,
    ),
    "mobilenet_v3_small": Architecture(
        models.mobilenet_v3_small,
        models.MobileNet_V3_Small_Weights.DEFAULT,
        _mobilenet_head,
        blocks=lambda m: m.features,
        classifier=lambda m: m.classifier,
    ),
}


def get_architecture(arch: str) -> Architecture:
    try:
        return ARCHITECTURES[arch]
    except KeyError:
        options = sorted(ARCHITECTURES)
        raise ValueError(f"Arquitectura desconocida: {arch}. Opciones: {options}") from None


def build_model(
    arch: str, num_classes: int, pretrained: bool = True, freeze_backbone: bool = True
) -> nn.Module:
    """Backbone preentrenado en ImageNet con una capa final nueva de `num_classes` salidas.

    Con `freeze_backbone=True` solo se entrena la capa final (etapa 1 del transfer learning).
    """
    spec = get_architecture(arch)
    model = spec.factory(weights=spec.weights if pretrained else None)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    parent, attr = spec.head(model)
    old: nn.Linear = getattr(parent, attr)
    setattr(parent, attr, nn.Linear(old.in_features, num_classes))  # nueva: entrenable
    return model


def configure_trainable(model: nn.Module, arch: str, trainable_blocks: int) -> None:
    """Define qué partes se entrenan.

    - `0`: solo la capa final (etapa 1).
    - `n > 0`: la parte clasificadora completa y los últimos `n` bloques del backbone (etapa 2).
    - `n < 0`: toda la red.
    """
    spec = get_architecture(arch)
    for param in model.parameters():
        param.requires_grad = trainable_blocks < 0
    if trainable_blocks < 0:
        return

    parent, attr = spec.head(model)
    trainable: list[nn.Module] = [getattr(parent, attr)]
    if trainable_blocks > 0:
        blocks = spec.blocks(model)
        if trainable_blocks > len(blocks):
            raise ValueError(f"{arch} solo tiene {len(blocks)} bloques")
        trainable += [spec.classifier(model), *list(blocks)[-trainable_blocks:]]
    for module in trainable:
        for param in module.parameters():
            param.requires_grad = True


def parameter_groups(model: nn.Module, arch: str, head_lr: float, backbone_lr: float) -> list[dict]:
    """Grupos para el optimizador: tasa alta para el clasificador y baja para el backbone.

    Así el backbone se ajusta con suavidad y no "olvida" lo aprendido en ImageNet.
    """
    head_ids = {id(p) for p in get_architecture(arch).classifier(model).parameters()}
    head = [p for p in model.parameters() if p.requires_grad and id(p) in head_ids]
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    groups = [{"params": head, "lr": head_lr}]
    if backbone:
        groups.append({"params": backbone, "lr": backbone_lr})
    return groups


def freeze_inactive_batchnorm(model: nn.Module) -> None:
    """Pone en modo evaluación las BatchNorm cuyos parámetros están congelados.

    Sin esto, `model.train()` seguiría actualizando sus estadísticas (media y varianza) con
    los datos nuevos aunque sus pesos no se entrenen.
    """
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            params = list(module.parameters())
            if params and not any(p.requires_grad for p in params):
                module.eval()


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(parámetros entrenables, parámetros totales)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())


def build_transforms(train: bool, image_size: int = 224) -> transforms.Compose:
    """Aumentos de datos para entrenamiento; solo redimensionar y normalizar para evaluar.

    No se usa volteo horizontal: cambiaría la mano dominante y algunas letras dependen de la
    orientación.
    """
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomRotation(12),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.03),
                transforms.ToTensor(),
                normalize,
            ]
        )
    return transforms.Compose(
        [transforms.Resize((image_size, image_size)), transforms.ToTensor(), normalize]
    )


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> EpochMetrics:
    """Una pasada por el loader. Entrena si se da `optimizer`; si no, solo evalúa."""
    training = optimizer is not None
    model.train(training)
    if training:
        freeze_inactive_batchnorm(model)
    use_amp = device.type == "cuda"
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1 if training else 0.0)

    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.item() * targets.size(0)
            correct += (logits.argmax(1) == targets).sum().item()
            seen += targets.size(0)
    return EpochMetrics(loss=total_loss / seen, accuracy=correct / seen)


@dataclass
class EarlyStopping:
    """Detiene el entrenamiento si la métrica no mejora en `patience` épocas seguidas."""

    patience: int = 5
    min_delta: float = 0.0
    best: float = field(default=float("-inf"), init=False)
    bad_epochs: int = field(default=0, init=False)

    def step(self, value: float) -> bool:
        """Registra la métrica de la época. Devuelve True si es la mejor hasta ahora."""
        if value > self.best + self.min_delta:
            self.best, self.bad_epochs = value, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


@dataclass
class CheckpointMeta:
    arch: str
    labels: list[str]
    image_size: int
    stage: str
    metrics: dict[str, float]


def save_checkpoint(path: Path, model: nn.Module, meta: CheckpointMeta) -> None:
    """Guarda pesos y metadatos: con esto el adaptador de la API reconstruye el modelo."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": asdict(meta)}, path)


def load_checkpoint(
    path: Path, device: str | torch.device = "cpu"
) -> tuple[nn.Module, CheckpointMeta]:
    data = torch.load(path, map_location=device, weights_only=True)
    meta = CheckpointMeta(**data["meta"])
    model = build_model(meta.arch, len(meta.labels), pretrained=False, freeze_backbone=False)
    model.load_state_dict(data["state_dict"])
    return model.to(device).eval(), meta


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
