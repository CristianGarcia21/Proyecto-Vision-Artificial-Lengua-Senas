"""Raíz de composición: el único lugar donde se eligen los adaptadores concretos.

Para agregar un adaptador nuevo (p. ej. el detector YOLO):
1. Crear la clase en `lsc_vision/infrastructure/...` que cumpla el puerto.
2. Registrarla en el diccionario correspondiente de este archivo.
3. Activarla con la variable de entorno, p. ej. `LSC_DETECTOR=yolo`.

Ningún otro archivo necesita cambiar (principio abierto/cerrado).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from lsc_vision.application.analyze_frame import AnalyzeFrame
from lsc_vision.application.compare_segmenters import CompareSegmenters
from lsc_vision.application.segment_scene import SegmentScene
from lsc_vision.config import Settings
from lsc_vision.domain.ports import HandDetector, HandSegmenter, LetterClassifier, SceneSegmenter
from lsc_vision.infrastructure.captures import CaptureStore
from lsc_vision.infrastructure.detection.center import CenterBoxDetector
from lsc_vision.infrastructure.fakes import (
    FakeHandDetector,
    FakeHandSegmenter,
    FakeLetterClassifier,
    FakeSceneSegmenter,
)
from lsc_vision.infrastructure.segmentation.hsv import HsvSkinSegmenter
from lsc_vision.infrastructure.segmentation.kmeans import KMeansHandSegmenter

T = TypeVar("T")
Factory = Callable[[Settings], T]


# Las fábricas reciben la configuración para poder leer, por ejemplo, la ruta de los pesos.
# Los adaptadores con PyTorch deben importar sus librerías dentro de la fábrica (import
# perezoso) para que la app arranque aunque no estén instaladas las dependencias [ml].
def _mobilenet_classifier(settings: Settings) -> LetterClassifier:
    from lsc_vision.infrastructure.classification.mobilenet import MobileNetLetterClassifier

    return MobileNetLetterClassifier.from_models_dir(settings.models_dir, device=settings.device)


def _yolo_detector(settings: Settings) -> HandDetector:
    from lsc_vision.infrastructure.detection.yolo import YoloHandDetector

    return YoloHandDetector.from_models_dir(
        settings.models_dir,
        confidence=settings.detector_confidence,
        max_hands=settings.max_hands,
        device=settings.device,
    )


def _sam_segmenter(settings: Settings) -> HandSegmenter:
    from lsc_vision.infrastructure.segmentation.sam import SamHandSegmenter

    return SamHandSegmenter.from_models_dir(settings.models_dir, device=settings.device)


def _yolo_seg_scene(settings: Settings) -> SceneSegmenter:
    from lsc_vision.infrastructure.segmentation.yolo_scene import YoloSegSceneSegmenter

    return YoloSegSceneSegmenter.from_models_dir(
        settings.models_dir, confidence=settings.min_confidence, device=settings.device
    )


def _mask2former_scene(settings: Settings) -> SceneSegmenter:
    from lsc_vision.infrastructure.segmentation.mask2former import Mask2FormerSceneSegmenter

    return Mask2FormerSceneSegmenter.from_pretrained(device=settings.device)


DETECTORS: dict[str, Factory[HandDetector]] = {
    "fake": lambda s: FakeHandDetector(),
    # Sin pesos de YOLO: la mano va en el marco del centro.
    "center": lambda s: CenterBoxDetector(),
    "yolo": _yolo_detector,
}
CLASSIFIERS: dict[str, Factory[LetterClassifier]] = {
    "fake": lambda s: FakeLetterClassifier(),
    "mobilenet": _mobilenet_classifier,
}
HAND_SEGMENTERS: dict[str, Factory[HandSegmenter]] = {
    "sam": _sam_segmenter,
    "hsv": lambda s: HsvSkinSegmenter(lower=s.hsv_lower, upper=s.hsv_upper),
    "kmeans": lambda s: KMeansHandSegmenter(variant="color", k=s.kmeans_k),
    "kmeans_gray": lambda s: KMeansHandSegmenter(variant="gray", k=s.kmeans_k),
    # Elipse en la caja de la mano: segundo método para comparar en el laboratorio (#13).
    "fake": lambda s: FakeHandSegmenter(),
}
SCENE_SEGMENTERS: dict[str, Factory[SceneSegmenter]] = {
    "fake": lambda s: FakeSceneSegmenter(),
    "yolo-seg": _yolo_seg_scene,
    "mask2former": _mask2former_scene,
}


def _build(registry: dict[str, Factory[T]], key: str, settings: Settings, kind: str) -> T:
    try:
        factory = registry[key]
    except KeyError:
        options = ", ".join(sorted(registry))
        raise ValueError(f"{kind} desconocido: '{key}'. Opciones: {options}") from None
    return factory(settings)


@dataclass(frozen=True, slots=True)
class Container:
    analyze_frame: AnalyzeFrame
    compare_segmenters: CompareSegmenters
    segment_scene: SegmentScene
    captures: CaptureStore
    adapters: dict[str, object]
    # Frames que el reconocimiento en vivo mantiene la última mano (#59).
    hold_frames: int = 0


def build_container(settings: Settings) -> Container:
    detector = _build(DETECTORS, settings.detector, settings, "Detector")
    classifier = _build(CLASSIFIERS, settings.classifier, settings, "Clasificador")
    hand_segmenters = [
        _build(HAND_SEGMENTERS, key, settings, "Segmentador de mano")
        for key in settings.hand_segmenters
    ]
    scene_segmenter = _build(
        SCENE_SEGMENTERS, settings.scene_segmenter, settings, "Segmentador de escena"
    )

    return Container(
        analyze_frame=AnalyzeFrame(
            detector=detector,
            classifier=classifier,
            segmenter=hand_segmenters[0] if hand_segmenters else None,
            min_confidence=settings.detector_confidence,
            crop_margin=settings.crop_margin,
            max_hands=settings.max_hands,
        ),
        compare_segmenters=CompareSegmenters(hand_segmenters, detector=detector),
        segment_scene=SegmentScene(scene_segmenter),
        captures=CaptureStore(settings.captures_dir, frames_root=settings.frames_dir),
        adapters={
            "detector": settings.detector,
            "classifier": settings.classifier,
            "hand_segmenters": settings.hand_segmenters,
            "scene_segmenter": settings.scene_segmenter,
        },
        hold_frames=settings.hold_frames,
    )
