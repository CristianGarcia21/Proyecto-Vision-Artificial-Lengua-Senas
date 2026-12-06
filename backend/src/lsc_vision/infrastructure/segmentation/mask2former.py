"""Segmentación panóptica de la escena con Mask2Former (#27, #7).

Modelo `facebook/mask2former-swin-tiny-coco-panoptic` de Hugging Face. Separa la imagen en
*things* (objetos contables, cada uno con su instancia) y *stuff* (pared, piso, cielo...).
Los pesos (~190 MB) los descarga Transformers a su caché la primera vez.

Es mucho más pesado que YOLO-seg: se usa en el laboratorio, no en la vista en vivo.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image as PILImage

from lsc_vision.domain.models import Image, SceneSegment, SegmentationMask, SegmentKind

DEFAULT_MODEL = "facebook/mask2former-swin-tiny-coco-panoptic"
# En las etiquetas de COCO panoptic las primeras 80 clases son things y el resto stuff.
THING_CLASSES = 80


class Mask2FormerSceneSegmenter:
    """Cumple el puerto `SceneSegmenter`."""

    name = "mask2former"

    def __init__(self, processor: Any, model: Any, device: str | None = None) -> None:
        self._processor = processor
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = model.to(self._device).eval()

    @classmethod
    def from_pretrained(
        cls, model_name: str = DEFAULT_MODEL, device: str | None = None
    ) -> Mask2FormerSceneSegmenter:
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        return cls(
            AutoImageProcessor.from_pretrained(model_name),
            Mask2FormerForUniversalSegmentation.from_pretrained(model_name),
            device=device,
        )

    @torch.inference_mode()
    def segment(self, image: Image) -> list[SceneSegment]:
        height, width = image.shape[:2]
        rgb = PILImage.fromarray(np.ascontiguousarray(image[:, :, ::-1]))
        inputs = self._processor(images=rgb, return_tensors="pt").to(self._device)
        outputs = self._model(**inputs)
        result = self._processor.post_process_panoptic_segmentation(
            outputs, target_sizes=[(height, width)]
        )[0]
        panoptic = result["segmentation"].cpu().numpy()

        segments, instances = [], 0
        for info in result["segments_info"]:
            mask = panoptic == info["id"]
            if not mask.any():
                continue
            label = self._model.config.id2label[info["label_id"]]
            thing = info["label_id"] < THING_CLASSES
            instances += thing
            score = info.get("score")
            segments.append(
                SceneSegment(
                    label="persona" if label == "person" else label,
                    kind=SegmentKind.THING if thing else SegmentKind.STUFF,
                    mask=SegmentationMask(mask, self.name),
                    instance_id=instances if thing else None,
                    score=float(score) if score is not None else None,
                )
            )
        return segments
