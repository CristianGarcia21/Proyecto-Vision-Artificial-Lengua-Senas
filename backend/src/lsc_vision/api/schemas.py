"""DTOs de la API (contrato con el frontend) y conversión desde las entidades del dominio.

IMPORTANTE: si cambias estos esquemas, actualiza también `frontend/src/api/types.ts`.
"""

from __future__ import annotations

from pydantic import BaseModel

from lsc_vision.application.compare_segmenters import SegmentationComparison
from lsc_vision.domain.models import BoundingBox, FrameAnalysis, SceneSegment, SegmentationMask
from lsc_vision.infrastructure.image_codec import mask_to_png_base64


class BoxDTO(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class LetterDTO(BaseModel):
    letter: str
    confidence: float
    top_k: list[tuple[str, float]]


class MaskDTO(BaseModel):
    method: str
    coverage: float
    png_base64: str


class HandDTO(BaseModel):
    box: BoxDTO
    confidence: float
    prediction: LetterDTO | None
    mask: MaskDTO | None


class FrameAnalysisDTO(BaseModel):
    width: int
    height: int
    hands: list[HandDTO]
    latency_ms: float
    dropped_frames: int = 0


class SegmentationComparisonDTO(BaseModel):
    box: BoxDTO | None
    reference: str
    masks: list[MaskDTO]
    iou_vs_reference: dict[str, float]


class SceneSegmentDTO(BaseModel):
    label: str
    kind: str
    instance_id: int | None
    score: float | None
    mask: MaskDTO


class SceneSegmentationDTO(BaseModel):
    method: str
    segments: list[SceneSegmentDTO]


class HealthDTO(BaseModel):
    status: str
    version: str
    adapters: dict[str, object]


class CaptureCountDTO(BaseModel):
    letter: str
    count: int


class CapturesDTO(BaseModel):
    person: str
    letters: dict[str, int]


def box_dto(box: BoundingBox) -> BoxDTO:
    return BoxDTO(x1=box.x1, y1=box.y1, x2=box.x2, y2=box.y2)


def mask_dto(mask: SegmentationMask, include_png: bool = True) -> MaskDTO:
    return MaskDTO(
        method=mask.method,
        coverage=mask.coverage,
        png_base64=mask_to_png_base64(mask.data) if include_png else "",
    )


def frame_analysis_dto(
    analysis: FrameAnalysis, dropped_frames: int = 0, include_masks: bool = True
) -> FrameAnalysisDTO:
    hands = [
        HandDTO(
            box=box_dto(hand.detection.box),
            confidence=hand.detection.confidence,
            prediction=(
                LetterDTO(
                    letter=hand.prediction.letter,
                    confidence=hand.prediction.confidence,
                    top_k=list(hand.prediction.top_k),
                )
                if hand.prediction
                else None
            ),
            mask=mask_dto(hand.mask, include_masks) if hand.mask else None,
        )
        for hand in analysis.hands
    ]
    return FrameAnalysisDTO(
        width=analysis.width,
        height=analysis.height,
        hands=hands,
        latency_ms=analysis.latency_ms,
        dropped_frames=dropped_frames,
    )


def comparison_dto(comparison: SegmentationComparison) -> SegmentationComparisonDTO:
    return SegmentationComparisonDTO(
        box=box_dto(comparison.box) if comparison.box else None,
        reference=comparison.reference,
        masks=[mask_dto(m) for m in comparison.masks.values()],
        iou_vs_reference=comparison.iou_vs_reference,
    )


def scene_dto(method: str, segments: list[SceneSegment]) -> SceneSegmentationDTO:
    return SceneSegmentationDTO(
        method=method,
        segments=[
            SceneSegmentDTO(
                label=s.label,
                kind=s.kind.value,
                instance_id=s.instance_id,
                score=s.score,
                mask=mask_dto(s.mask),
            )
            for s in segments
        ],
    )
