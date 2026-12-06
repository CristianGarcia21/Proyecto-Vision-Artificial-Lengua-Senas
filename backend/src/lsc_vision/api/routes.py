"""Endpoints HTTP y WebSocket."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, WebSocket
from fastapi.websockets import WebSocketDisconnect

from lsc_vision import __version__
from lsc_vision.api import schemas
from lsc_vision.api.dependencies import (
    get_container,
    get_runner,
    read_image,
    ws_container,
    ws_runner,
)
from lsc_vision.application.analyze_frame import HandTrack
from lsc_vision.container import Container
from lsc_vision.infrastructure.async_inference import AsyncInferenceRunner, LatestOnlyQueue
from lsc_vision.infrastructure.captures import InvalidCaptureError
from lsc_vision.infrastructure.image_codec import InvalidImageError, decode_image

logger = logging.getLogger(__name__)

router = APIRouter()

ContainerDep = Annotated[Container, Depends(get_container)]
RunnerDep = Annotated[AsyncInferenceRunner, Depends(get_runner)]
ImageFile = Annotated[UploadFile, File(description="Imagen JPEG o PNG")]


@router.get("/api/health", response_model=schemas.HealthDTO)
async def health(container: ContainerDep) -> schemas.HealthDTO:
    return schemas.HealthDTO(status="ok", version=__version__, adapters=container.adapters)


@router.post("/api/analyze", response_model=schemas.FrameAnalysisDTO)
async def analyze(
    file: ImageFile, container: ContainerDep, runner: RunnerDep
) -> schemas.FrameAnalysisDTO:
    image = await read_image(file)
    analysis = await runner.run(container.analyze_frame.execute, image)
    return schemas.frame_analysis_dto(analysis)


@router.post("/api/segmentation/compare", response_model=schemas.SegmentationComparisonDTO)
async def compare_segmentation(
    file: ImageFile,
    container: ContainerDep,
    runner: RunnerDep,
    reference: str | None = None,
) -> schemas.SegmentationComparisonDTO:
    image = await read_image(file)
    try:
        comparison = await runner.run(container.compare_segmenters.execute, image, reference)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return schemas.comparison_dto(comparison)


@router.post("/api/scene/segment", response_model=schemas.SceneSegmentationDTO)
async def segment_scene(
    file: ImageFile, container: ContainerDep, runner: RunnerDep
) -> schemas.SceneSegmentationDTO:
    image = await read_image(file)
    segments = await runner.run(container.segment_scene.execute, image)
    return schemas.scene_dto(container.segment_scene.method, segments)


@router.get("/api/captures/{person}", response_model=schemas.CapturesDTO)
async def list_captures(person: str, container: ContainerDep) -> schemas.CapturesDTO:
    """Cuántas fotos propias (#19) tiene cada letra de esa persona."""
    try:
        counts = container.captures.counts(person)
    except InvalidCaptureError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return schemas.CapturesDTO(person=person, letters=counts)


@router.post(
    "/api/captures/{person}/{letter}",
    response_model=schemas.CaptureCountDTO,
    status_code=201,
)
async def save_capture(
    person: str, letter: str, file: ImageFile, container: ContainerDep, runner: RunnerDep
) -> schemas.CaptureCountDTO:
    """Guarda una foto en `data/propias/<persona>/<letra>/` (recorte del marco central)."""
    data = await file.read()
    try:
        count = await runner.run(container.captures.save, person, letter, data)
    except (InvalidCaptureError, InvalidImageError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return schemas.CaptureCountDTO(letter=letter, count=count)


@router.delete("/api/captures/{person}/{letter}/last", response_model=schemas.CaptureCountDTO)
async def delete_last_capture(
    person: str, letter: str, container: ContainerDep
) -> schemas.CaptureCountDTO:
    try:
        count = container.captures.delete_last(person, letter)
    except InvalidCaptureError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return schemas.CaptureCountDTO(letter=letter, count=count)


@router.websocket("/ws/recognize")
async def recognize_stream(
    websocket: WebSocket,
    container: Annotated[Container, Depends(ws_container)],
    runner: Annotated[AsyncInferenceRunner, Depends(ws_runner)],
) -> None:
    """Reconocimiento en vivo.

    El cliente envía frames JPEG en binario. Una tarea recibe frames y otra los procesa:
    si el modelo va más lento que la cámara, se descartan los frames viejos.
    """
    await websocket.accept()
    queue: LatestOnlyQueue[bytes] = LatestOnlyQueue()
    # Si el detector pierde la mano unos frames, se mantiene la última (#59).
    track = HandTrack(container.hold_frames)

    async def receive_frames() -> None:
        while True:
            queue.put_latest(await websocket.receive_bytes())

    async def process_frames() -> None:
        while True:
            frame = await queue.get()
            try:
                image = decode_image(frame)
            except InvalidImageError:
                await websocket.send_json({"error": "frame inválido"})
                continue
            analysis = await runner.run(container.analyze_frame.execute, image, track)
            dto = schemas.frame_analysis_dto(analysis, dropped_frames=queue.dropped)
            await websocket.send_text(dto.model_dump_json())

    receiver = asyncio.create_task(receive_frames())
    processor = asyncio.create_task(process_frames())
    try:
        done, _ = await asyncio.wait({receiver, processor}, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            exc = task.exception()
            if exc and not isinstance(exc, WebSocketDisconnect):
                logger.exception("Error en el stream de reconocimiento", exc_info=exc)
    finally:
        for task in (receiver, processor):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect):
                await task
