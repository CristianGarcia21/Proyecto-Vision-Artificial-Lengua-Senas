"""Dependencias inyectables de FastAPI."""

from __future__ import annotations

from fastapi import HTTPException, Request, UploadFile, WebSocket

from lsc_vision.container import Container
from lsc_vision.domain.models import Image
from lsc_vision.infrastructure.async_inference import AsyncInferenceRunner
from lsc_vision.infrastructure.image_codec import InvalidImageError, decode_image


def get_container(request: Request) -> Container:
    return request.app.state.container


def get_runner(request: Request) -> AsyncInferenceRunner:
    return request.app.state.runner


def ws_container(websocket: WebSocket) -> Container:
    return websocket.app.state.container


def ws_runner(websocket: WebSocket) -> AsyncInferenceRunner:
    return websocket.app.state.runner


async def read_image(file: UploadFile) -> Image:
    try:
        return decode_image(await file.read())
    except InvalidImageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
