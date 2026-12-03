"""Fábrica de la aplicación FastAPI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from lsc_vision import __version__
from lsc_vision.api.routes import router
from lsc_vision.config import Settings, get_settings
from lsc_vision.container import build_container
from lsc_vision.infrastructure.async_inference import AsyncInferenceRunner


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        executor = ThreadPoolExecutor(
            max_workers=settings.inference_workers, thread_name_prefix="inference"
        )
        app.state.container = build_container(settings)
        app.state.runner = AsyncInferenceRunner(executor)
        try:
            yield
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(
        title="LSC Vision",
        description="Reconocedor del alfabeto dactilológico de la Lengua de Señas Colombiana",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app
