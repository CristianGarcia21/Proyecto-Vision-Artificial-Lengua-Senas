"""Inferencia asíncrona.

El bucle de eventos (asyncio) recibe frames de la cámara sin bloquearse, mientras el modelo
corre en un hilo aparte. Si llegan frames más rápido de lo que el modelo procesa, solo se
conserva el más reciente: así la respuesta nunca se queda atrás del video en vivo.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import Executor
from functools import partial
from typing import Generic, TypeVar

T = TypeVar("T")
R = TypeVar("R")


class LatestOnlyQueue(Generic[T]):
    """Cola de capacidad 1 que reemplaza el elemento pendiente por el más nuevo."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[T] = asyncio.Queue(maxsize=1)
        self.dropped = 0

    def put_latest(self, item: T) -> None:
        if self._queue.full():
            self._queue.get_nowait()
            self.dropped += 1
        self._queue.put_nowait(item)

    async def get(self) -> T:
        return await self._queue.get()


class AsyncInferenceRunner:
    """Ejecuta funciones bloqueantes (inferencia de modelos) en un executor sin bloquear asyncio.

    Con un solo hilo (`max_workers=1`) se evita que varias peticiones compitan por la GPU.
    """

    def __init__(self, executor: Executor) -> None:
        self._executor = executor

    async def run(self, fn: Callable[..., R], *args: object) -> R:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, partial(fn, *args))
