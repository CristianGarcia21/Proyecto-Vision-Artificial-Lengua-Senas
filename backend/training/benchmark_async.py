"""Benchmark de inferencia síncrona contra asíncrona (#12).

Una cámara simulada entrega frames a ritmo fijo (`--camera-fps`) durante `--seconds`, y el
mismo pipeline de la API (`AnalyzeFrame`: detectar, clasificar, segmentar) los procesa de dos
formas:

- **sync**: un frame a la vez, en orden y bloqueante. Los frames que llegan mientras el modelo
  trabaja se acumulan; si el modelo es más lento que la cámara, la cola y la latencia crecen.
- **async**: como `/ws/recognize`. Una corrutina recibe frames en una `LatestOnlyQueue` y otra
  los procesa en un hilo (`AsyncInferenceRunner`); los frames viejos se descartan.

La latencia de un frame va desde que llega al sistema hasta que sale su resultado. En sync, un
frame llega cuando la cámara lo captura y espera en la cola si el modelo está ocupado.

Uso (desde `backend/`):

    python -m training.benchmark_async                                  # adaptadores fake
    python -m training.benchmark_async --detector center --classifier mobilenet --name real_gpu
    python -m training.benchmark_async --detector center --classifier mobilenet --cpu \\
        --threads 1 --name real_cpu1

Salida en `runs/benchmark_async/<name>/`: `results.json` y `latency.png`.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from lsc_vision.infrastructure.async_inference import AsyncInferenceRunner, LatestOnlyQueue

Infer = Callable[[np.ndarray], object]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass
class ModeResult:
    mode: str
    latencies_ms: list[float] = field(default_factory=list)
    timeline_s: list[float] = field(default_factory=list)  # cuándo salió cada resultado
    captured: int = 0  # frames que entregó la cámara
    dropped: int = 0  # descartados por la cola de último frame
    pending: int = 0  # capturados sin resultado al terminar (en cola o procesándose)
    seconds: float = 0.0


def summarize(result: ModeResult) -> dict:
    lat = np.asarray(result.latencies_ms, float)
    processed = len(lat)
    return {
        "captured": result.captured,
        "processed": processed,
        "dropped": result.dropped,
        "pending": result.pending,
        "fps": processed / result.seconds if result.seconds else 0.0,
        "latency_mean_ms": float(lat.mean()) if processed else None,
        "latency_p95_ms": float(np.percentile(lat, 95)) if processed else None,
        "latency_max_ms": float(lat.max()) if processed else None,
    }


def _captured(camera_fps: float, seconds: float) -> int:
    return math.ceil(seconds * camera_fps)


def run_sync(
    infer: Infer, frames: list[np.ndarray], camera_fps: float, seconds: float
) -> ModeResult:
    """Un frame a la vez, en orden (FIFO), bloqueante."""
    interval = 1 / camera_fps
    result = ModeResult("sync", captured=_captured(camera_fps, seconds), seconds=seconds)
    start = time.perf_counter()
    i = 0
    while i < result.captured:
        capture = i * interval  # cuándo la cámara entregó este frame
        now = time.perf_counter() - start
        if now >= seconds:
            break
        if capture > now:
            time.sleep(capture - now)  # el modelo va adelantado: espera el frame
        infer(frames[i % len(frames)])
        done = time.perf_counter() - start
        if done > seconds:
            break
        result.latencies_ms.append((done - capture) * 1000)
        result.timeline_s.append(done)
        i += 1
    result.pending = result.captured - len(result.latencies_ms)
    return result


def run_async(
    infer: Infer, frames: list[np.ndarray], camera_fps: float, seconds: float
) -> ModeResult:
    """Cola de último frame + hilo de inferencia, igual que `/ws/recognize`."""
    return asyncio.run(_run_async(infer, frames, camera_fps, seconds))


async def _run_async(
    infer: Infer, frames: list[np.ndarray], camera_fps: float, seconds: float
) -> ModeResult:
    interval = 1 / camera_fps
    result = ModeResult("async", captured=_captured(camera_fps, seconds), seconds=seconds)
    # La latencia cuenta desde que el frame entra a la cola. En la API el frame llega por
    # WebSocket; aquí lo entrega un asyncio.sleep, que en Windows se atrasa hasta ~15 ms y no
    # es parte del sistema que se mide.
    queue: LatestOnlyQueue[tuple[float, np.ndarray]] = LatestOnlyQueue()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="benchmark")
    runner = AsyncInferenceRunner(executor)
    start = time.perf_counter()

    async def camera() -> None:
        for i in range(result.captured):
            delay = start + i * interval - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            queue.put_latest((time.perf_counter() - start, frames[i % len(frames)]))

    async def model() -> None:
        while True:
            arrived, frame = await queue.get()
            await runner.run(infer, frame)
            done = time.perf_counter() - start
            if done > seconds:
                return
            result.latencies_ms.append((done - arrived) * 1000)
            result.timeline_s.append(done)

    consumer = asyncio.create_task(model())
    await camera()
    remaining = seconds - (time.perf_counter() - start)
    # Al terminar, el modelo queda esperando un frame nuevo: wait_for lo cancela.
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(consumer, timeout=max(remaining, 0) + 0.001)
    executor.shutdown(wait=True)
    result.dropped = queue.dropped
    result.pending = result.captured - len(result.latencies_ms) - result.dropped
    return result


def load_frames(source: Path, size: tuple[int, int] = (640, 480), limit: int = 300) -> list:
    """Frames de un video, o de las imágenes de una carpeta (recursivo), a `size` (ancho, alto)."""
    frames: list[np.ndarray] = []
    if source.is_file():
        capture = cv2.VideoCapture(str(source))
        while len(frames) < limit:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.resize(frame, size))
        capture.release()
    else:
        paths = sorted(p for p in source.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        frames = [cv2.resize(cv2.imread(str(p)), size) for p in paths[:limit]]
    if not frames:
        raise SystemExit(f"No se encontraron frames en {source}")
    return frames


def plot(
    results: dict[str, ModeResult], summaries: dict[str, dict], path: Path, title: str
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"sync": "#0b0b0c", "async": "#2346ff"}
    labels = {"sync": "Síncrono (FIFO bloqueante)", "async": "Asíncrono (último frame + hilo)"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2, 1]})
    for mode, r in results.items():
        left.plot(r.timeline_s, r.latencies_ms, color=colors[mode], label=labels[mode], lw=1.6)
    left.set_xlabel("Tiempo (s)")
    left.set_ylabel("Latencia por frame (ms)")
    left.legend(frameon=False)
    left.grid(alpha=0.25)

    modes = list(results)
    fps = [summaries[m]["fps"] for m in modes]
    bars = right.bar(
        [labels[m].split(" ")[0] for m in modes], fps, color=[colors[m] for m in modes]
    )
    right.bar_label(bars, fmt="%.1f FPS")
    right.set_ylabel("Resultados por segundo")
    right.grid(axis="y", alpha=0.25)
    for side in (left, right):
        side.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inferencia síncrona contra asíncrona")
    p.add_argument("--frames", type=Path, default=Path("data/propias/cristian"),
                   help="Video o carpeta de imágenes")  # fmt: skip
    p.add_argument("--camera-fps", type=float, default=30)
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--detector", default="fake")
    p.add_argument("--classifier", default="fake")
    p.add_argument("--segmenter", default="hsv", help="Segmentador de la mano, o 'none'")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--extra-ms", type=float, default=0,
                   help="Retardo artificial por frame (simula modelos más pesados)")  # fmt: skip
    p.add_argument("--cpu", action="store_true", help="Forzar CPU aunque haya GPU")
    p.add_argument("--threads", type=int, default=None, help="Hilos de PyTorch en CPU")
    p.add_argument("--name", default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args(argv)


def build_infer(args: argparse.Namespace) -> Infer:
    from lsc_vision.config import Settings
    from lsc_vision.container import build_container

    settings = Settings(
        _env_file=None,
        detector=args.detector,
        classifier=args.classifier,
        hand_segmenters=[] if args.segmenter == "none" else [args.segmenter],
        models_dir=args.models_dir,
        device="cpu" if args.cpu else None,
    )
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    analyze = build_container(settings).analyze_frame.execute
    extra = args.extra_ms / 1000

    def infer(frame: np.ndarray) -> object:
        out = analyze(frame)
        if extra:
            time.sleep(extra)
        return out

    return infer


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    frames = load_frames(args.frames)
    infer = build_infer(args)
    for frame in frames[:3]:  # calentamiento (GPU, cachés)
        infer(frame)
    t0 = time.perf_counter()
    for frame in frames[:10]:
        infer(frame)
    inference_ms = (time.perf_counter() - t0) / min(len(frames), 10) * 1000

    results = {
        "sync": run_sync(infer, frames, args.camera_fps, args.seconds),
        "async": run_async(infer, frames, args.camera_fps, args.seconds),
    }
    summaries = {mode: summarize(r) for mode, r in results.items()}

    name = args.name or f"{args.detector}_{args.classifier}"
    out = args.out or Path("runs/benchmark_async") / name
    out.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) for k, v in vars(args).items()}
    report = {
        "config": config,
        "inference_ms": inference_ms,
        "modes": summaries,
        "series": {
            m: {"t": r.timeline_s, "latency_ms": r.latencies_ms} for m, r in results.items()
        },
    }
    (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not args.no_plot:
        title = (
            f"{args.detector} + {args.classifier}{' (CPU)' if args.cpu else ''}: "
            f"inferencia {inference_ms:.0f} ms, cámara {args.camera_fps:.0f} FPS"
        )
        plot(results, summaries, out / "latency.png", title)

    print(f"Inferencia: {inference_ms:.1f} ms por frame | cámara {args.camera_fps:.0f} FPS")
    print(f"{'modo':6} {'FPS':>6} {'lat. media':>11} {'p95':>8} {'descart.':>9} {'pendient.':>10}")
    for mode, s in summaries.items():
        mean = f"{s['latency_mean_ms']:.0f} ms" if s["latency_mean_ms"] is not None else "-"
        p95 = f"{s['latency_p95_ms']:.0f} ms" if s["latency_p95_ms"] is not None else "-"
        print(f"{mode:6} {s['fps']:6.1f} {mean:>11} {p95:>8} {s['dropped']:9d} {s['pending']:10d}")
    print(f"Resultados en {out.resolve()}")
    return report


if __name__ == "__main__":
    main()
