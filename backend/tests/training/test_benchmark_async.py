import json
import time

import numpy as np
import pytest

from training.benchmark_async import (
    ModeResult,
    load_frames,
    main,
    run_async,
    run_sync,
    summarize,
)

FRAMES = [np.zeros((8, 8, 3), np.uint8)] * 5


def slow(ms: float):
    """Modelo falso que tarda `ms` milisegundos por frame."""

    def infer(_frame):
        time.sleep(ms / 1000)

    return infer


def test_summarize_reports_fps_latency_and_drops():
    result = ModeResult(
        mode="sync",
        latencies_ms=[10.0, 20.0, 30.0, 40.0],
        timeline_s=[0.1, 0.2, 0.3, 0.4],
        captured=10,
        dropped=2,
        pending=4,
        seconds=2.0,
    )
    s = summarize(result)
    assert s["processed"] == 4
    assert s["fps"] == pytest.approx(2.0)
    assert s["latency_mean_ms"] == pytest.approx(25.0)
    assert s["latency_p95_ms"] == pytest.approx(38.5)
    assert s["dropped"] == 2
    assert s["pending"] == 4


def test_sync_falls_behind_when_the_model_is_slower_than_the_camera():
    # Cámara a 50 FPS (20 ms) y modelo de 40 ms: la cola crece y la latencia también.
    result = run_sync(slow(40), FRAMES, camera_fps=50, seconds=0.8)
    assert result.dropped == 0
    assert result.pending > 0
    assert result.latencies_ms[-1] > result.latencies_ms[0] + 100


def test_sync_keeps_up_when_the_model_is_faster_than_the_camera():
    result = run_sync(slow(2), FRAMES, camera_fps=20, seconds=0.5)
    assert result.pending <= 1
    assert max(result.latencies_ms) < 40


def test_async_drops_old_frames_and_keeps_latency_bounded():
    result = run_async(slow(40), FRAMES, camera_fps=50, seconds=0.8)
    assert result.dropped > 0
    assert result.pending <= 2  # al cortar: uno procesándose y uno en la cola
    # Nunca espera más que un frame en cola: latencia ≈ inferencia + un poco.
    assert max(result.latencies_ms) < 40 * 3


def test_async_latency_counts_from_when_the_frame_arrives():
    # Con un modelo rápido, la latencia asíncrona ≈ inferencia: el retraso del temporizador de
    # la cámara simulada (asyncio.sleep, ~15 ms en Windows) no es parte del sistema.
    result = run_async(slow(2), FRAMES, camera_fps=20, seconds=0.6)
    assert result.dropped == 0
    assert sorted(result.latencies_ms)[len(result.latencies_ms) // 2] < 10


def test_load_frames_from_a_folder_of_images(tmp_path):
    import cv2

    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i}.jpg"), np.full((20, 30, 3), i * 50, np.uint8))
    frames = load_frames(tmp_path, size=(64, 48))
    assert len(frames) == 3
    assert frames[0].shape == (48, 64, 3)


def test_cli_writes_results_with_fake_adapters(tmp_path):
    import cv2

    src = tmp_path / "frames"
    src.mkdir()
    cv2.imwrite(str(src / "f.jpg"), np.full((40, 40, 3), 120, np.uint8))
    out = tmp_path / "out"

    main([
        "--frames", str(src), "--seconds", "0.3", "--camera-fps", "30",
        "--extra-ms", "5", "--out", str(out), "--no-plot",
    ])  # fmt: skip

    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert set(results["modes"]) == {"sync", "async"}
    assert results["config"]["classifier"] == "fake"
    assert results["modes"]["async"]["processed"] > 0
