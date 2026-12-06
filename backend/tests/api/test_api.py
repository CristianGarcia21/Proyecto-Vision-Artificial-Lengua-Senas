def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["adapters"]["detector"] == "fake"


def test_analyze(client, jpeg_bytes):
    response = client.post("/api/analyze", files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")})
    assert response.status_code == 200
    body = response.json()
    assert body["width"] == 160
    assert len(body["hands"]) == 1
    assert body["hands"][0]["prediction"]["letter"]
    assert body["hands"][0]["mask"]["png_base64"]


def test_analyze_rejects_invalid_image(client):
    response = client.post("/api/analyze", files={"file": ("f.jpg", b"nada", "image/jpeg")})
    assert response.status_code == 422


def test_compare_segmentation(client, jpeg_bytes):
    response = client.post(
        "/api/segmentation/compare", files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")}
    )
    assert response.status_code == 200
    assert response.json()["iou_vs_reference"] == {"hsv": 1.0}


def test_compare_segmentation_with_chosen_reference(jpeg_bytes):
    # El selector de referencia del laboratorio (#13) usa el parámetro `reference`.
    from fastapi.testclient import TestClient

    from lsc_vision.api.app import create_app
    from lsc_vision.config import Settings

    settings = Settings(_env_file=None, hand_segmenters=["hsv", "fake"])
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/segmentation/compare?reference=fake",
            files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["reference"] == "fake"
    assert [m["method"] for m in body["masks"]] == ["hsv", "fake"]
    assert body["iou_vs_reference"]["fake"] == 1.0


def test_scene_segmentation(client, jpeg_bytes):
    response = client.post(
        "/api/scene/segment", files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")}
    )
    assert response.status_code == 200
    kinds = {s["kind"] for s in response.json()["segments"]}
    assert kinds == {"thing", "stuff"}


def test_websocket_stream(client, jpeg_bytes):
    with client.websocket_connect("/ws/recognize") as ws:
        ws.send_bytes(jpeg_bytes)
        body = ws.receive_json()
    assert body["width"] == 160
    assert len(body["hands"]) == 1


class ScriptedDetector:
    """Devuelve una mano solo en los frames que se le indican."""

    def __init__(self, script):
        self.script = list(script)

    def detect(self, image):
        from lsc_vision.domain.models import BoundingBox, HandDetection

        found = self.script.pop(0) if self.script else False
        return [HandDetection(BoundingBox(10, 10, 60, 60), 0.9)] if found else []


def test_websocket_holds_the_hand_when_the_detector_loses_it(monkeypatch, jpeg_bytes):
    # Cada conexión recuerda su última mano durante `hold_frames` frames (#59).
    from fastapi.testclient import TestClient

    from lsc_vision import container
    from lsc_vision.api.app import create_app
    from lsc_vision.config import Settings

    monkeypatch.setitem(
        container.DETECTORS, "scripted", lambda s: ScriptedDetector([True, False, False])
    )
    settings = Settings(_env_file=None, detector="scripted", hold_frames=1)
    counts = []
    app = create_app(settings)
    with TestClient(app) as client, client.websocket_connect("/ws/recognize") as ws:
        for _ in range(3):
            ws.send_bytes(jpeg_bytes)
            counts.append(len(ws.receive_json()["hands"]))
    assert counts == [1, 1, 0]
