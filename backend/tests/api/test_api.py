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
