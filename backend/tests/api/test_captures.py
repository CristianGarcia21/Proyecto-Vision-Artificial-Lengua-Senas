import pytest
from fastapi.testclient import TestClient

from lsc_vision.api.app import create_app
from lsc_vision.config import Settings


@pytest.fixture
def captures_client(tmp_path):
    settings = Settings(
        _env_file=None, captures_dir=tmp_path / "propias", frames_dir=tmp_path / "escenas"
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _post(client, jpeg_bytes, person="ana", letter="A"):
    return client.post(
        f"/api/captures/{person}/{letter}",
        files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
    )


def test_save_capture_returns_new_count(captures_client, jpeg_bytes, tmp_path):
    response = _post(captures_client, jpeg_bytes)

    assert response.status_code == 201
    assert response.json() == {"letter": "A", "count": 1}
    assert len(list((tmp_path / "propias" / "ana" / "A").glob("*.jpg"))) == 1
    assert len(list((tmp_path / "escenas" / "ana" / "A").glob("*.jpg"))) == 1


def test_list_captures_gives_count_per_letter(captures_client, jpeg_bytes):
    _post(captures_client, jpeg_bytes, letter="B")
    _post(captures_client, jpeg_bytes, letter="B")

    body = captures_client.get("/api/captures/ana").json()

    assert body["person"] == "ana"
    assert body["letters"]["B"] == 2
    assert body["letters"]["A"] == 0
    assert len(body["letters"]) == 21


def test_delete_last_capture(captures_client, jpeg_bytes):
    _post(captures_client, jpeg_bytes)
    _post(captures_client, jpeg_bytes)

    response = captures_client.delete("/api/captures/ana/A/last")

    assert response.status_code == 200
    assert response.json() == {"letter": "A", "count": 1}


def test_delete_last_without_photos_is_404(captures_client):
    assert captures_client.delete("/api/captures/ana/A/last").status_code == 404


def test_invalid_letter_is_422(captures_client, jpeg_bytes):
    assert _post(captures_client, jpeg_bytes, letter="Z").status_code == 422


def test_invalid_person_is_422(captures_client, jpeg_bytes):
    assert _post(captures_client, jpeg_bytes, person="Ana%20M").status_code == 422


def test_invalid_image_is_422(captures_client):
    assert _post(captures_client, b"nada").status_code == 422
