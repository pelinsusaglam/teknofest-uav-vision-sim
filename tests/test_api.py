"""Integration tests for the FastAPI simulation server and client roundtrip."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.client import SimulationClient
from app.server import create_app
from app.vision import SimulatedObjectDetector

SAMPLE_IMAGES_DIR = Path(__file__).resolve().parent.parent / "static" / "images"


class _TestClientSessionAdapter:
    """Adapts FastAPI TestClient to the requests.Session subset used by SimulationClient."""

    def __init__(self, test_client: TestClient) -> None:
        self._client = test_client

    def get(self, url: str, timeout: float = 10.0):  # noqa: ARG002
        return self._client.get(url)

    def post(self, url: str, json=None, timeout: float = 10.0):  # noqa: ARG002
        return self._client.post(url, json=json)


def test_health_and_frame_pagination_with_wrap_around() -> None:
    app = create_app(images_dir=SAMPLE_IMAGES_DIR, loop_frames=True, seed=7)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["available_frames"] == 13
    assert body["current_index"] == 0

    served_names = []
    for _ in range(14):
        resp = client.get("/api/v1/frames/next")
        assert resp.status_code == 200
        served_names.append(resp.json()["image_name"])

    assert served_names[0] == "00000001.jpg"
    assert served_names[12] == "00000013.jpg"
    assert served_names[13] == "00000001.jpg"


def test_non_looping_server_returns_404_after_exhaustion() -> None:
    app = create_app(images_dir=SAMPLE_IMAGES_DIR, loop_frames=False, seed=1)
    client = TestClient(app)

    for _ in range(13):
        assert client.get("/api/v1/frames/next").status_code == 200

    exhausted = client.get("/api/v1/frames/next")
    assert exhausted.status_code == 404


def test_end_to_end_client_server_roundtrip() -> None:
    app = create_app(images_dir=SAMPLE_IMAGES_DIR, loop_frames=False, seed=123)
    test_client = TestClient(app)

    sim_client = SimulationClient(
        base_url="http://testserver",
        detector=SimulatedObjectDetector(),
        user_id="pytest-team",
        session=_TestClientSessionAdapter(test_client),  # type: ignore[arg-type]
    )

    processed_count = sim_client.run(max_frames=3, interval=0.0)
    assert processed_count == 3

    predictions_resp = test_client.get("/api/v1/predictions")
    assert predictions_resp.status_code == 200
    predictions = predictions_resp.json()

    assert len(predictions) == 3
    assert predictions[0]["frame_id"] == 1
    assert predictions[0]["image_name"] == "00000001.jpg"
    assert predictions[0]["user"] == "pytest-team"
    assert len(predictions[0]["detected_objects"]) == 3
    assert len(predictions[0]["detected_translations"]) == 1

    reset_resp = test_client.post("/api/v1/reset")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["current_index"] == 0
    assert reset_resp.json()["predictions_recorded"] == 0
