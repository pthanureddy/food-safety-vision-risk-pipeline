from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image

from food_safety_vision.api import create_app


class StubPredictor:
    def predict(self, image_bytes, sensor):
        assert image_bytes
        assert sensor["humidity_pct"] == 52.0
        return {
            "predicted_class": "spill",
            "confidence": 0.91,
            "probabilities": {"compliant": 0.03, "spill": 0.91, "surface_residue": 0.04, "obstruction": 0.02},
            "needs_human_review": True,
            "model_scope": "synthetic prototype only",
        }


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color=(180, 180, 180)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_endpoint():
    client = TestClient(create_app(StubPredictor()))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["scope"] == "synthetic-prototype"


def test_prediction_contract():
    client = TestClient(create_app(StubPredictor()))
    response = client.post(
        "/predict",
        files={"file": ("sample.png", _png_bytes(), "image/png")},
        data={"temperature_c": "4.5", "humidity_pct": "52", "door_open_seconds": "8"},
    )
    assert response.status_code == 200
    assert response.json()["predicted_class"] == "spill"
    assert response.json()["needs_human_review"] is True


def test_prediction_rejects_unsupported_media_type():
    client = TestClient(create_app(StubPredictor()))
    response = client.post(
        "/predict",
        files={"file": ("sample.txt", b"not an image", "text/plain")},
        data={"temperature_c": "4.5", "humidity_pct": "52", "door_open_seconds": "8"},
    )
    assert response.status_code == 415

