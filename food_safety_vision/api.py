"""FastAPI integration surface for model inference and reviewer UI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import UnidentifiedImageError

from .predictor import RiskPredictor


class Predictor(Protocol):
    def predict(self, image_bytes: bytes, sensor: dict[str, float]) -> dict[str, Any]: ...


class LazyPredictor:
    def __init__(self) -> None:
        self._instance: RiskPredictor | None = None

    def predict(self, image_bytes: bytes, sensor: dict[str, float]) -> dict[str, Any]:
        if self._instance is None:
            checkpoint = os.environ.get("FOOD_SAFETY_MODEL_PATH", "artifacts/model.pt")
            if not Path(checkpoint).is_file():
                raise FileNotFoundError(
                    f"Model checkpoint not found at {checkpoint}. Generate data and train the model first."
                )
            self._instance = RiskPredictor(checkpoint)
        return self._instance.predict(image_bytes, sensor)


def create_app(predictor: Predictor | None = None) -> FastAPI:
    application = FastAPI(
        title="Food Safety Vision Risk Prototype",
        version="0.1.0",
        description="Synthetic multimodal model integration demo; not a compliance decision system.",
    )
    active_predictor = predictor or LazyPredictor()

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "scope": "synthetic-prototype"}

    @application.post("/predict")
    async def predict(
        file: UploadFile = File(...),
        temperature_c: float = Form(...),
        humidity_pct: float = Form(...),
        door_open_seconds: float = Form(...),
    ) -> dict[str, Any]:
        if file.content_type not in {"image/png", "image/jpeg"}:
            raise HTTPException(status_code=415, detail="Only PNG and JPEG images are accepted")
        if not (-30 <= temperature_c <= 100):
            raise HTTPException(status_code=422, detail="temperature_c is outside the accepted demo range")
        if not (0 <= humidity_pct <= 100):
            raise HTTPException(status_code=422, detail="humidity_pct must be between 0 and 100")
        if not (0 <= door_open_seconds <= 3600):
            raise HTTPException(status_code=422, detail="door_open_seconds must be between 0 and 3600")
        image_bytes = await file.read()
        if len(image_bytes) > 5 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image exceeds the 5 MB demo limit")
        sensor = {
            "temperature_c": temperature_c,
            "humidity_pct": humidity_pct,
            "door_open_seconds": door_open_seconds,
        }
        try:
            return active_predictor.predict(image_bytes, sensor)
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=422, detail="Uploaded file is not a valid image") from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    ui_directory = Path(__file__).resolve().parent.parent / "review_ui"
    if ui_directory.is_dir():
        application.mount("/ui", StaticFiles(directory=ui_directory, html=True), name="review-ui")
    return application


app = create_app()

