"""Checkpoint-backed inference adapter."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .constants import CLASS_NAMES
from .dataset import image_to_tensor, normalize_sensors
from .training import load_checkpoint


class RiskPredictor:
    def __init__(self, checkpoint_path: str | Path, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.model, payload = load_checkpoint(checkpoint_path, device)
        self.image_size = int(payload["image_size"])

    @torch.no_grad()
    def predict(self, image_bytes: bytes, sensor: dict[str, float]) -> dict[str, Any]:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image_tensor = image_to_tensor(image, self.image_size).unsqueeze(0).to(self.device)
        sensor_tensor = normalize_sensors(sensor).unsqueeze(0).to(self.device)
        probabilities = torch.softmax(self.model(image_tensor, sensor_tensor), dim=1).squeeze(0).cpu()
        predicted_index = int(probabilities.argmax().item())
        confidence = float(probabilities[predicted_index].item())
        predicted_class = CLASS_NAMES[predicted_index]
        return {
            "predicted_class": predicted_class,
            "confidence": round(confidence, 4),
            "probabilities": {
                name: round(float(probabilities[index].item()), 4)
                for index, name in enumerate(CLASS_NAMES)
            },
            "needs_human_review": predicted_class != "compliant" or confidence < 0.80,
            "model_scope": "synthetic prototype only",
        }

