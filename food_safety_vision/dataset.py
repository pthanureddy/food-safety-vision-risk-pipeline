"""Manifest validation and PyTorch dataset loading."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .constants import CLASS_NAMES, SENSOR_CENTERS, SENSOR_FIELDS, SENSOR_SCALES, SPLITS


def read_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    path = Path(manifest_path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on manifest line {line_number}") from exc
    if not records:
        raise ValueError("Manifest contains no records")
    return records


def validate_manifest(manifest_path: str | Path, require_files: bool = True) -> dict[str, Any]:
    path = Path(manifest_path)
    root = path.parent
    records = read_manifest(path)
    required = {"image_id", "image_path", "label", "split", "scene_id", "sensor", "source"}
    errors: list[str] = []
    paths: set[str] = set()
    identifiers: set[str] = set()
    scene_splits: dict[str, set[str]] = defaultdict(set)

    for index, record in enumerate(records, start=1):
        missing = sorted(required - set(record))
        if missing:
            errors.append(f"record {index}: missing fields {', '.join(missing)}")
            continue
        if record["label"] not in CLASS_NAMES:
            errors.append(f"record {index}: unknown label {record['label']}")
        if record["split"] not in SPLITS:
            errors.append(f"record {index}: unknown split {record['split']}")
        if record["image_id"] in identifiers:
            errors.append(f"record {index}: duplicate image_id {record['image_id']}")
        identifiers.add(record["image_id"])
        if record["image_path"] in paths:
            errors.append(f"record {index}: duplicate image_path {record['image_path']}")
        paths.add(record["image_path"])
        scene_splits[record["scene_id"]].add(record["split"])
        sensor = record["sensor"]
        for field in SENSOR_FIELDS:
            if field not in sensor or not isinstance(sensor[field], (int, float)):
                errors.append(f"record {index}: invalid sensor field {field}")
        if require_files and not (root / record["image_path"]).is_file():
            errors.append(f"record {index}: missing image {record['image_path']}")

    leaking_scenes = sorted(scene for scene, splits in scene_splits.items() if len(splits) > 1)
    if leaking_scenes:
        errors.append(f"scene leakage across splits: {', '.join(leaking_scenes[:5])}")
    if errors:
        raise ValueError("Manifest validation failed:\n" + "\n".join(errors))

    return {
        "records": len(records),
        "scenes": len(scene_splits),
        "class_counts": dict(sorted(Counter(r["label"] for r in records).items())),
        "split_counts": dict(sorted(Counter(r["split"] for r in records).items())),
        "scene_leakage": 0,
    }


def image_to_tensor(image: Image.Image, image_size: int) -> torch.Tensor:
    converted = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    array = np.asarray(converted, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array.copy()).permute(2, 0, 1)
    return (tensor - 0.5) / 0.5


def normalize_sensors(sensor: dict[str, float]) -> torch.Tensor:
    values = [
        (float(sensor[field]) - center) / scale
        for field, center, scale in zip(SENSOR_FIELDS, SENSOR_CENTERS, SENSOR_SCALES, strict=True)
    ]
    return torch.tensor(values, dtype=torch.float32)


class ManifestDataset(Dataset[dict[str, Any]]):
    def __init__(self, manifest_path: str | Path, split: str, image_size: int = 64) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        self.image_size = image_size
        self.records = [record for record in read_manifest(self.manifest_path) if record["split"] == split]
        if not self.records:
            raise ValueError(f"No records found for split: {split}")
        self.class_to_index = {name: index for index, name in enumerate(CLASS_NAMES)}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        with Image.open(self.root / record["image_path"]) as image:
            image_tensor = image_to_tensor(image, self.image_size)
        return {
            "image": image_tensor,
            "sensors": normalize_sensors(record["sensor"]),
            "label": torch.tensor(self.class_to_index[record["label"]], dtype=torch.long),
            "scene_id": record["scene_id"],
            "image_id": record["image_id"],
        }

