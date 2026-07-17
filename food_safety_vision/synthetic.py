"""Generate a deterministic synthetic inspection dataset.

The generated scenes are visual stand-ins for pipeline development. They do not
represent real kitchens, food products, or validated compliance conditions.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .constants import CLASS_NAMES


def _scene_splits(scene_count: int, rng: random.Random) -> dict[int, str]:
    if scene_count < 3:
        raise ValueError("At least three scenes per class are required")
    ordered = list(range(scene_count))
    rng.shuffle(ordered)
    train_count = max(1, int(scene_count * 0.70))
    validation_count = max(1, int(scene_count * 0.15))
    if train_count + validation_count >= scene_count:
        train_count = scene_count - 2
        validation_count = 1
    mapping: dict[int, str] = {}
    for position, scene_index in enumerate(ordered):
        if position < train_count:
            mapping[scene_index] = "train"
        elif position < train_count + validation_count:
            mapping[scene_index] = "validation"
        else:
            mapping[scene_index] = "test"
    return mapping


def _surface_image(
    label: str,
    image_size: int,
    scene_seed: int,
    frame_index: int,
) -> Image.Image:
    scene_rng = random.Random(scene_seed)
    frame_rng = np.random.default_rng(scene_seed + frame_index * 7919)
    base_level = scene_rng.randint(154, 202)
    surface = np.full((image_size, image_size, 3), base_level, dtype=np.float32)
    surface += frame_rng.normal(0, 7, surface.shape)
    surface = np.clip(surface, 0, 255).astype(np.uint8)
    image = Image.fromarray(surface, mode="RGB")
    draw = ImageDraw.Draw(image)

    margin = max(5, image_size // 10)
    draw.rounded_rectangle(
        (margin, margin, image_size - margin, image_size - margin),
        radius=max(2, image_size // 18),
        outline=(224, 232, 235),
        width=max(1, image_size // 32),
    )
    # A neutral inspection marker appears in every class.
    marker_x = scene_rng.randint(margin + 5, image_size // 2)
    marker_y = scene_rng.randint(margin + 5, image_size - margin - 6)
    draw.ellipse((marker_x - 3, marker_y - 3, marker_x + 3, marker_y + 3), fill=(92, 132, 148))

    jitter_x = int(frame_rng.integers(-1, 2))
    jitter_y = int(frame_rng.integers(-1, 2))
    if label == "spill":
        cx = scene_rng.randint(image_size // 3, image_size * 2 // 3) + jitter_x
        cy = scene_rng.randint(image_size // 3, image_size * 2 // 3) + jitter_y
        radius_x = scene_rng.randint(image_size // 9, image_size // 6)
        radius_y = scene_rng.randint(image_size // 12, image_size // 7)
        color = (scene_rng.randint(142, 196), scene_rng.randint(45, 88), scene_rng.randint(25, 58))
        draw.ellipse((cx - radius_x, cy - radius_y, cx + radius_x, cy + radius_y), fill=color)
        for _ in range(4):
            dx = scene_rng.randint(-radius_x - 8, radius_x + 8)
            dy = scene_rng.randint(-radius_y - 8, radius_y + 8)
            r = scene_rng.randint(1, 3)
            draw.ellipse((cx + dx - r, cy + dy - r, cx + dx + r, cy + dy + r), fill=color)
    elif label == "surface_residue":
        for _ in range(scene_rng.randint(12, 21)):
            x = scene_rng.randint(margin + 3, image_size - margin - 3) + jitter_x
            y = scene_rng.randint(margin + 3, image_size - margin - 3) + jitter_y
            r = scene_rng.randint(1, 3)
            shade = scene_rng.randint(55, 105)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(shade, shade - 8, max(15, shade - 18)))
        x1 = scene_rng.randint(margin, image_size // 2)
        y1 = scene_rng.randint(margin, image_size - margin)
        draw.line((x1, y1, x1 + image_size // 4, y1 + scene_rng.randint(-6, 6)), fill=(96, 82, 60), width=2)
    elif label == "obstruction":
        x1 = scene_rng.randint(image_size // 4, image_size // 2) + jitter_x
        y1 = scene_rng.randint(image_size // 4, image_size // 2) + jitter_y
        width = scene_rng.randint(image_size // 4, image_size // 3)
        height = scene_rng.randint(image_size // 5, image_size // 3)
        draw.rounded_rectangle((x1, y1, x1 + width, y1 + height), radius=3, fill=(42, 58, 66))
        draw.line((x1 + 3, y1 + height - 3, x1 + width - 3, y1 + 3), fill=(224, 178, 58), width=3)
    elif label != "compliant":
        raise ValueError(f"Unsupported label: {label}")
    return image


def _sensor_values(label: str, scene_seed: int, frame_index: int) -> dict[str, float]:
    rng = random.Random(scene_seed + frame_index * 101)
    priors = {
        "compliant": (4.1, 47.0, 7.0),
        "spill": (5.8, 68.0, 16.0),
        "surface_residue": (6.8, 61.0, 22.0),
        "obstruction": (5.3, 55.0, 43.0),
    }
    temperature, humidity, door_open = priors[label]
    return {
        "temperature_c": round(temperature + rng.gauss(0, 1.25), 2),
        "humidity_pct": round(humidity + rng.gauss(0, 7.0), 2),
        "door_open_seconds": round(max(0.0, door_open + rng.gauss(0, 8.0)), 2),
    }


def generate_dataset(
    output_dir: str | Path,
    samples_per_class: int = 64,
    image_size: int = 64,
    seed: int = 20260717,
) -> dict[str, Any]:
    """Generate images and a JSONL manifest with scene-grouped splits."""
    if samples_per_class < 6 or samples_per_class % 2:
        raise ValueError("samples_per_class must be an even number of at least 6")
    if image_size < 32:
        raise ValueError("image_size must be at least 32")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    scenes_per_class = samples_per_class // 2

    for class_index, label in enumerate(CLASS_NAMES):
        split_rng = random.Random(seed + class_index * 1009)
        split_by_scene = _scene_splits(scenes_per_class, split_rng)
        for scene_index in range(scenes_per_class):
            scene_id = f"{label}-scene-{scene_index:03d}"
            split = split_by_scene[scene_index]
            scene_seed = seed + class_index * 100_000 + scene_index * 1_003
            for frame_index in range(2):
                image_id = f"{scene_id}-frame-{frame_index}"
                relative_path = Path("images") / split / label / f"{image_id}.png"
                absolute_path = root / relative_path
                absolute_path.parent.mkdir(parents=True, exist_ok=True)
                image = _surface_image(label, image_size, scene_seed, frame_index)
                image.save(absolute_path, format="PNG", optimize=True)
                records.append(
                    {
                        "image_id": image_id,
                        "image_path": relative_path.as_posix(),
                        "label": label,
                        "split": split,
                        "scene_id": scene_id,
                        "frame_index": frame_index,
                        "sensor": _sensor_values(label, scene_seed, frame_index),
                        "source": "deterministic_synthetic_generator_v1",
                    }
                )

    manifest_path = root / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    split_counts = {split: sum(r["split"] == split for r in records) for split in ("train", "validation", "test")}
    return {
        "manifest": str(manifest_path),
        "samples": len(records),
        "scenes": len(CLASS_NAMES) * scenes_per_class,
        "class_count": len(CLASS_NAMES),
        "split_counts": split_counts,
    }

