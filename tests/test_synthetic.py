from __future__ import annotations

import json
from collections import Counter, defaultdict

import pytest

from food_safety_vision.constants import CLASS_NAMES
from food_safety_vision.dataset import read_manifest, validate_manifest
from food_safety_vision.synthetic import generate_dataset


def test_generation_is_balanced_and_scene_grouped(tmp_path):
    summary = generate_dataset(tmp_path / "dataset", samples_per_class=12, seed=7)
    records = read_manifest(summary["manifest"])
    assert summary["samples"] == 48
    assert Counter(record["label"] for record in records) == Counter({name: 12 for name in CLASS_NAMES})
    scene_splits = defaultdict(set)
    for record in records:
        scene_splits[record["scene_id"]].add(record["split"])
    assert all(len(splits) == 1 for splits in scene_splits.values())
    assert {record["split"] for record in records} == {"train", "validation", "test"}


def test_validation_reports_counts(tmp_path):
    generated = generate_dataset(tmp_path / "dataset", samples_per_class=8)
    summary = validate_manifest(generated["manifest"])
    assert summary["records"] == 32
    assert summary["scenes"] == 16
    assert summary["scene_leakage"] == 0


def test_validation_rejects_duplicate_path(tmp_path):
    generated = generate_dataset(tmp_path / "dataset", samples_per_class=8)
    manifest = tmp_path / "dataset" / "manifest.jsonl"
    records = read_manifest(manifest)
    records[1]["image_path"] = records[0]["image_path"]
    manifest.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate image_path"):
        validate_manifest(manifest)


def test_generation_rejects_odd_sample_count(tmp_path):
    with pytest.raises(ValueError, match="even number"):
        generate_dataset(tmp_path / "dataset", samples_per_class=7)

