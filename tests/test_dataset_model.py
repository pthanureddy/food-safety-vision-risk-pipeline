from __future__ import annotations

import torch

from food_safety_vision.constants import CLASS_NAMES, SENSOR_FIELDS
from food_safety_vision.dataset import ManifestDataset
from food_safety_vision.model import MultimodalRiskNet
from food_safety_vision.synthetic import generate_dataset
from food_safety_vision.training import classification_metrics


def test_dataset_returns_expected_tensor_shapes(tmp_path):
    generated = generate_dataset(tmp_path / "dataset", samples_per_class=8)
    dataset = ManifestDataset(generated["manifest"], "train", image_size=64)
    sample = dataset[0]
    assert sample["image"].shape == (3, 64, 64)
    assert sample["sensors"].shape == (len(SENSOR_FIELDS),)
    assert sample["label"].dtype == torch.long


def test_model_forward_shape():
    model = MultimodalRiskNet()
    logits = model(torch.zeros(3, 3, 64, 64), torch.zeros(3, len(SENSOR_FIELDS)))
    assert logits.shape == (3, len(CLASS_NAMES))


def test_classification_metrics_for_perfect_predictions():
    confusion = torch.eye(len(CLASS_NAMES), dtype=torch.int64) * 3
    metrics = classification_metrics(confusion)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert all(values["support"] == 3 for values in metrics["per_class"].values())

