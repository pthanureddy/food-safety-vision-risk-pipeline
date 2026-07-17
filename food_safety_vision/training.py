"""Training and evaluation routines."""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .constants import CLASS_NAMES, SENSOR_FIELDS
from .dataset import ManifestDataset, validate_manifest
from .model import MultimodalRiskNet


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 12
    batch_size: int = 32
    learning_rate: float = 0.001
    image_size: int = 64
    seed: int = 20260717
    device: str = "cpu"


def set_reproducible(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    torch.use_deterministic_algorithms(True, warn_only=True)


def classification_metrics(confusion: torch.Tensor) -> dict[str, Any]:
    matrix = confusion.to(torch.float64)
    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    for index, name in enumerate(CLASS_NAMES):
        true_positive = matrix[index, index].item()
        false_positive = matrix[:, index].sum().item() - true_positive
        false_negative = matrix[index, :].sum().item() - true_positive
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_class[name] = {
            "support": int(matrix[index, :].sum().item()),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
    total = matrix.sum().item()
    accuracy = matrix.diag().sum().item() / total if total else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(sum(f1_values) / len(f1_values), 4),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    confusion = torch.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=torch.int64)
    for batch in loader:
        logits = model(batch["image"].to(device), batch["sensors"].to(device))
        predictions = logits.argmax(dim=1).cpu()
        labels = batch["label"].cpu()
        for actual, predicted in zip(labels, predictions, strict=True):
            confusion[int(actual), int(predicted)] += 1
    return classification_metrics(confusion)


def _loader(dataset: ManifestDataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, generator=generator)


def train_model(
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    metrics_path: str | Path,
    config: TrainConfig | None = None,
) -> dict[str, Any]:
    config = config or TrainConfig()
    if config.epochs < 1:
        raise ValueError("epochs must be at least 1")
    set_reproducible(config.seed)
    dataset_summary = validate_manifest(manifest_path)
    device = torch.device(config.device)

    training_data = ManifestDataset(manifest_path, "train", config.image_size)
    validation_data = ManifestDataset(manifest_path, "validation", config.image_size)
    test_data = ManifestDataset(manifest_path, "test", config.image_size)
    training_loader = _loader(training_data, config.batch_size, True, config.seed)
    validation_loader = _loader(validation_data, config.batch_size, False, config.seed)
    test_loader = _loader(test_data, config.batch_size, False, config.seed)

    model = MultimodalRiskNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_function = nn.CrossEntropyLoss()
    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []
    best_macro_f1 = -1.0

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        examples = 0
        for batch in training_loader:
            images = batch["image"].to(device)
            sensors = batch["sensors"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images, sensors)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            examples += labels.size(0)
        validation_metrics = evaluate_model(model, validation_loader, device)
        epoch_summary = {
            "epoch": epoch,
            "train_loss": round(running_loss / examples, 6),
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
        }
        history.append(epoch_summary)
        if float(validation_metrics["macro_f1"]) >= best_macro_f1:
            best_macro_f1 = float(validation_metrics["macro_f1"])
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "class_names": list(CLASS_NAMES),
                    "sensor_fields": list(SENSOR_FIELDS),
                    "image_size": config.image_size,
                    "selected_epoch": epoch,
                },
                checkpoint,
            )

    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state"])
    test_metrics = evaluate_model(model, test_loader, device)
    result = {
        "scope": "synthetic portfolio prototype; not a validated food-safety system",
        "dataset": dataset_summary,
        "config": asdict(config),
        "selected_epoch": int(saved["selected_epoch"]),
        "history": history,
        "test": test_metrics,
    }
    metrics = Path(metrics_path)
    metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def load_checkpoint(checkpoint_path: str | Path, device: str = "cpu") -> tuple[MultimodalRiskNet, dict[str, Any]]:
    payload = torch.load(Path(checkpoint_path), map_location=device, weights_only=True)
    if tuple(payload["class_names"]) != CLASS_NAMES or tuple(payload["sensor_fields"]) != SENSOR_FIELDS:
        raise ValueError("Checkpoint schema does not match the application schema")
    model = MultimodalRiskNet()
    model.load_state_dict(payload["model_state"])
    model.to(torch.device(device)).eval()
    return model, payload


def evaluate_checkpoint(
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    split: str = "test",
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    model, payload = load_checkpoint(checkpoint_path, device)
    dataset = ManifestDataset(manifest_path, split, int(payload["image_size"]))
    loader = _loader(dataset, batch_size, False, 0)
    return evaluate_model(model, loader, torch.device(device))

