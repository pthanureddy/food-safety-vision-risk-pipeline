from __future__ import annotations

from food_safety_vision.synthetic import generate_dataset
from food_safety_vision.training import TrainConfig, evaluate_checkpoint, train_model


def test_one_epoch_training_and_checkpoint_evaluation(tmp_path):
    generated = generate_dataset(tmp_path / "dataset", samples_per_class=8, seed=13)
    checkpoint = tmp_path / "artifacts" / "model.pt"
    metrics_path = tmp_path / "artifacts" / "metrics.json"
    result = train_model(
        generated["manifest"],
        checkpoint,
        metrics_path,
        TrainConfig(epochs=1, batch_size=8, seed=13),
    )
    assert checkpoint.is_file()
    assert metrics_path.is_file()
    assert 0.0 <= result["test"]["macro_f1"] <= 1.0
    evaluated = evaluate_checkpoint(generated["manifest"], checkpoint)
    assert evaluated["confusion_matrix"] == result["test"]["confusion_matrix"]

