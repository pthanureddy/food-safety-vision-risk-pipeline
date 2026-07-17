# Food Safety Vision Risk Pipeline

A reproducible AI/ML portfolio prototype for a visual inspection workflow. It generates a synthetic, video-like image dataset with sensor context, trains a compact PyTorch convolutional neural network, records held-out evaluation metrics, exposes predictions through FastAPI, and provides a small human-review interface.

The project is intentionally honest about scope: generated images are useful for testing an engineering pipeline, but they do not demonstrate real food-safety accuracy and must not be used for compliance decisions.

## What is implemented

- Deterministic generation of four synthetic visual review classes.
- Two related frames per scene, with scene-grouped train, validation, and test splits.
- Manifest validation for schema, files, labels, sensor fields, duplicates, and split leakage.
- Image preprocessing plus normalization of temperature, humidity, and door-open context.
- Multimodal neural network with a CNN image encoder and sensor MLP.
- Accuracy, macro F1, per-class precision/recall, support, and confusion-matrix reporting.
- FastAPI `/predict` contract with file and range validation.
- Human-review routing rule and browser UI at `/ui/`.
- Unit, API, training, and end-to-end CI tests.
- Dataset card, model card, architecture notes, Dockerfile, and GitHub Actions.

## Architecture

```text
Synthetic images + sensor context
  -> validated JSONL manifest
  -> scene-grouped data loaders
  -> CNN image features + sensor MLP features
  -> fused four-class prediction
  -> metrics + checkpoint
  -> FastAPI -> human review UI
```

See [architecture](docs/architecture.md), [dataset card](docs/dataset-card.md), and [model card](docs/model-card.md).

## Setup

Python 3.10 or newer is required. The commands below install the CPU-only PyTorch wheel, which is sufficient for this compact model.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.13.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

On Linux or macOS, activate with `source .venv/bin/activate`.

## Generate and validate data

```powershell
python -m food_safety_vision.cli generate --output data/synthetic --samples-per-class 64
python -m food_safety_vision.cli validate --manifest data/synthetic/manifest.jsonl
```

The default dataset contains 256 PNG images from 128 synthetic scenes. Each scene has two related frames. The validator ensures that both frames remain in the same split.

## Train and evaluate

```powershell
python -m food_safety_vision.cli train `
  --manifest data/synthetic/manifest.jsonl `
  --checkpoint artifacts/model.pt `
  --metrics artifacts/metrics.json `
  --epochs 12

python -m food_safety_vision.cli evaluate `
  --manifest data/synthetic/manifest.jsonl `
  --checkpoint artifacts/model.pt
```

Metrics are meaningful only for generated scenes. They are saved to `artifacts/metrics.json` with the run configuration and selected epoch.

### Verified reference run

The checked-in `artifacts/metrics.json` records a deterministic local run on 17 July 2026:

- 256 images from 128 synthetic scenes, split into 176 train, 32 validation, and 48 test frames.
- Zero scenes shared across data splits.
- 0.9167 test accuracy and 0.9177 test macro F1 after 12 CPU training epochs.
- 11 unit and integration tests passing.

These results describe only the generated test scenes and are not estimates of performance in real food facilities.

## Run the API and review UI

```powershell
$env:FOOD_SAFETY_MODEL_PATH = "artifacts/model.pt"
uvicorn food_safety_vision.api:app --reload
```

Open `http://localhost:8000/ui/`, or call the API directly:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@sample.png" \
  -F "temperature_c=4.5" \
  -F "humidity_pct=52" \
  -F "door_open_seconds=8"
```

The response includes the predicted synthetic class, confidence, all class probabilities, a `needs_human_review` flag, and an explicit model-scope notice.

## Tests

```powershell
python -m pytest
```

GitHub Actions also generates a fresh dataset, validates it, trains one epoch, evaluates the checkpoint, and exercises the same command-line path used locally.

## Repository structure

```text
food_safety_vision/  data generation, validation, model, training, API, CLI
tests/               unit and integration tests
review_ui/           user-facing review prototype
docs/                architecture, dataset card, and model card
artifacts/           generated metrics; checkpoints are ignored
.github/workflows/   test and end-to-end CI
```

## Limitations and responsible use

- Images are procedural graphics, not real food, facilities, or audit evidence.
- Sensor distributions and labels are illustrative and not regulatory thresholds.
- High synthetic test performance would not imply real-world performance.
- A production study would require domain experts, representative multi-site data, camera/site holdouts, false-negative analysis, calibration, privacy controls, drift monitoring, model versioning, and a formal human override process.
- The prototype must not automate or replace a qualified food-safety audit.

## License

MIT
