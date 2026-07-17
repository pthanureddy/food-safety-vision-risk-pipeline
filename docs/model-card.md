# Model Card

## Model

`MultimodalRiskNet` combines a three-block convolutional image encoder with a small sensor multilayer perceptron. The fused representation predicts four synthetic review labels.

## Intended use

- Demonstrate dataset creation, preprocessing, CNN training, evaluation, API integration, and human review routing.
- Provide a reproducible discussion artifact for an AI/ML engineering portfolio.

## Out-of-scope use

- Food-safety, legal, employment, health, or compliance decisions.
- Claims about real-world accuracy, robustness, or regulatory coverage.
- Unattended automation.

## Evaluation

The training command records held-out accuracy, macro F1, per-class precision and recall, support, and a confusion matrix in `artifacts/metrics.json`. Results apply only to the generated test scenes. Scene grouping prevents adjacent synthetic frames from leaking across splits.

The verified reference run used 256 generated images from 128 scenes and reached 0.9177 macro F1 on 48 held-out synthetic frames. The confusion matrix shows three `obstruction` frames and one `spill` frame classified as `surface_residue`, which is a useful error-analysis target. This result is a pipeline check, not evidence of real-world food-safety performance.

## Risks and next steps

Generated visual patterns are far simpler than real facilities and can inflate metrics. A real study needs domain-expert annotation guidance, diverse sites and capture conditions, separate camera/site holdouts, false-negative analysis, calibration, subgroup review where relevant, drift monitoring, and a documented human override process.
