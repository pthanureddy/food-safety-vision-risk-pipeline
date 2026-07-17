# Architecture

```text
Deterministic scene generator
  -> PNG frames + JSONL manifest + sensor context
  -> schema, file, label, and scene-leakage validation
  -> scene-grouped train / validation / test datasets
  -> compact image CNN + sensor MLP
  -> held-out metrics and checkpoint
  -> FastAPI prediction contract
  -> browser-based human review surface
```

## Design decisions

- Two adjacent frames are generated for each synthetic scene. Both frames stay in one split, preventing a near-duplicate frame from appearing in both training and evaluation.
- Image and sensor encoders remain separate until feature fusion. This makes the multimodal boundary explicit and allows later ablation studies.
- A prediction is routed to human review whenever the predicted class is not `compliant` or confidence is below 0.80. That is a product workflow rule, not a legal or food-safety threshold.
- The API reports all class probabilities and the model scope so a client does not silently treat the output as an authoritative audit result.

## Production extensions

Real deployment would require representative data collected under documented consent and retention policies, a food-safety expert-owned taxonomy, camera and site holdout sets, calibration, drift monitoring, access control, audit logging, model versioning, rollback, and a formal human escalation process.

