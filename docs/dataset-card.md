# Synthetic Dataset Card

## Purpose

The dataset exercises image ingestion, scene-aware splitting, multimodal training, evaluation, and API integration without using private workplace imagery. It is a software-engineering fixture, not evidence that visual food-safety auditing is solved.

## Composition

- Four generated labels: `compliant`, `spill`, `surface_residue`, and `obstruction`.
- Two related frames per scene to model a small video-like grouping problem.
- Three illustrative sensor values: temperature, humidity, and door-open duration.
- Default generation produces 256 images from 128 scenes.
- A deterministic seed supports repeatable tests and experiments.

## Splitting

Scenes, rather than individual frames, are assigned to train, validation, or test. The validator fails when one scene appears in more than one split.

## Limitations

The images are simple procedural graphics. Labels and sensor distributions are invented for technical demonstration and are not mapped to legislation, HACCP controls, microbiological risk, or a real audit standard. The dataset contains no people, real facilities, food products, or customer data.

