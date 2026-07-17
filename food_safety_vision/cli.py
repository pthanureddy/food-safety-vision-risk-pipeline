"""Command-line workflow for generation, validation, training, and evaluation."""

from __future__ import annotations

import argparse
import json

from .dataset import validate_manifest
from .synthetic import generate_dataset
from .training import TrainConfig, evaluate_checkpoint, train_model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Food-safety vision risk prototype")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="Generate a synthetic dataset")
    generate.add_argument("--output", default="data/synthetic")
    generate.add_argument("--samples-per-class", type=int, default=64)
    generate.add_argument("--image-size", type=int, default=64)
    generate.add_argument("--seed", type=int, default=20260717)

    validate = commands.add_parser("validate", help="Validate a dataset manifest")
    validate.add_argument("--manifest", default="data/synthetic/manifest.jsonl")

    train = commands.add_parser("train", help="Train and evaluate the multimodal CNN")
    train.add_argument("--manifest", default="data/synthetic/manifest.jsonl")
    train.add_argument("--checkpoint", default="artifacts/model.pt")
    train.add_argument("--metrics", default="artifacts/metrics.json")
    train.add_argument("--epochs", type=int, default=12)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--learning-rate", type=float, default=0.001)
    train.add_argument("--image-size", type=int, default=64)
    train.add_argument("--seed", type=int, default=20260717)
    train.add_argument("--device", default="cpu")

    evaluate = commands.add_parser("evaluate", help="Evaluate a saved checkpoint")
    evaluate.add_argument("--manifest", default="data/synthetic/manifest.jsonl")
    evaluate.add_argument("--checkpoint", default="artifacts/model.pt")
    evaluate.add_argument("--split", choices=("train", "validation", "test"), default="test")
    evaluate.add_argument("--device", default="cpu")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "generate":
        result = generate_dataset(args.output, args.samples_per_class, args.image_size, args.seed)
    elif args.command == "validate":
        result = validate_manifest(args.manifest)
    elif args.command == "train":
        config = TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            image_size=args.image_size,
            seed=args.seed,
            device=args.device,
        )
        result = train_model(args.manifest, args.checkpoint, args.metrics, config)
    else:
        result = evaluate_checkpoint(args.manifest, args.checkpoint, args.split, device=args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

