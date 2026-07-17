# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Train multi-horizon branch-survival models for online TailBlend.

Each head predicts P(remaining_tokens > horizon) from features observed at one
pilot checkpoint. Length-capped samples are handled by the censoring logic in
``train_tail_blend_tail_predictor.make_label``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.train_tail_blend_tail_predictor import (
    feature_names_from_examples,
    fit_preprocessor,
    load_examples,
    row_metrics,
    score_examples,
    train_logistic,
)  # noqa: E402


def parse_int_csv(raw: str) -> list[int]:
    values = sorted({int(part.strip()) for part in raw.split(",") if part.strip()})
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("Expected positive comma-separated integers")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pilot-tokens", type=int, default=128)
    parser.add_argument("--horizons", default="256,512,1024,2048,4096")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--holdout-dataset")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.pilot_tokens <= 0:
        raise SystemExit("--pilot-tokens must be positive")
    horizons = parse_int_csv(args.horizons)
    heads: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    prediction_rows: dict[tuple[str, int, int], dict[str, Any]] = {}

    for head_index, horizon in enumerate(horizons):
        examples = load_examples(
            trace_root=args.trace_root,
            label_name="survive_horizon",
            horizon=horizon,
            test_fraction=args.test_fraction,
            holdout_dataset=args.holdout_dataset,
            checkpoint_tokens={args.pilot_tokens},
        )
        train_all = [example for example in examples if example.split == "train"]
        train_labeled = [example for example in train_all if example.label is not None]
        test_labeled = [
            example
            for example in examples
            if example.split == "test" and example.label is not None
        ]
        if not train_labeled or not test_labeled:
            raise SystemExit(
                f"Horizon {horizon} has insufficient labeled examples: "
                f"train={len(train_labeled)} test={len(test_labeled)}"
            )

        feature_names = feature_names_from_examples(examples)
        means, stds = fit_preprocessor(train_all, feature_names)
        weights, bias = train_logistic(
            train_labeled,
            feature_names,
            means,
            stds,
            epochs=args.epochs,
            lr=args.lr,
            l2=args.l2,
            seed=args.seed + head_index,
        )
        scored = score_examples(
            examples,
            feature_names,
            means,
            stds,
            weights,
            bias,
        )
        train_scored = [
            (example, score) for example, score in scored if example.split == "train"
        ]
        test_scored = [
            (example, score) for example, score in scored if example.split == "test"
        ]
        metrics[str(horizon)] = {
            "train": row_metrics(train_scored),
            "test": row_metrics(test_scored),
        }
        heads[str(horizon)] = {
            "feature_names": feature_names,
            "means": means,
            "stds": stds,
            "weights": {name: weight for name, weight in zip(feature_names, weights)},
            "bias": bias,
        }

        for example, score in scored:
            key = (example.dataset, example.request_index, example.branch_index)
            row = prediction_rows.setdefault(
                key,
                {
                    "split": example.split,
                    "dataset": example.dataset,
                    "request_index": example.request_index,
                    "branch_index": example.branch_index,
                    "generated_tokens": example.generated_tokens,
                    "target_tokens": example.target_tokens,
                    "finish_reason": example.finish_reason,
                },
            )
            row[f"survival_{horizon}"] = score

    model = {
        "type": "multi_horizon_logistic_survival",
        "pilot_tokens": args.pilot_tokens,
        "horizons": horizons,
        "heads": heads,
        "censoring": "right-censored length-cap labels are masked when unknown",
    }
    summary = {
        "trace_root": str(args.trace_root),
        "pilot_tokens": args.pilot_tokens,
        "horizons": horizons,
        "metrics": metrics,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "model.json").write_text(
        json.dumps(model, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    predictions_path = args.output_dir / "predictions.csv"
    fieldnames = [
        "split",
        "dataset",
        "request_index",
        "branch_index",
        "generated_tokens",
        "target_tokens",
        "finish_reason",
        *(f"survival_{horizon}" for horizon in horizons),
    ]
    with predictions_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key in sorted(prediction_rows):
            writer.writerow(prediction_rows[key])

    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Wrote model to {args.output_dir / 'model.json'}")
    print(f"Wrote predictions to {predictions_path}")


if __name__ == "__main__":
    main()
