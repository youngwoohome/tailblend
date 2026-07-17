#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from tailbon.sibling_release_predictor import (
    FEATURE_NAMES,
    _finite_sample_quantile,
    build_release_examples,
)
from tailbon.trace import load_trace_root

RUNTIME_FEATURE_COUNT = 19
RUNTIME_FEATURE_NAMES = FEATURE_NAMES[:RUNTIME_FEATURE_COUNT]


def comma_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


def request_index(group_id: str) -> int:
    return int(group_id.rsplit(":", 1)[1])


def validation_row(split_key: str, seed: int) -> bool:
    digest = hashlib.sha256(f"runtime:{seed}:{split_key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64) >= 0.80


def matrix(rows: list[object]) -> np.ndarray:
    return np.asarray(
        [row.features[:RUNTIME_FEATURE_COUNT] for row in rows],
        dtype=np.float64,
    )


def export_model(model: HistGradientBoostingRegressor) -> dict[str, object]:
    trees = []
    for iteration in model._predictors:
        if len(iteration) != 1:
            raise ValueError("Only scalar regression models are supported")
        nodes = iteration[0].nodes
        if np.any(nodes["is_categorical"]):
            raise ValueError("Categorical tree splits are unsupported")
        trees.append(
            [
                {
                    "value": float(node["value"]),
                    "feature": int(node["feature_idx"]),
                    "threshold": float(node["num_threshold"]),
                    "missing_left": bool(node["missing_go_to_left"]),
                    "left": int(node["left"]),
                    "right": int(node["right"]),
                    "leaf": bool(node["is_leaf"]),
                }
                for node in nodes
            ]
        )
    return {
        "baseline": float(model._baseline_prediction[0, 0]),
        "trees": trees,
    }


def predict_exported(exported: dict[str, object], features: tuple[float, ...]) -> float:
    prediction = float(exported["baseline"])
    for nodes in exported["trees"]:
        index = 0
        while not nodes[index]["leaf"]:
            node = nodes[index]
            value = features[node["feature"]]
            go_left = (
                node["missing_left"]
                if math.isnan(value)
                else value <= node["threshold"]
            )
            index = node["left"] if go_left else node["right"]
        prediction += nodes[index]["value"]
    return min(1.0, max(0.0, prediction))


def summarize(
    rows: list[object],
    predictions: list[float],
    lower_quantile: float,
) -> dict[str, float | int]:
    expected = [
        prediction * row.live_count for row, prediction in zip(rows, predictions)
    ]
    actual = [row.actual for row in rows]
    lowers = [
        max(
            0,
            min(
                row.live_count,
                math.floor(prediction - lower_quantile * math.sqrt(row.live_count)),
            ),
        )
        for row, prediction in zip(rows, expected)
    ]
    errors = [prediction - observed for prediction, observed in zip(expected, actual)]
    global_errors = [
        row.global_probability * row.live_count - observed
        for row, observed in zip(rows, actual)
    ]
    learned_mae = statistics.fmean(abs(error) for error in errors)
    global_mae = statistics.fmean(abs(error) for error in global_errors)
    return {
        "examples": len(rows),
        "mean_actual": statistics.fmean(actual),
        "mean_predicted": statistics.fmean(expected),
        "mae_count": learned_mae,
        "global_mae_count": global_mae,
        "mae_reduction_vs_global": 1.0 - learned_mae / global_mae,
        "p90_absolute_error": float(np.quantile(np.abs(errors), 0.90)),
        "lower_bound_safety": statistics.fmean(
            lower <= observed for lower, observed in zip(lowers, actual)
        ),
        "mean_safe_release_credit": statistics.fmean(lowers),
        "safe_release_capture": sum(
            min(lower, observed) for lower, observed in zip(lowers, actual)
        )
        / max(1, sum(actual)),
        "positive_credit_fraction": statistics.fmean(lower > 0 for lower in lowers),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a dependency-free sibling release model for vLLM."
    )
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--observed-counts", type=comma_ints, default=[4, 8, 16])
    parser.add_argument("--active-observed-counts", type=comma_ints, default=[4])
    parser.add_argument("--holdout-first-groups", type=int, default=8)
    parser.add_argument("--development-start-group", type=int)
    parser.add_argument("--block-size", type=int, default=544)
    parser.add_argument("--snapshot-stride", type=int, default=32)
    parser.add_argument("--coverage", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    development_start = (
        args.development_start_group
        if args.development_start_group is not None
        else args.holdout_first_groups
    )
    if development_start < args.holdout_first_groups:
        parser.error("--development-start-group must not overlap the holdout")
    if not set(args.active_observed_counts) <= set(args.observed_counts):
        parser.error("--active-observed-counts must be in --observed-counts")

    traces = load_trace_root(args.trace_root)
    examples, metadata = build_release_examples(
        traces,
        observed_counts=args.observed_counts,
        block_size=args.block_size,
        split_seed=args.seed,
        snapshot_stride=args.snapshot_stride,
    )
    holdout = [
        row
        for row in examples
        if request_index(row.group_id) < args.holdout_first_groups
    ]
    development = [
        row for row in examples if request_index(row.group_id) >= development_start
    ]
    excluded = [
        row
        for row in examples
        if args.holdout_first_groups <= request_index(row.group_id) < development_start
    ]
    training = [
        row for row in development if not validation_row(row.split_key, args.seed)
    ]
    validation = [
        row for row in development if validation_row(row.split_key, args.seed)
    ]
    if not training or not validation or not holdout:
        raise ValueError("Training, validation, and holdout must all be non-empty")

    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=15,
        min_samples_leaf=15,
        l2_regularization=2.0,
        random_state=args.seed,
    )
    model.fit(
        matrix(training),
        np.asarray([row.actual / row.live_count for row in training]),
    )
    exported = export_model(model)

    validation_predictions = np.clip(model.predict(matrix(validation)), 0, 1)
    lower_quantiles = {}
    for observed_count in args.observed_counts:
        selected = [
            index
            for index, row in enumerate(validation)
            if row.observed_count == observed_count
        ]
        scores = np.asarray(
            [
                (
                    validation_predictions[index] * validation[index].live_count
                    - validation[index].actual
                )
                / math.sqrt(validation[index].live_count)
                for index in selected
            ]
        )
        lower_quantiles[str(observed_count)] = _finite_sample_quantile(
            scores,
            args.coverage,
        )

    sklearn_predictions = np.clip(model.predict(matrix(holdout)), 0, 1)
    exported_predictions = np.asarray(
        [predict_exported(exported, row.features) for row in holdout]
    )
    maximum_export_error = float(
        np.max(np.abs(sklearn_predictions - exported_predictions))
    )
    if maximum_export_error > 1e-12:
        raise RuntimeError(f"Export mismatch: {maximum_export_error}")

    results = {}
    for observed_count in args.observed_counts:
        selected_rows = [row for row in holdout if row.observed_count == observed_count]
        predictions = [
            predict_exported(exported, row.features) for row in selected_rows
        ]
        results[str(observed_count)] = summarize(
            selected_rows,
            predictions,
            lower_quantiles[str(observed_count)],
        )

    artifact = {
        "format": "vllm_sibling_release_histgb_v1",
        "target": "completion_fraction_strictly_before_parent_next_boundary",
        "bon_n": traces[0].bon_n,
        "block_size": args.block_size,
        "coverage": args.coverage,
        "observed_counts": args.observed_counts,
        "active_observed_counts": args.active_observed_counts,
        "feature_names": RUNTIME_FEATURE_NAMES,
        "lower_conformal_quantiles_by_observed_count": lower_quantiles,
        **exported,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, separators=(",", ":")) + "\n")

    summary = {
        "format": "tailbon_runtime_release_model_training_v1",
        "artifact": str(args.output),
        "holdout_first_groups": args.holdout_first_groups,
        "development_start_group": development_start,
        "snapshot_stride": args.snapshot_stride,
        "coverage": args.coverage,
        "active_observed_counts": args.active_observed_counts,
        "split_examples": {
            "training": len(training),
            "validation": len(validation),
            "holdout": len(holdout),
            "excluded_for_pilot": len(excluded),
        },
        "split_groups": {
            "training": len({row.split_key for row in training}),
            "validation": len({row.split_key for row in validation}),
            "holdout": len({row.split_key for row in holdout}),
            "excluded_for_pilot": len({row.split_key for row in excluded}),
        },
        "maximum_export_prediction_error": maximum_export_error,
        "results": results,
        "trace_metadata": metadata,
    }
    summary_path = args.summary or args.output.with_name("summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
