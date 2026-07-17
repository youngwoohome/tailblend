#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fit a replay-specific vLLM decode-step latency model for oracle MPC."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FEATURE_NAMES = (
    "bias",
    "width",
    "width_sq",
    "kv_usage",
    "kv_usage_sq",
    "context_mean",
    "context_p90",
    "context_max",
    "boundary_per_request",
    "new_blocks_per_request",
    "running",
    "waiting",
    "width_x_context",
    "width_x_kv",
    "context_x_kv",
)


def features(row: dict[str, str]) -> list[float]:
    width_raw = float(row["hybrid_decode_scheduled"] or 0.0)
    width = width_raw / 512.0
    kv_usage = float(row["kv_cache_usage"] or 0.0)
    context_mean = float(row["hybrid_decode_context_mean"] or 0.0) / 16384.0
    context_p90 = float(row["hybrid_decode_context_p90"] or 0.0) / 16384.0
    context_max = float(row["hybrid_decode_context_max"] or 0.0) / 16384.0
    boundary = float(row["hybrid_boundary_attempted"] or 0.0) / max(1.0, width_raw)
    new_blocks = float(row["hybrid_decode_new_cache_blocks"] or 0.0) / max(
        1.0, width_raw
    )
    running = float(row["running"] or 0.0) / 512.0
    waiting = float(row["waiting"] or 0.0) / 1024.0
    return [
        1.0,
        width,
        width * width,
        kv_usage,
        kv_usage * kv_usage,
        context_mean,
        context_p90,
        context_max,
        boundary,
        new_blocks,
        running,
        waiting,
        width * context_mean,
        width * kv_usage,
        context_mean * kv_usage,
    ]


def load_file(path: Path, stride: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bins: dict[tuple[int, int, int], tuple[list[list[float]], list[float]]] = {}
    with path.open(newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            width = float(row["hybrid_decode_scheduled"] or 0.0)
            context = float(row.get("hybrid_decode_context_mean") or 0.0)
            latency = float(row["engine_step_s"] or 0.0)
            failures = int(row["hybrid_decode_allocation_failures"] or 0)
            if (
                index % stride
                or width <= 0.0
                or context <= 0.0
                or not 0.0 < latency < 0.5
                or failures
            ):
                continue
            key = (
                round(width / 16.0) * 16,
                round(context / 512.0) * 512,
                round(float(row["kv_cache_usage"] or 0.0) / 0.05),
            )
            x_rows, y_rows = bins.setdefault(key, ([], []))
            x_rows.append(features(row))
            y_rows.append(latency)
    x = np.asarray([np.mean(x_rows, axis=0) for x_rows, _ in bins.values()])
    y = np.asarray([np.mean(y_rows) for _, y_rows in bins.values()])
    weights = np.asarray([len(y_rows) for _, y_rows in bins.values()])
    return x, y, weights


def fit(x: np.ndarray, y: np.ndarray, weights: np.ndarray, ridge: float) -> np.ndarray:
    root_weights = np.sqrt(weights)
    weighted_x = x * root_weights[:, None]
    weighted_y = y * root_weights
    regularizer = ridge * np.eye(x.shape[1])
    regularizer[0, 0] = 0.0
    return np.linalg.solve(
        weighted_x.T @ weighted_x + regularizer,
        weighted_x.T @ weighted_y,
    )


def metrics(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    coefficients: np.ndarray,
) -> dict[str, float]:
    prediction = x @ coefficients
    error = prediction - y
    mean_y = np.average(y, weights=weights)
    denominator = np.sum(weights * (y - mean_y) ** 2)
    return {
        "bins": int(len(y)),
        "steps": int(np.sum(weights)),
        "mean_step_ms": float(mean_y * 1000.0),
        "weighted_mae_ms": float(np.average(np.abs(error), weights=weights) * 1000.0),
        "policy_mean_error_ms": float(
            (np.average(prediction, weights=weights) - mean_y) * 1000.0
        ),
        "weighted_r2": float(
            1.0 - np.sum(weights * error**2) / max(1e-12, denominator)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--max-weighted-mae-ms", type=float, default=6.0)
    parser.add_argument("--max-policy-mean-error-ms", type=float, default=3.0)
    args = parser.parse_args()

    paths = sorted(args.input_root.glob("*.scheduler.csv"))
    if len(paths) < 3:
        raise RuntimeError(
            f"Expected at least three scheduler CSV files under {args.input_root}"
        )
    datasets = [(path, *load_file(path, args.stride)) for path in paths]
    if any(not len(y) for _, _, y, _ in datasets):
        raise RuntimeError(
            "At least one calibration file contains no usable context rows"
        )

    folds = {}
    dynamic_datasets = [item for item in datasets if item[0].stem != "fcfs.scheduler"]
    for heldout, test_x, test_y, test_weights in dynamic_datasets:
        train_x = np.concatenate([x for path, x, _, _ in datasets if path != heldout])
        train_y = np.concatenate([y for path, _, y, _ in datasets if path != heldout])
        train_weights = np.concatenate(
            [weights for path, _, _, weights in datasets if path != heldout]
        )
        coefficients = fit(train_x, train_y, train_weights, args.ridge)
        folds[heldout.stem] = metrics(test_x, test_y, test_weights, coefficients)

    all_x = np.concatenate([x for _, x, _, _ in datasets])
    all_y = np.concatenate([y for _, _, y, _ in datasets])
    all_weights = np.concatenate([weights for _, _, _, weights in datasets])
    coefficients = fit(all_x, all_y, all_weights, args.ridge)
    worst_mae = max(fold["weighted_mae_ms"] for fold in folds.values())
    worst_policy_mean_error = max(
        abs(fold["policy_mean_error_ms"]) for fold in folds.values()
    )
    passed = (
        worst_mae <= args.max_weighted_mae_ms
        and worst_policy_mean_error <= args.max_policy_mean_error_ms
    )
    artifact = {
        "format": "tailbon_step_cost_model_v1",
        "feature_names": FEATURE_NAMES,
        "coefficients": coefficients.tolist(),
        "ridge": args.ridge,
        "source_files": [str(path) for path in paths],
        "fit_metrics": metrics(all_x, all_y, all_weights, coefficients),
        "leave_one_dynamic_policy_out": folds,
        "gate": {
            "max_weighted_mae_ms": args.max_weighted_mae_ms,
            "max_policy_mean_error_ms": args.max_policy_mean_error_ms,
            "worst_weighted_mae_ms": worst_mae,
            "worst_policy_mean_error_ms": worst_policy_mean_error,
            "passed": passed,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print(json.dumps(artifact, indent=2, sort_keys=True))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
