# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Censor-aware predictors for scheduler-relevant remaining lifetime events."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from tailbon.predictor_gate import (
    FEATURE_SETS,
    _add_bon_relative_features,
    _number,
    split_name,
)
from tailbon.trace import TraceDataset

BOUNDARY_FEATURES = [
    "tokens_to_next_boundary",
    "boundary_horizon_fraction",
    "cache_phase_fraction",
]


@dataclass(frozen=True)
class BoundaryExample:
    split_key: str
    group_id: str
    dataset: str
    sample_id: int
    checkpoint_tokens: int
    label: int
    finished_sibling_count: float
    features: tuple[float | None, ...]


def build_boundary_examples(
    traces: list[TraceDataset],
    *,
    feature_names: list[str],
    block_size: int,
    min_checkpoint_tokens: int = 128,
    checkpoint_stride: int = 128,
) -> tuple[list[BoundaryExample], dict[str, int]]:
    """Label whether a live branch finishes before its next cache crossing."""
    examples: list[BoundaryExample] = []
    ambiguous_censored = 0
    skipped = 0
    for trace in traces:
        for group in trace.groups:
            split_key = group.prompt_sha256 or group.group_id
            snapshots: dict[int, list[tuple[object, dict[str, object]]]] = {}
            for sample in group.samples:
                for checkpoint in sample.checkpoints:
                    generated = checkpoint.generated_tokens
                    if (
                        generated < min_checkpoint_tokens
                        or (generated - min_checkpoint_tokens) % checkpoint_stride
                    ):
                        skipped += 1
                        continue
                    context = sample.prompt_length + generated
                    distance = block_size - ((context - 1) % block_size)
                    raw = dict(checkpoint.features)
                    raw.update(
                        {
                            "generated_tokens": generated,
                            "prompt_token_count": sample.prompt_length,
                            "generated_fraction_of_max": generated / trace.max_tokens,
                            "tokens_to_max": trace.max_tokens - generated,
                            "context_tokens": context,
                            "tokens_to_next_boundary": distance,
                            "boundary_horizon_fraction": distance / block_size,
                            "cache_phase_fraction": 1.0 - distance / block_size,
                        }
                    )
                    snapshots.setdefault(generated, []).append((sample, raw))
            for generated, snapshot in snapshots.items():
                _add_bon_relative_features([raw for _, raw in snapshot])
                for sample, raw in snapshot:
                    distance = int(raw["tokens_to_next_boundary"])
                    boundary = generated + distance
                    if sample.censored and boundary >= sample.final_length:
                        ambiguous_censored += 1
                        continue
                    examples.append(
                        BoundaryExample(
                            split_key=split_key,
                            group_id=group.group_id,
                            dataset=sample.dataset,
                            sample_id=sample.sample_id,
                            checkpoint_tokens=generated,
                            # Equality still needs a block for the final token.
                            label=int(sample.final_length < boundary),
                            finished_sibling_count=(
                                _number(raw.get("finished_sibling_count")) or 0.0
                            ),
                            features=tuple(
                                _number(raw.get(name)) for name in feature_names
                            ),
                        )
                    )
    return examples, {
        "usable_rows": len(examples),
        "ambiguous_censored_rows": ambiguous_censored,
        "skipped_checkpoint_rows": skipped,
    }


def _matrix(rows: list[BoundaryExample]) -> np.ndarray:
    return np.asarray(
        [
            [np.nan if value is None else value for value in row.features]
            for row in rows
        ],
        dtype=np.float64,
    )


def _wilson_lower_bound(successes: int, total: int, confidence: float) -> float:
    if total == 0:
        return 0.0
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = proportion + z * z / (2.0 * total)
    radius = z * math.sqrt(
        proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)
    )
    return (center - radius) / denominator


def choose_safe_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    target_precision: float,
    confidence: float = 0.95,
    min_predictions: int = 25,
) -> float | None:
    """Maximize validation coverage subject to a precision confidence bound."""
    order = np.argsort(-probabilities, kind="stable")
    best: float | None = None
    true_positive = 0
    index = 0
    while index < len(order):
        score = probabilities[order[index]]
        end = index
        while end < len(order) and probabilities[order[end]] == score:
            true_positive += int(labels[order[end]])
            end += 1
        if (
            end >= min_predictions
            and _wilson_lower_bound(true_positive, end, confidence) >= target_precision
        ):
            best = float(score)
        index = end
    return best


def _binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float | None,
) -> dict[str, float | int | None]:
    predicted = (
        np.zeros_like(labels, dtype=bool)
        if threshold is None
        else probabilities >= threshold
    )
    true_positive = int(np.sum(predicted & (labels == 1)))
    false_positive = int(np.sum(predicted & (labels == 0)))
    positives = int(np.sum(labels))
    predicted_positive = true_positive + false_positive
    return {
        "examples": int(len(labels)),
        "positive_fraction": float(np.mean(labels)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "threshold": threshold,
        "predicted_positive": predicted_positive,
        "coverage": predicted_positive / len(labels),
        "precision": (
            true_positive / predicted_positive if predicted_positive else None
        ),
        "recall": true_positive / positives if positives else None,
        "false_positive": false_positive,
    }


def train_boundary_predictor(
    traces: list[TraceDataset],
    *,
    output_dir: str | Path,
    feature_set: str = "branch_bon",
    block_size: int = 544,
    min_checkpoint_tokens: int = 128,
    checkpoint_stride: int = 128,
    seed: int = 0,
    max_negative_to_positive_ratio: int = 5,
) -> dict[str, object]:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_names = list(dict.fromkeys(FEATURE_SETS[feature_set] + BOUNDARY_FEATURES))
    examples, row_stats = build_boundary_examples(
        traces,
        feature_names=feature_names,
        block_size=block_size,
        min_checkpoint_tokens=min_checkpoint_tokens,
        checkpoint_stride=checkpoint_stride,
    )
    splits = {
        name: [row for row in examples if split_name(row.split_key, seed=seed) == name]
        for name in ("train", "validation", "test")
    }
    if any(not rows for rows in splits.values()):
        raise ValueError("Boundary predictor has an empty data split")
    y_train_full = np.asarray([row.label for row in splits["train"]], dtype=np.int8)
    positive_indices = np.flatnonzero(y_train_full == 1)
    negative_indices = np.flatnonzero(y_train_full == 0)
    rng = np.random.default_rng(seed)
    maximum_negatives = max_negative_to_positive_ratio * len(positive_indices)
    if len(negative_indices) > maximum_negatives:
        negative_indices = rng.choice(
            negative_indices,
            size=maximum_negatives,
            replace=False,
        )
    training_indices = np.concatenate((positive_indices, negative_indices))
    rng.shuffle(training_indices)
    training_rows = [splits["train"][int(index)] for index in training_indices]
    x_train = _matrix(training_rows)
    y_train = y_train_full[training_indices]
    x_validation = _matrix(splits["validation"])
    y_validation = np.asarray(
        [row.label for row in splits["validation"]], dtype=np.int8
    )
    x_test = _matrix(splits["test"])
    y_test = np.asarray([row.label for row in splits["test"]], dtype=np.int8)

    candidates = []
    for max_leaf_nodes in (7, 15, 31):
        model = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=100,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=50,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=seed,
        )
        model.fit(x_train, y_train)
        validation_probabilities = model.predict_proba(x_validation)[:, 1]
        candidates.append(
            (
                float(average_precision_score(y_validation, validation_probabilities)),
                max_leaf_nodes,
                model,
                validation_probabilities,
            )
        )
    _, max_leaf_nodes, model, validation_probabilities = max(
        candidates, key=lambda item: item[0]
    )
    test_probabilities = model.predict_proba(x_test)[:, 1]

    operating_points = {}
    for target in (0.90, 0.95, 0.99):
        threshold = choose_safe_threshold(
            y_validation,
            validation_probabilities,
            target_precision=target,
        )
        operating_points[str(target)] = {
            "validation": _binary_metrics(
                y_validation, validation_probabilities, threshold
            ),
            "test": _binary_metrics(y_test, test_probabilities, threshold),
        }

    per_finished_siblings = {}
    finished_sibling_counts = np.asarray(
        [row.finished_sibling_count for row in splits["test"]]
    )
    for minimum in (0, 1, 2, 4, 8):
        selected = finished_sibling_counts >= minimum
        if np.sum(selected) == 0 or len(np.unique(y_test[selected])) < 2:
            continue
        per_finished_siblings[str(minimum)] = _binary_metrics(
            y_test[selected], test_probabilities[selected], None
        )

    model_path = output_dir / "boundary_finish_histgb.joblib"
    joblib.dump(
        {
            "model": model,
            "feature_names": feature_names,
            "block_size": block_size,
            "seed": seed,
        },
        model_path,
    )
    summary: dict[str, object] = {
        "format": "tailbon_boundary_finish_histgb_v1",
        "target": "finish_strictly_before_next_cache_boundary",
        "feature_set": feature_set,
        "feature_names": feature_names,
        "block_size": block_size,
        "seed": seed,
        "row_stats": row_stats,
        "split_examples": {name: len(rows) for name, rows in splits.items()},
        "training_examples_after_negative_sampling": len(training_rows),
        "max_negative_to_positive_ratio": max_negative_to_positive_ratio,
        "split_groups": {
            name: len({row.split_key for row in rows}) for name, rows in splits.items()
        },
        "selected_max_leaf_nodes": max_leaf_nodes,
        "candidate_validation_pr_auc": {
            str(leaves): score for score, leaves, _, _ in candidates
        },
        "test_ranking": _binary_metrics(y_test, test_probabilities, None),
        "safe_operating_points": operating_points,
        "test_by_min_finished_siblings": per_finished_siblings,
        "model_path": str(model_path),
        "traces": [str(trace.path) for trace in traces],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary
