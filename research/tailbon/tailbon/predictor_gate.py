# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Leakage-safe offline gates for checkpoint-based completion prediction."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from tailbon.predictor import MODEL_FEATURES, sigmoid
from tailbon.trace import TraceDataset

POSITION_FEATURES = [
    "generated_tokens",
    "prompt_token_count",
    "generated_fraction_of_max",
    "tokens_to_max",
    "context_tokens",
]

CONFIDENCE_FEATURES = [
    "generated_tokens",
    "sample_logprob",
    "rolling_sample_logprob_mean",
    "eos_probability",
    "eos_rank",
    "eos_rank_censored_at_top_k",
    "rolling_eos_probability_mean",
    "rolling_eos_probability_trend",
    "top_logprob_entropy",
    "rolling_top_logprob_entropy_mean",
    "rolling_top_logprob_entropy_trend",
    "top_logprob_mass",
    "top1_logprob",
    "top2_logprob",
    "top1_top2_logprob_margin",
]

BRANCH_FEATURES = CONFIDENCE_FEATURES + [
    "recent_newline_count",
    "recent_punctuation_count",
    "recent_stop_marker_count",
    "has_think_close",
    "has_boxed_answer",
    "has_code_fence_close",
    "prompt_token_count",
    "generated_fraction_of_max",
    "tokens_to_max",
    "context_tokens",
]

BON_FEATURES = POSITION_FEATURES + [
    "finished_sibling_count",
    "live_sibling_count",
    "live_branch_count",
    "survival_fraction",
    "branch_survived_sibling_count",
    "completed_sibling_length_mean",
    "completed_sibling_length_min",
    "completed_sibling_length_max",
    "completed_sibling_length_p50",
    "completed_sibling_length_p90",
]

BON_RELATIVE_SIGNALS = [
    "sample_logprob",
    "rolling_sample_logprob_mean",
    "eos_probability",
    "rolling_eos_probability_mean",
    "top_logprob_entropy",
    "rolling_top_logprob_entropy_mean",
    "top1_top2_logprob_margin",
]

BON_RELATIVE_FEATURES = [
    f"bon_{signal}_{suffix}"
    for signal in BON_RELATIVE_SIGNALS
    for suffix in (
        "mean",
        "std",
        "observed_fraction",
        "delta",
        "zscore",
        "rank_fraction",
    )
] + [
    "finished_sibling_fraction",
    "completed_sibling_length_range",
    "generated_minus_completed_p50",
    "generated_minus_completed_p90",
    "generated_minus_completed_max",
    "generated_over_completed_p50",
]


def _unique_features(*groups: list[str]) -> list[str]:
    return list(dict.fromkeys(name for group in groups for name in group))


FEATURE_SETS = {
    "position": POSITION_FEATURES,
    "confidence": CONFIDENCE_FEATURES,
    "branch": BRANCH_FEATURES,
    "bon": BON_FEATURES,
    "full": MODEL_FEATURES,
    "bon_relative": _unique_features(BON_FEATURES, BON_RELATIVE_FEATURES),
    "branch_bon": _unique_features(
        BRANCH_FEATURES, BON_FEATURES, BON_RELATIVE_FEATURES
    ),
    "full_relative": _unique_features(
        MODEL_FEATURES,
        POSITION_FEATURES,
        BON_RELATIVE_FEATURES,
    ),
}


@dataclass(frozen=True)
class HorizonExample:
    split_key: str
    group_id: str
    checkpoint_tokens: int
    dataset: str
    sample_id: int
    label: int
    features: tuple[float | None, ...]


@dataclass(frozen=True)
class BinaryMetrics:
    examples: int
    positive_fraction: float
    roc_auc: float
    pr_auc: float
    brier_score: float
    log_loss: float
    ece_10: float
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    group_hit_at_1: float
    group_hit_at_2: float
    group_recall_at_1: float
    group_recall_at_2: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class LinearProbabilityModel:
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float

    def probabilities(self, rows: Iterable[HorizonExample]) -> list[float]:
        return [
            sigmoid(
                self.bias
                + sum(
                    weight * (0.0 if value is None else (value - mean) / scale)
                    for value, mean, scale, weight in zip(
                        row.features,
                        self.means,
                        self.scales,
                        self.weights,
                    )
                )
            )
            for row in rows
        ]

    def to_dict(self) -> dict[str, object]:
        return {
            "format": "tailbon_finish_within_linear_v1",
            "feature_names": list(self.feature_names),
            "means": list(self.means),
            "scales": list(self.scales),
            "weights": list(self.weights),
            "bias": self.bias,
        }


def build_horizon_examples(
    traces: list[TraceDataset],
    *,
    horizon: int,
    feature_names: list[str],
    min_checkpoint_tokens: int = 128,
    checkpoint_stride: int = 128,
) -> tuple[list[HorizonExample], dict[str, int]]:
    """Build finish-within-H labels while dropping ambiguous censored rows."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if checkpoint_stride <= 0:
        raise ValueError("checkpoint_stride must be positive")

    examples: list[HorizonExample] = []
    censored_rows = 0
    skipped_before_warmup = 0
    skipped_off_stride = 0
    for trace in traces:
        for group in trace.groups:
            split_key = group.prompt_sha256 or group.group_id
            snapshots: dict[int, list[tuple[object, dict[str, object]]]] = {}
            for sample in group.samples:
                for checkpoint in sample.checkpoints:
                    generated = checkpoint.generated_tokens
                    if generated < min_checkpoint_tokens:
                        skipped_before_warmup += 1
                        continue
                    if (generated - min_checkpoint_tokens) % checkpoint_stride:
                        skipped_off_stride += 1
                        continue
                    raw = dict(checkpoint.features)
                    raw["generated_tokens"] = generated
                    raw["prompt_token_count"] = sample.prompt_length
                    raw["generated_fraction_of_max"] = generated / trace.max_tokens
                    raw["tokens_to_max"] = trace.max_tokens - generated
                    raw["context_tokens"] = sample.prompt_length + generated
                    snapshots.setdefault(generated, []).append((sample, raw))
            for generated, snapshot in snapshots.items():
                _add_bon_relative_features([raw for _, raw in snapshot])
                for sample, raw in snapshot:
                    boundary = generated + horizon
                    if sample.censored and boundary >= sample.final_length:
                        censored_rows += 1
                        continue
                    examples.append(
                        HorizonExample(
                            split_key=split_key,
                            group_id=group.group_id,
                            checkpoint_tokens=generated,
                            dataset=sample.dataset,
                            sample_id=sample.sample_id,
                            label=int(sample.final_length <= boundary),
                            features=tuple(
                                _number(raw.get(name)) for name in feature_names
                            ),
                        )
                    )
    stats = {
        "usable_rows": len(examples),
        "ambiguous_censored_rows": censored_rows,
        "rows_before_min_checkpoint": skipped_before_warmup,
        "rows_off_stride": skipped_off_stride,
    }
    return examples, stats


def build_last_sibling_examples(
    traces: list[TraceDataset],
    *,
    feature_names: list[str],
    min_checkpoint_tokens: int = 128,
    checkpoint_stride: int = 128,
) -> tuple[list[HorizonExample], dict[str, int]]:
    """Build bounded-workload labels for branches on the parent critical path."""
    examples: list[HorizonExample] = []
    skipped_before_warmup = 0
    skipped_off_stride = 0
    for trace in traces:
        for group in trace.groups:
            maximum = max(sample.final_length for sample in group.samples)
            split_key = group.prompt_sha256 or group.group_id
            snapshots: dict[int, list[tuple[object, dict[str, object]]]] = {}
            for sample in group.samples:
                for checkpoint in sample.checkpoints:
                    generated = checkpoint.generated_tokens
                    if generated < min_checkpoint_tokens:
                        skipped_before_warmup += 1
                        continue
                    if (generated - min_checkpoint_tokens) % checkpoint_stride:
                        skipped_off_stride += 1
                        continue
                    raw = dict(checkpoint.features)
                    raw["generated_tokens"] = generated
                    raw["prompt_token_count"] = sample.prompt_length
                    raw["generated_fraction_of_max"] = generated / trace.max_tokens
                    raw["tokens_to_max"] = trace.max_tokens - generated
                    raw["context_tokens"] = sample.prompt_length + generated
                    snapshots.setdefault(generated, []).append((sample, raw))
            for generated, snapshot in snapshots.items():
                _add_bon_relative_features([raw for _, raw in snapshot])
                for sample, raw in snapshot:
                    examples.append(
                        HorizonExample(
                            split_key=split_key,
                            group_id=group.group_id,
                            checkpoint_tokens=generated,
                            dataset=sample.dataset,
                            sample_id=sample.sample_id,
                            label=int(sample.final_length == maximum),
                            features=tuple(
                                _number(raw.get(name)) for name in feature_names
                            ),
                        )
                    )
    return examples, {
        "usable_rows": len(examples),
        "ambiguous_censored_rows": 0,
        "rows_before_min_checkpoint": skipped_before_warmup,
        "rows_off_stride": skipped_off_stride,
    }


def _add_bon_relative_features(rows: list[dict[str, object]]) -> None:
    live_count = len(rows)
    for signal in BON_RELATIVE_SIGNALS:
        observed = [
            number for raw in rows if (number := _number(raw.get(signal))) is not None
        ]
        mean = sum(observed) / len(observed) if observed else None
        std = (
            math.sqrt(sum((value - mean) ** 2 for value in observed) / len(observed))
            if observed and mean is not None
            else None
        )
        observed_fraction = len(observed) / max(1, live_count)
        for raw in rows:
            value = _number(raw.get(signal))
            prefix = f"bon_{signal}"
            raw[f"{prefix}_mean"] = mean
            raw[f"{prefix}_std"] = std
            raw[f"{prefix}_observed_fraction"] = observed_fraction
            raw[f"{prefix}_delta"] = (
                value - mean if value is not None and mean is not None else None
            )
            raw[f"{prefix}_zscore"] = (
                (value - mean) / std
                if value is not None and mean is not None and std and std > 1e-12
                else 0.0
                if value is not None and mean is not None
                else None
            )
            raw[f"{prefix}_rank_fraction"] = _rank_fraction(value, observed)

    for raw in rows:
        finished = _number(raw.get("finished_sibling_count")) or 0.0
        live_siblings = _number(raw.get("live_sibling_count")) or 0.0
        raw["finished_sibling_fraction"] = finished / max(1.0, finished + live_siblings)
        completed_min = _number(raw.get("completed_sibling_length_min"))
        completed_max = _number(raw.get("completed_sibling_length_max"))
        generated = _number(raw.get("generated_tokens"))
        raw["completed_sibling_length_range"] = (
            completed_max - completed_min
            if completed_max is not None and completed_min is not None
            else None
        )
        for suffix in ("p50", "p90", "max"):
            completed = _number(raw.get(f"completed_sibling_length_{suffix}"))
            raw[f"generated_minus_completed_{suffix}"] = (
                generated - completed
                if generated is not None and completed is not None
                else None
            )
        completed_p50 = _number(raw.get("completed_sibling_length_p50"))
        raw["generated_over_completed_p50"] = (
            generated / completed_p50
            if generated is not None and completed_p50 and completed_p50 > 0
            else None
        )


def _rank_fraction(value: float | None, observed: list[float]) -> float | None:
    if value is None or not observed:
        return None
    if len(observed) == 1:
        return 0.5
    less = sum(candidate < value for candidate in observed)
    equal = sum(candidate == value for candidate in observed)
    return (less + 0.5 * (equal - 1)) / (len(observed) - 1)


def split_name(split_key: str, *, seed: int = 0) -> str:
    digest = hashlib.sha256(f"{seed}:{split_key}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(2**64)
    if bucket < 0.70:
        return "train"
    if bucket < 0.85:
        return "validation"
    return "test"


def train_finish_within_model(
    train: list[HorizonExample],
    *,
    feature_names: list[str],
    epochs: int = 6,
    learning_rate: float = 0.03,
    l2: float = 1e-4,
    seed: int = 0,
) -> LinearProbabilityModel:
    if not train:
        raise ValueError("Training split is empty")
    positives = sum(row.label for row in train)
    if positives == 0 or positives == len(train):
        raise ValueError("Training labels contain only one class")

    means, scales = _fit_scaler(train)
    normalized = [
        (
            [
                0.0 if value is None else (value - mean) / scale
                for value, mean, scale in zip(row.features, means, scales)
            ],
            row.label,
        )
        for row in train
    ]
    prevalence = positives / len(train)
    bias = math.log(prevalence / (1.0 - prevalence))
    weights = [0.0] * len(feature_names)
    rng = random.Random(seed)
    for epoch in range(epochs):
        rng.shuffle(normalized)
        rate = learning_rate / math.sqrt(1.0 + epoch)
        for values, label in normalized:
            probability = sigmoid(
                bias + sum(w * value for w, value in zip(weights, values))
            )
            error = probability - label
            bias -= rate * error
            for index, value in enumerate(values):
                weights[index] -= rate * (error * value + l2 * weights[index])
    return LinearProbabilityModel(
        feature_names=tuple(feature_names),
        means=tuple(means),
        scales=tuple(scales),
        weights=tuple(weights),
        bias=bias,
    )


def evaluate_model(
    rows: list[HorizonExample],
    probabilities: list[float],
    *,
    threshold: float,
) -> BinaryMetrics:
    if not rows or len(rows) != len(probabilities):
        raise ValueError("Rows and probabilities must be non-empty and aligned")
    labels = [row.label for row in rows]
    predicted = [probability >= threshold for probability in probabilities]
    true_positive = sum(
        prediction and label for prediction, label in zip(predicted, labels)
    )
    false_positive = sum(
        prediction and not label for prediction, label in zip(predicted, labels)
    )
    false_negative = sum(
        not prediction and label for prediction, label in zip(predicted, labels)
    )
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    return BinaryMetrics(
        examples=len(rows),
        positive_fraction=sum(labels) / len(labels),
        roc_auc=_roc_auc(labels, probabilities),
        pr_auc=_average_precision(labels, probabilities),
        brier_score=sum(
            (probability - label) ** 2
            for probability, label in zip(probabilities, labels)
        )
        / len(labels),
        log_loss=_log_loss(labels, probabilities),
        ece_10=_expected_calibration_error(labels, probabilities, bins=10),
        threshold=threshold,
        accuracy=sum(
            prediction == bool(label) for prediction, label in zip(predicted, labels)
        )
        / len(labels),
        precision=precision,
        recall=recall,
        f1=2.0 * precision * recall / max(1e-12, precision + recall),
        group_hit_at_1=_group_metric(rows, probabilities, 1, recall=False),
        group_hit_at_2=_group_metric(rows, probabilities, 2, recall=False),
        group_recall_at_1=_group_metric(rows, probabilities, 1, recall=True),
        group_recall_at_2=_group_metric(rows, probabilities, 2, recall=True),
    )


def choose_f1_threshold(labels: list[int], probabilities: list[float]) -> float:
    if not labels or len(labels) != len(probabilities):
        raise ValueError("Labels and probabilities must be non-empty and aligned")
    candidates = sorted(set(probabilities))
    if len(candidates) > 1000:
        candidates = [
            candidates[round(index * (len(candidates) - 1) / 999)]
            for index in range(1000)
        ]
    best = (float("-inf"), 0.5)
    for threshold in candidates:
        true_positive = false_positive = false_negative = 0
        for label, probability in zip(labels, probabilities):
            prediction = probability >= threshold
            true_positive += int(prediction and label)
            false_positive += int(prediction and not label)
            false_negative += int(not prediction and label)
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
        if (f1, -abs(threshold - 0.5)) > (best[0], -abs(best[1] - 0.5)):
            best = (f1, threshold)
    return best[1]


def monotonic_finish_probabilities(probabilities: list[float]) -> list[float]:
    """Project independent horizon predictions onto a nondecreasing CDF."""
    if not probabilities:
        return []
    blocks: list[tuple[float, int]] = []
    for probability in probabilities:
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Finish probabilities must be in [0, 1]")
        blocks.append((probability, 1))
        while len(blocks) >= 2:
            left_sum, left_count = blocks[-2]
            right_sum, right_count = blocks[-1]
            if left_sum / left_count <= right_sum / right_count:
                break
            blocks[-2:] = [(left_sum + right_sum, left_count + right_count)]
    projected = []
    for total, count in blocks:
        projected.extend([total / count] * count)
    return projected


def expected_remaining_from_curve(
    horizons: list[int], finish_probabilities: list[float]
) -> float:
    """Estimate truncated remaining tokens by integrating the survival curve."""
    if len(horizons) != len(finish_probabilities) or not horizons:
        raise ValueError("Horizons and probabilities must be non-empty and aligned")
    if any(left >= right for left, right in zip(horizons, horizons[1:])):
        raise ValueError("Horizons must be strictly increasing")
    cdf = monotonic_finish_probabilities(finish_probabilities)
    expected = 0.0
    previous_horizon = 0
    previous_survival = 1.0
    for horizon, finish_probability in zip(horizons, cdf):
        survival = 1.0 - finish_probability
        expected += (horizon - previous_horizon) * (previous_survival + survival) / 2.0
        previous_horizon = horizon
        previous_survival = survival
    return expected


def run_predictor_gate(
    traces: list[TraceDataset],
    *,
    output_dir: str | Path,
    horizons: list[int],
    feature_sets: list[str],
    min_checkpoint_tokens: int = 128,
    checkpoint_stride: int = 128,
    epochs: int = 6,
    learning_rate: float = 0.03,
    seed: int = 0,
    include_last_sibling: bool = False,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    unknown = sorted(set(feature_sets) - FEATURE_SETS.keys())
    if unknown:
        raise ValueError(f"Unknown feature sets: {', '.join(unknown)}")

    summary: dict[str, object] = {
        "format": "tailbon_predictor_gate_v1",
        "horizons": horizons,
        "feature_sets": feature_sets,
        "min_checkpoint_tokens": min_checkpoint_tokens,
        "checkpoint_stride": checkpoint_stride,
        "seed": seed,
        "include_last_sibling": include_last_sibling,
        "traces": [str(trace.path) for trace in traces],
        "results": {},
    }
    results = summary["results"]
    assert isinstance(results, dict)
    for horizon in horizons:
        horizon_results: dict[str, object] = {}
        results[str(horizon)] = horizon_results
        for feature_set in feature_sets:
            feature_names = FEATURE_SETS[feature_set]
            examples, row_stats = build_horizon_examples(
                traces,
                horizon=horizon,
                feature_names=feature_names,
                min_checkpoint_tokens=min_checkpoint_tokens,
                checkpoint_stride=checkpoint_stride,
            )
            splits = {
                name: [
                    row
                    for row in examples
                    if split_name(row.split_key, seed=seed) == name
                ]
                for name in ("train", "validation", "test")
            }
            if any(not rows for rows in splits.values()):
                raise ValueError(
                    f"Empty split for horizon={horizon}, feature_set={feature_set}"
                )
            model = train_finish_within_model(
                splits["train"],
                feature_names=feature_names,
                epochs=epochs,
                learning_rate=learning_rate,
                seed=seed,
            )
            validation_probabilities = model.probabilities(splits["validation"])
            threshold = choose_f1_threshold(
                [row.label for row in splits["validation"]],
                validation_probabilities,
            )
            test_probabilities = model.probabilities(splits["test"])
            test_metrics = evaluate_model(
                splits["test"], test_probabilities, threshold=threshold
            )
            per_dataset = {}
            for dataset in sorted({row.dataset for row in splits["test"]}):
                indices = [
                    index
                    for index, row in enumerate(splits["test"])
                    if row.dataset == dataset
                ]
                per_dataset[dataset] = evaluate_model(
                    [splits["test"][index] for index in indices],
                    [test_probabilities[index] for index in indices],
                    threshold=threshold,
                ).to_dict()
            prevalence = sum(row.label for row in splits["test"]) / len(splits["test"])
            model_payload = model.to_dict()
            model_payload.update(
                {
                    "horizon": horizon,
                    "feature_set": feature_set,
                    "min_checkpoint_tokens": min_checkpoint_tokens,
                    "checkpoint_stride": checkpoint_stride,
                    "threshold": threshold,
                    "metrics": test_metrics.to_dict(),
                }
            )
            model_path = output_dir / f"finish_h{horizon}_{feature_set}.json"
            model_path.write_text(
                json.dumps(model_payload, indent=2, sort_keys=True) + "\n"
            )
            horizon_results[feature_set] = {
                "row_stats": row_stats,
                "split_examples": {name: len(rows) for name, rows in splits.items()},
                "split_groups": {
                    name: len({row.split_key for row in rows})
                    for name, rows in splits.items()
                },
                "test": test_metrics.to_dict(),
                "test_baseline": {
                    "constant_probability": prevalence,
                    "pr_auc": prevalence,
                    "brier_score": prevalence * (1.0 - prevalence),
                },
                "per_dataset": per_dataset,
                "per_checkpoint": _metrics_by_checkpoint(
                    splits["test"], test_probabilities, threshold
                ),
                "model_path": str(model_path),
            }
    if include_last_sibling:
        last_results: dict[str, object] = {}
        summary["last_sibling"] = last_results
        for feature_set in feature_sets:
            feature_names = FEATURE_SETS[feature_set]
            examples, row_stats = build_last_sibling_examples(
                traces,
                feature_names=feature_names,
                min_checkpoint_tokens=min_checkpoint_tokens,
                checkpoint_stride=checkpoint_stride,
            )
            splits = {
                name: [
                    row
                    for row in examples
                    if split_name(row.split_key, seed=seed) == name
                ]
                for name in ("train", "validation", "test")
            }
            if any(not rows for rows in splits.values()):
                raise ValueError(
                    f"Empty split for last_sibling, feature_set={feature_set}"
                )
            model = train_finish_within_model(
                splits["train"],
                feature_names=feature_names,
                epochs=epochs,
                learning_rate=learning_rate,
                seed=seed,
            )
            validation_probabilities = model.probabilities(splits["validation"])
            threshold = choose_f1_threshold(
                [row.label for row in splits["validation"]],
                validation_probabilities,
            )
            test_probabilities = model.probabilities(splits["test"])
            test_metrics = evaluate_model(
                splits["test"], test_probabilities, threshold=threshold
            )
            per_dataset = {}
            for dataset in sorted({row.dataset for row in splits["test"]}):
                indices = [
                    index
                    for index, row in enumerate(splits["test"])
                    if row.dataset == dataset
                ]
                per_dataset[dataset] = evaluate_model(
                    [splits["test"][index] for index in indices],
                    [test_probabilities[index] for index in indices],
                    threshold=threshold,
                ).to_dict()
            prevalence = sum(row.label for row in splits["test"]) / len(splits["test"])
            model_payload = model.to_dict()
            model_payload.update(
                {
                    "target": "last_sibling",
                    "feature_set": feature_set,
                    "min_checkpoint_tokens": min_checkpoint_tokens,
                    "checkpoint_stride": checkpoint_stride,
                    "threshold": threshold,
                    "metrics": test_metrics.to_dict(),
                }
            )
            model_path = output_dir / f"last_sibling_{feature_set}.json"
            model_path.write_text(
                json.dumps(model_payload, indent=2, sort_keys=True) + "\n"
            )
            last_results[feature_set] = {
                "row_stats": row_stats,
                "split_examples": {name: len(rows) for name, rows in splits.items()},
                "split_groups": {
                    name: len({row.split_key for row in rows})
                    for name, rows in splits.items()
                },
                "test": test_metrics.to_dict(),
                "test_baseline": {
                    "constant_probability": prevalence,
                    "pr_auc": prevalence,
                    "brier_score": prevalence * (1.0 - prevalence),
                },
                "per_dataset": per_dataset,
                "per_checkpoint": _metrics_by_checkpoint(
                    splits["test"], test_probabilities, threshold
                ),
                "model_path": str(model_path),
            }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def _fit_scaler(
    examples: list[HorizonExample],
) -> tuple[list[float], list[float]]:
    means: list[float] = []
    scales: list[float] = []
    for index in range(len(examples[0].features)):
        values = [
            row.features[index] for row in examples if row.features[index] is not None
        ]
        mean = sum(values) / max(1, len(values))
        variance = sum((value - mean) ** 2 for value in values) / max(1, len(values))
        means.append(mean)
        scales.append(max(1e-6, math.sqrt(variance)))
    return means, scales


def _metrics_by_checkpoint(
    rows: list[HorizonExample],
    probabilities: list[float],
    threshold: float,
) -> dict[str, dict[str, int | float]]:
    output = {}
    for checkpoint in sorted({row.checkpoint_tokens for row in rows}):
        indices = [
            index
            for index, row in enumerate(rows)
            if row.checkpoint_tokens == checkpoint
        ]
        output[str(checkpoint)] = evaluate_model(
            [rows[index] for index in indices],
            [probabilities[index] for index in indices],
            threshold=threshold,
        ).to_dict()
    return output


def _number(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _roc_auc(labels: list[int], scores: list[float]) -> float:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    ordered = sorted(zip(scores, labels))
    rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        rank_sum += average_rank * sum(label for _, label in ordered[index:end])
        index = end
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _average_precision(labels: list[int], scores: list[float]) -> float:
    positives = sum(labels)
    if positives == 0:
        return float("nan")
    ordered = sorted(zip(scores, labels), reverse=True)
    true_positive = 0
    precision_sum = 0.0
    for rank, (_, label) in enumerate(ordered, start=1):
        if label:
            true_positive += 1
            precision_sum += true_positive / rank
    return precision_sum / positives


def _log_loss(labels: list[int], probabilities: list[float]) -> float:
    epsilon = 1e-12
    return -sum(
        label * math.log(min(1.0 - epsilon, max(epsilon, probability)))
        + (1 - label) * math.log(min(1.0 - epsilon, max(epsilon, 1.0 - probability)))
        for label, probability in zip(labels, probabilities)
    ) / len(labels)


def _expected_calibration_error(
    labels: list[int], probabilities: list[float], *, bins: int
) -> float:
    total = len(labels)
    error = 0.0
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        selected = [
            row
            for row, probability in enumerate(probabilities)
            if low <= probability < high or (index == bins - 1 and probability == 1.0)
        ]
        if not selected:
            continue
        confidence = sum(probabilities[row] for row in selected) / len(selected)
        accuracy = sum(labels[row] for row in selected) / len(selected)
        error += len(selected) / total * abs(confidence - accuracy)
    return error


def _group_metric(
    rows: list[HorizonExample],
    scores: list[float],
    k: int,
    *,
    recall: bool,
) -> float:
    grouped: dict[tuple[str, int], list[tuple[float, int, int]]] = {}
    for row, score in zip(rows, scores):
        grouped.setdefault((row.group_id, row.checkpoint_tokens), []).append(
            (score, row.label, row.sample_id)
        )
    values = []
    for group_rows in grouped.values():
        positives = sum(label for _, label, _ in group_rows)
        if not positives:
            continue
        selected = sorted(group_rows, key=lambda item: (-item[0], item[2]))[:k]
        selected_positives = sum(label for _, label, _ in selected)
        values.append(
            selected_positives / positives if recall else int(selected_positives > 0)
        )
    return sum(values) / max(1, len(values))
