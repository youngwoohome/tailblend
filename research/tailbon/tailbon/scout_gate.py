# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Predictor-only gate for progressive BoN scout-and-expand policies."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from tailbon.predictor_gate import split_name
from tailbon.trace import TraceDataset, TraceSample

SCOUT_SIGNALS = [
    "sample_logprob",
    "rolling_sample_logprob_mean",
    "eos_probability",
    "rolling_eos_probability_mean",
    "rolling_eos_probability_trend",
    "top_logprob_entropy",
    "rolling_top_logprob_entropy_mean",
    "rolling_top_logprob_entropy_trend",
    "top_logprob_mass",
    "top1_top2_logprob_margin",
]

PROMPT_FEATURES = [
    "prompt_token_count",
    "prompt_fraction_of_context",
]

OUTCOME_FEATURES = PROMPT_FEATURES + [
    "scout_completed_fraction",
    "scout_completed_length_mean_fraction",
    "scout_completed_length_min_fraction",
    "scout_completed_length_max_fraction",
    "scout_completed_length_p90_fraction",
]

CONFIDENCE_FEATURES = (
    PROMPT_FEATURES
    + [
        f"scout_{signal}_{suffix}"
        for signal in SCOUT_SIGNALS
        for suffix in ("mean", "std", "observed_fraction")
    ]
    + [
        "scout_has_think_close_fraction",
        "scout_has_boxed_answer_fraction",
        "scout_has_code_fence_close_fraction",
        "scout_recent_stop_marker_mean",
        "scout_recent_punctuation_mean",
    ]
)

ALL_FEATURES = list(dict.fromkeys(OUTCOME_FEATURES + CONFIDENCE_FEATURES))

DATASET_FEATURES = [
    "dataset_chat_ultrachat",
    "dataset_gsm8k",
    "dataset_longbench_qasper",
    "dataset_mbpp",
]

FEATURE_SETS = {
    "prompt": PROMPT_FEATURES,
    "outcome": OUTCOME_FEATURES,
    "confidence": CONFIDENCE_FEATURES,
    "all": ALL_FEATURES,
    "dataset": list(dict.fromkeys(PROMPT_FEATURES + DATASET_FEATURES)),
    "confidence_dataset": list(dict.fromkeys(CONFIDENCE_FEATURES + DATASET_FEATURES)),
    "all_dataset": list(dict.fromkeys(ALL_FEATURES + DATASET_FEATURES)),
}

TARGET_NAMES = [
    "heldout_mean_length_fraction",
    "heldout_p90_length_fraction",
    "heldout_max_length_fraction",
    "heldout_cap_fraction",
    "heldout_survive_1024_fraction",
    "heldout_survive_2048_fraction",
    "heldout_survive_4096_fraction",
]


@dataclass(frozen=True)
class ScoutExample:
    split_key: str
    group_id: str
    dataset: str
    repeat: int
    features: tuple[float | None, ...]
    targets: tuple[float, ...]


@dataclass(frozen=True)
class RegressionMetrics:
    examples: int
    target_mean: float
    mae: float
    baseline_mae: float
    mae_improvement: float
    dataset_baseline_mae: float
    dataset_baseline_mae_improvement: float
    rmse: float
    r2: float
    pearson: float
    spearman: float
    macro_dataset_spearman: float
    top_quartile_precision: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class MultiOutputRidgeModel:
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    target_means: tuple[float, ...]
    weights: tuple[tuple[float, ...], ...]

    def predict(self, examples: list[ScoutExample]) -> list[list[float]]:
        output = []
        for example in examples:
            normalized = [
                0.0 if value is None else (value - mean) / scale
                for value, mean, scale in zip(
                    example.features, self.feature_means, self.feature_scales
                )
            ]
            output.append(
                [
                    min(
                        1.0,
                        max(
                            0.0,
                            target_mean
                            + sum(
                                normalized[index] * self.weights[index][target]
                                for index in range(len(normalized))
                            ),
                        ),
                    )
                    for target, target_mean in enumerate(self.target_means)
                ]
            )
        return output

    def to_dict(self) -> dict[str, object]:
        return {
            "format": "tailbon_scout_multi_ridge_v1",
            "feature_names": list(self.feature_names),
            "target_names": list(self.target_names),
            "feature_means": list(self.feature_means),
            "feature_scales": list(self.feature_scales),
            "target_means": list(self.target_means),
            "weights": [list(row) for row in self.weights],
        }


def build_scout_examples(
    traces: list[TraceDataset],
    *,
    scout_count: int,
    warmup_tokens: int,
    repeats: int = 8,
    feature_names: list[str] | None = None,
) -> list[ScoutExample]:
    if scout_count <= 0:
        raise ValueError("scout_count must be positive")
    if warmup_tokens <= 0:
        raise ValueError("warmup_tokens must be positive")
    feature_names = feature_names or ALL_FEATURES
    examples = []
    for trace in traces:
        if scout_count >= trace.bon_n:
            raise ValueError("scout_count must be smaller than BoN width")
        for group in trace.groups:
            split_key = group.prompt_sha256 or group.group_id
            for repeat in range(repeats):
                scouts = _select_scouts(
                    list(group.samples), group.group_id, scout_count, repeat
                )
                scout_ids = {sample.sample_id for sample in scouts}
                heldout = [
                    sample
                    for sample in group.samples
                    if sample.sample_id not in scout_ids
                ]
                raw = _aggregate_scout_features(
                    scouts,
                    warmup_tokens=warmup_tokens,
                    max_tokens=trace.max_tokens,
                )
                for dataset_feature in DATASET_FEATURES:
                    raw[dataset_feature] = 0.0
                dataset_feature = f"dataset_{group.dataset}"
                if dataset_feature in raw:
                    raw[dataset_feature] = 1.0
                targets = _heldout_targets(heldout, trace.max_tokens)
                examples.append(
                    ScoutExample(
                        split_key=split_key,
                        group_id=group.group_id,
                        dataset=group.dataset,
                        repeat=repeat,
                        features=tuple(
                            _number(raw.get(name)) for name in feature_names
                        ),
                        targets=tuple(targets[name] for name in TARGET_NAMES),
                    )
                )
    return examples


def fit_multi_output_ridge(
    train: list[ScoutExample],
    *,
    feature_names: list[str],
    ridge: float = 1.0,
) -> MultiOutputRidgeModel:
    if not train:
        raise ValueError("Training split is empty")
    feature_count = len(feature_names)
    target_count = len(TARGET_NAMES)
    means = []
    scales = []
    for index in range(feature_count):
        values = [
            example.features[index]
            for example in train
            if example.features[index] is not None
        ]
        mean = sum(values) / max(1, len(values))
        variance = sum((value - mean) ** 2 for value in values) / max(1, len(values))
        means.append(mean)
        scales.append(max(1e-6, math.sqrt(variance)))
    target_means = [
        sum(example.targets[index] for example in train) / len(train)
        for index in range(target_count)
    ]
    gram = [[0.0] * feature_count for _ in range(feature_count)]
    rhs = [[0.0] * target_count for _ in range(feature_count)]
    for example in train:
        row = [
            0.0 if value is None else (value - mean) / scale
            for value, mean, scale in zip(example.features, means, scales)
        ]
        centered_targets = [
            value - target_means[index] for index, value in enumerate(example.targets)
        ]
        for left, left_value in enumerate(row):
            if left_value == 0.0:
                continue
            for right in range(left, feature_count):
                gram[left][right] += left_value * row[right]
            for target in range(target_count):
                rhs[left][target] += left_value * centered_targets[target]
    for left in range(feature_count):
        gram[left][left] += ridge
        for right in range(left):
            gram[left][right] = gram[right][left]
    weights = _solve_multiple(gram, rhs)
    return MultiOutputRidgeModel(
        feature_names=tuple(feature_names),
        target_names=tuple(TARGET_NAMES),
        feature_means=tuple(means),
        feature_scales=tuple(scales),
        target_means=tuple(target_means),
        weights=tuple(tuple(row) for row in weights),
    )


def evaluate_regression(
    examples: list[ScoutExample],
    predictions: list[list[float]],
    *,
    target_index: int,
    baseline: float,
    dataset_baselines: dict[str, float] | None = None,
) -> RegressionMetrics:
    actual = [example.targets[target_index] for example in examples]
    predicted = [row[target_index] for row in predictions]
    errors = [prediction - value for prediction, value in zip(predicted, actual)]
    mae = sum(abs(error) for error in errors) / len(errors)
    baseline_mae = sum(abs(baseline - value) for value in actual) / len(actual)
    dataset_baselines = dataset_baselines or {}
    dataset_baseline_mae = sum(
        abs(dataset_baselines.get(example.dataset, baseline) - value)
        for example, value in zip(examples, actual)
    ) / len(actual)
    target_mean = sum(actual) / len(actual)
    total_variance = sum((value - target_mean) ** 2 for value in actual)
    return RegressionMetrics(
        examples=len(actual),
        target_mean=target_mean,
        mae=mae,
        baseline_mae=baseline_mae,
        mae_improvement=(baseline_mae - mae) / max(1e-12, baseline_mae),
        dataset_baseline_mae=dataset_baseline_mae,
        dataset_baseline_mae_improvement=(dataset_baseline_mae - mae)
        / max(1e-12, dataset_baseline_mae),
        rmse=math.sqrt(sum(error * error for error in errors) / len(errors)),
        r2=1.0 - sum(error * error for error in errors) / max(1e-12, total_variance),
        pearson=_pearson(actual, predicted),
        spearman=_pearson(_ranks(actual), _ranks(predicted)),
        macro_dataset_spearman=_macro_dataset_spearman(examples, actual, predicted),
        top_quartile_precision=_top_fraction_precision(actual, predicted, 0.25),
    )


def run_scout_gate(
    traces: list[TraceDataset],
    *,
    output_dir: str | Path,
    scout_counts: list[int],
    warmup_tokens: list[int],
    feature_sets: list[str],
    repeats: int = 8,
    ridge: float = 1.0,
    seed: int = 0,
) -> dict[str, object]:
    unknown = sorted(set(feature_sets) - FEATURE_SETS.keys())
    if unknown:
        raise ValueError(f"Unknown feature sets: {', '.join(unknown)}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "format": "tailbon_scout_gate_v1",
        "scout_counts": scout_counts,
        "warmup_tokens": warmup_tokens,
        "feature_sets": feature_sets,
        "repeats": repeats,
        "ridge": ridge,
        "seed": seed,
        "results": {},
    }
    results = summary["results"]
    assert isinstance(results, dict)
    for scout_count in scout_counts:
        for warmup in warmup_tokens:
            key = f"k{scout_count}_w{warmup}"
            config_results = {}
            results[key] = config_results
            for feature_set in feature_sets:
                feature_names = FEATURE_SETS[feature_set]
                examples = build_scout_examples(
                    traces,
                    scout_count=scout_count,
                    warmup_tokens=warmup,
                    repeats=repeats,
                    feature_names=feature_names,
                )
                train = [
                    example
                    for example in examples
                    if split_name(example.split_key, seed=seed) == "train"
                ]
                test = [
                    example
                    for example in examples
                    if split_name(example.split_key, seed=seed) == "test"
                ]
                model = fit_multi_output_ridge(
                    train, feature_names=feature_names, ridge=ridge
                )
                predictions = model.predict(test)
                dataset_baselines = {
                    dataset: [
                        sum(
                            example.targets[target]
                            for example in train
                            if example.dataset == dataset
                        )
                        / sum(example.dataset == dataset for example in train)
                        for target in range(len(TARGET_NAMES))
                    ]
                    for dataset in {example.dataset for example in train}
                }
                metrics = {
                    target: evaluate_regression(
                        test,
                        predictions,
                        target_index=index,
                        baseline=model.target_means[index],
                        dataset_baselines={
                            dataset: values[index]
                            for dataset, values in dataset_baselines.items()
                        },
                    ).to_dict()
                    for index, target in enumerate(TARGET_NAMES)
                }
                per_dataset = {}
                for dataset in sorted({example.dataset for example in test}):
                    indices = [
                        index
                        for index, example in enumerate(test)
                        if example.dataset == dataset
                    ]
                    per_dataset[dataset] = {
                        target: evaluate_regression(
                            [test[index] for index in indices],
                            [predictions[index] for index in indices],
                            target_index=target_index,
                            baseline=dataset_baselines.get(
                                dataset, list(model.target_means)
                            )[target_index],
                        ).to_dict()
                        for target_index, target in enumerate(TARGET_NAMES)
                    }
                model_payload = model.to_dict()
                model_payload.update(
                    {
                        "scout_count": scout_count,
                        "warmup_tokens": warmup,
                        "feature_set": feature_set,
                        "metrics": metrics,
                    }
                )
                model_path = output_dir / f"{key}_{feature_set}.json"
                model_path.write_text(
                    json.dumps(model_payload, indent=2, sort_keys=True) + "\n"
                )
                config_results[feature_set] = {
                    "train_examples": len(train),
                    "test_examples": len(test),
                    "train_groups": len({item.split_key for item in train}),
                    "test_groups": len({item.split_key for item in test}),
                    "metrics": metrics,
                    "per_dataset": per_dataset,
                    "model_path": str(model_path),
                }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def _select_scouts(
    samples: list[TraceSample], group_id: str, count: int, repeat: int
) -> list[TraceSample]:
    return sorted(
        samples,
        key=lambda sample: hashlib.sha256(
            f"{group_id}:{repeat}:{sample.sample_id}:{sample.seed}".encode()
        ).digest(),
    )[:count]


def _aggregate_scout_features(
    scouts: list[TraceSample], *, warmup_tokens: int, max_tokens: int
) -> dict[str, float | None]:
    prompt_length = scouts[0].prompt_length
    completed = [
        sample.final_length for sample in scouts if sample.final_length <= warmup_tokens
    ]
    alive_features = []
    for sample in scouts:
        if sample.final_length <= warmup_tokens:
            continue
        checkpoint = sample.checkpoint_at_or_before(warmup_tokens)
        if checkpoint is not None and checkpoint.generated_tokens == warmup_tokens:
            alive_features.append(checkpoint.features)
    raw: dict[str, float | None] = {
        "prompt_token_count": float(prompt_length),
        "prompt_fraction_of_context": prompt_length / max_tokens,
        "scout_completed_fraction": len(completed) / len(scouts),
    }
    for suffix, value in _length_stats(completed).items():
        raw[f"scout_completed_length_{suffix}_fraction"] = (
            value / max_tokens if value is not None else None
        )
    for signal in SCOUT_SIGNALS:
        observed = [
            value
            for features in alive_features
            if (value := _number(features.get(signal))) is not None
        ]
        mean = sum(observed) / len(observed) if observed else None
        std = (
            math.sqrt(sum((value - mean) ** 2 for value in observed) / len(observed))
            if observed and mean is not None
            else None
        )
        raw[f"scout_{signal}_mean"] = mean
        raw[f"scout_{signal}_std"] = std
        raw[f"scout_{signal}_observed_fraction"] = len(observed) / max(1, len(scouts))
    for name in ("has_think_close", "has_boxed_answer", "has_code_fence_close"):
        raw[f"scout_{name}_fraction"] = sum(
            bool(features.get(name)) for features in alive_features
        ) / max(1, len(scouts))
    for name in ("recent_stop_marker_count", "recent_punctuation_count"):
        values = [
            value
            for features in alive_features
            if (value := _number(features.get(name))) is not None
        ]
        raw[f"scout_{name.removesuffix('_count')}_mean"] = (
            sum(values) / len(values) if values else None
        )
    return raw


def _heldout_targets(heldout: list[TraceSample], max_tokens: int) -> dict[str, float]:
    lengths = sorted(sample.final_length for sample in heldout)
    return {
        "heldout_mean_length_fraction": sum(lengths) / len(lengths) / max_tokens,
        "heldout_p90_length_fraction": _percentile(lengths, 0.90) / max_tokens,
        "heldout_max_length_fraction": lengths[-1] / max_tokens,
        "heldout_cap_fraction": sum(length >= max_tokens for length in lengths)
        / len(lengths),
        "heldout_survive_1024_fraction": sum(length > 1024 for length in lengths)
        / len(lengths),
        "heldout_survive_2048_fraction": sum(length > 2048 for length in lengths)
        / len(lengths),
        "heldout_survive_4096_fraction": sum(length > 4096 for length in lengths)
        / len(lengths),
    }


def _length_stats(values: list[int]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "min": None, "max": None, "p90": None}
    ordered = sorted(values)
    return {
        "mean": sum(ordered) / len(ordered),
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
        "p90": _percentile(ordered, 0.90),
    }


def _percentile(values: list[int], quantile: float) -> float:
    position = (len(values) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(values[lower])
    fraction = position - lower
    return values[lower] * (1.0 - fraction) + values[upper] * fraction


def _solve_multiple(
    matrix: list[list[float]], rhs: list[list[float]]
) -> list[list[float]]:
    size = len(matrix)
    targets = len(rhs[0]) if rhs else 0
    augmented = [matrix[index][:] + rhs[index][:] for index in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("Ridge system is singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor == 0.0:
                continue
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(augmented[row], augmented[column])
            ]
    return [row[size : size + targets] for row in augmented]


def _pearson(left: list[float], right: list[float]) -> float:
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    left_scale = math.sqrt(sum((value - left_mean) ** 2 for value in left))
    right_scale = math.sqrt(sum((value - right_mean) ** 2 for value in right))
    return numerator / max(1e-12, left_scale * right_scale)


def _ranks(values: list[float]) -> list[float]:
    ordered = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[index]]:
            end += 1
        average = (index + end - 1) / 2.0
        for position in ordered[index:end]:
            ranks[position] = average
        index = end
    return ranks


def _top_fraction_precision(
    actual: list[float], predicted: list[float], fraction: float
) -> float:
    count = max(1, math.ceil(len(actual) * fraction))
    actual_top = set(
        sorted(range(len(actual)), key=actual.__getitem__, reverse=True)[:count]
    )
    predicted_top = set(
        sorted(range(len(predicted)), key=predicted.__getitem__, reverse=True)[:count]
    )
    return len(actual_top & predicted_top) / count


def _macro_dataset_spearman(
    examples: list[ScoutExample], actual: list[float], predicted: list[float]
) -> float:
    values = []
    for dataset in sorted({example.dataset for example in examples}):
        indices = [
            index
            for index, example in enumerate(examples)
            if example.dataset == dataset
        ]
        dataset_actual = [actual[index] for index in indices]
        dataset_predicted = [predicted[index] for index in indices]
        if len(set(dataset_actual)) < 2 or len(set(dataset_predicted)) < 2:
            continue
        values.append(_pearson(_ranks(dataset_actual), _ranks(dataset_predicted)))
    return sum(values) / len(values) if values else float("nan")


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
