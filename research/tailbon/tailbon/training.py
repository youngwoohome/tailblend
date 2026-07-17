# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small dependency-free logistic baseline for early tail prediction."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from tailbon.metrics import percentile
from tailbon.predictor import MODEL_FEATURES, SCHEDULER_FEATURES, sigmoid
from tailbon.trace import TraceDataset


@dataclass(frozen=True)
class TrainingExample:
    group_id: str
    sample_id: int
    label: int
    features: tuple[float | None, ...]


@dataclass(frozen=True)
class TrainingResult:
    label: str
    warmup_tokens: int
    train_examples: int
    test_examples: int
    train_positive_fraction: float
    test_positive_fraction: float
    test_auc: float
    test_accuracy: float
    test_group_hit_at_1: float
    test_group_hit_at_2: float

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class RankingResult:
    warmup_tokens: int
    feature_set: str
    train_groups: int
    test_groups: int
    train_pairs: int
    test_pairs: int
    test_pairwise_accuracy: float
    test_group_hit_at_1: float
    test_group_hit_at_2: float
    test_group_ndcg: float

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class _RankingBranch:
    group_id: str
    sample_id: int
    final_length: int
    features: tuple[float | None, ...]


def train_logistic_model(
    traces: list[TraceDataset],
    *,
    output_path: str | Path,
    label_name: str = "group_top2",
    warmup_tokens: int = 128,
    horizon: int = 512,
    checkpoint_mode: str = "static",
    test_fraction: float = 0.20,
    epochs: int = 80,
    learning_rate: float = 0.05,
    l2: float = 1e-4,
    seed: int = 0,
) -> TrainingResult:
    examples = _make_examples(
        traces,
        label_name=label_name,
        warmup_tokens=warmup_tokens,
        horizon=horizon,
        checkpoint_mode=checkpoint_mode,
    )
    train = [
        example for example in examples if not _is_test(example.group_id, test_fraction)
    ]
    test = [
        example for example in examples if _is_test(example.group_id, test_fraction)
    ]
    if not train or not test:
        raise ValueError(
            "The deterministic group split produced an empty train or test set"
        )
    if len({example.label for example in train}) < 2:
        raise ValueError("Training labels contain only one class")

    means, scales = _fit_scaler(train)
    train_rows = [
        (_normalize(example.features, means, scales), example.label)
        for example in train
    ]
    test_rows = [
        (_normalize(example.features, means, scales), example.label) for example in test
    ]
    positive_count = sum(label for _, label in train_rows)
    negative_count = len(train_rows) - positive_count
    positive_weight = negative_count / max(1, positive_count)
    weights = [0.0] * len(MODEL_FEATURES)
    prevalence = positive_count / len(train_rows)
    bias = math.log(max(1e-6, prevalence) / max(1e-6, 1.0 - prevalence))
    rng = random.Random(seed)

    for epoch in range(epochs):
        rng.shuffle(train_rows)
        rate = learning_rate / math.sqrt(1.0 + epoch * 0.10)
        for row, label in train_rows:
            logit = bias + sum(weight * value for weight, value in zip(weights, row))
            probability = sigmoid(logit)
            class_weight = positive_weight if label else 1.0
            error = (probability - label) * class_weight
            bias -= rate * error
            for index, value in enumerate(row):
                weights[index] -= rate * (error * value + l2 * weights[index])

    test_scores = [
        bias + sum(weight * value for weight, value in zip(weights, row))
        for row, _ in test_rows
    ]
    test_labels = [label for _, label in test_rows]
    result = TrainingResult(
        label=label_name,
        warmup_tokens=warmup_tokens,
        train_examples=len(train),
        test_examples=len(test),
        train_positive_fraction=sum(item.label for item in train) / len(train),
        test_positive_fraction=sum(item.label for item in test) / len(test),
        test_auc=_auc(test_labels, test_scores),
        test_accuracy=sum(
            (score >= 0.0) == bool(label)
            for score, label in zip(test_scores, test_labels)
        )
        / len(test),
        test_group_hit_at_1=_group_hit_at_k(test, test_scores, 1),
        test_group_hit_at_2=_group_hit_at_k(test, test_scores, 2),
    )
    artifact = {
        "format": "tailbon_linear_tail_predictor_v1",
        "label": label_name,
        "warmup_tokens": warmup_tokens,
        "horizon": horizon,
        "checkpoint_mode": checkpoint_mode,
        "feature_names": MODEL_FEATURES,
        "means": means,
        "scales": scales,
        "weights": weights,
        "bias": bias,
        "metrics": result.to_dict(),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    return result


def train_pairwise_ranker(
    traces: list[TraceDataset],
    *,
    output_path: str | Path,
    warmup_tokens: int = 128,
    feature_set: str = "full",
    test_fraction: float = 0.20,
    epochs: int = 40,
    learning_rate: float = 0.03,
    l2: float = 1e-4,
    seed: int = 0,
) -> RankingResult:
    """Train a sibling-local pairwise ranker for observed remaining length."""
    if feature_set == "full":
        feature_names = MODEL_FEATURES
    elif feature_set == "scheduler":
        feature_names = SCHEDULER_FEATURES
    else:
        raise ValueError(f"Unsupported feature set: {feature_set}")

    branches = _make_ranking_branches(
        traces,
        warmup_tokens=warmup_tokens,
        feature_names=feature_names,
    )
    train = [item for item in branches if not _is_test(item.group_id, test_fraction)]
    test = [item for item in branches if _is_test(item.group_id, test_fraction)]
    train_group_ids = {item.group_id for item in train}
    test_group_ids = {item.group_id for item in test}
    if not train_group_ids or not test_group_ids:
        raise ValueError("The deterministic group split produced an empty split")

    means, scales = _fit_ranking_scaler(train, len(feature_names))
    train_rows = _normalized_ranking_rows(train, means, scales)
    test_rows = _normalized_ranking_rows(test, means, scales)
    train_pairs = _make_pairwise_rows(train_rows)
    test_pairs = _make_pairwise_rows(test_rows)
    if not train_pairs or not test_pairs:
        raise ValueError("Ranking data contains no unequal-length sibling pairs")

    weights = [0.0] * len(feature_names)
    rng = random.Random(seed)
    for epoch in range(epochs):
        rng.shuffle(train_pairs)
        rate = learning_rate / math.sqrt(1.0 + epoch * 0.10)
        for difference in train_pairs:
            score = sum(weight * value for weight, value in zip(weights, difference))
            error = sigmoid(score) - 1.0
            for index, value in enumerate(difference):
                weights[index] -= rate * (error * value + l2 * weights[index])

    test_scores = [
        sum(weight * value for weight, value in zip(weights, difference))
        for difference in test_pairs
    ]
    grouped_scores = _score_ranking_rows(test_rows, weights)
    result = RankingResult(
        warmup_tokens=warmup_tokens,
        feature_set=feature_set,
        train_groups=len(train_group_ids),
        test_groups=len(test_group_ids),
        train_pairs=len(train_pairs),
        test_pairs=len(test_pairs),
        test_pairwise_accuracy=sum(
            1.0 if score > 0.0 else 0.5 if score == 0.0 else 0.0
            for score in test_scores
        )
        / len(test_scores),
        test_group_hit_at_1=_ranking_hit_at_k(grouped_scores, 1),
        test_group_hit_at_2=_ranking_hit_at_k(grouped_scores, 2),
        test_group_ndcg=_ranking_ndcg(grouped_scores),
    )
    artifact = {
        "format": "tailbon_linear_pairwise_ranker_v1",
        "objective": "sibling_remaining_length_ranking",
        "warmup_tokens": warmup_tokens,
        "feature_set": feature_set,
        "feature_names": feature_names,
        "means": means,
        "scales": scales,
        "weights": weights,
        "bias": 0.0,
        "metrics": result.to_dict(),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    return result


def _make_ranking_branches(
    traces: list[TraceDataset],
    *,
    warmup_tokens: int,
    feature_names: list[str],
) -> list[_RankingBranch]:
    branches: list[_RankingBranch] = []
    for trace in traces:
        for group in trace.groups:
            for sample in group.samples:
                checkpoint = next(
                    (
                        item
                        for item in sample.checkpoints
                        if item.generated_tokens == warmup_tokens
                    ),
                    None,
                )
                if checkpoint is None or sample.final_length <= warmup_tokens:
                    continue
                raw = dict(checkpoint.features)
                raw["generated_tokens"] = warmup_tokens
                raw["prompt_token_count"] = sample.prompt_length
                branches.append(
                    _RankingBranch(
                        group_id=group.group_id,
                        sample_id=sample.sample_id,
                        final_length=sample.final_length,
                        features=tuple(
                            _number(raw.get(name)) for name in feature_names
                        ),
                    )
                )
    return branches


def _fit_ranking_scaler(
    branches: list[_RankingBranch],
    feature_count: int,
) -> tuple[list[float], list[float]]:
    means: list[float] = []
    scales: list[float] = []
    for index in range(feature_count):
        values = [
            branch.features[index]
            for branch in branches
            if branch.features[index] is not None
        ]
        mean = sum(values) / max(1, len(values))
        variance = sum((value - mean) ** 2 for value in values) / max(1, len(values))
        means.append(mean)
        scales.append(max(1e-6, math.sqrt(variance)))
    return means, scales


def _normalized_ranking_rows(
    branches: list[_RankingBranch],
    means: list[float],
    scales: list[float],
) -> dict[str, list[tuple[_RankingBranch, list[float]]]]:
    grouped: dict[str, list[tuple[_RankingBranch, list[float]]]] = {}
    for branch in branches:
        row = _normalize(branch.features, means, scales)
        grouped.setdefault(branch.group_id, []).append((branch, row))
    return grouped


def _make_pairwise_rows(
    grouped: dict[str, list[tuple[_RankingBranch, list[float]]]],
) -> list[list[float]]:
    pairs: list[list[float]] = []
    for rows in grouped.values():
        for left_index, (left, left_row) in enumerate(rows):
            for right, right_row in rows[left_index + 1 :]:
                if left.final_length == right.final_length:
                    continue
                if left.final_length > right.final_length:
                    longer, shorter = left_row, right_row
                else:
                    longer, shorter = right_row, left_row
                pairs.append(
                    [
                        long_value - short_value
                        for long_value, short_value in zip(longer, shorter)
                    ]
                )
    return pairs


def _score_ranking_rows(
    grouped: dict[str, list[tuple[_RankingBranch, list[float]]]],
    weights: list[float],
) -> dict[str, list[tuple[float, int, int]]]:
    return {
        group_id: [
            (
                sum(weight * value for weight, value in zip(weights, row)),
                branch.final_length,
                branch.sample_id,
            )
            for branch, row in rows
        ]
        for group_id, rows in grouped.items()
    }


def _ranking_hit_at_k(
    grouped: dict[str, list[tuple[float, int, int]]],
    k: int,
) -> float:
    hits: list[int] = []
    for rows in grouped.values():
        maximum = max(length for _, length, _ in rows)
        selected = sorted(rows, key=lambda row: (-row[0], row[2]))[:k]
        hits.append(int(any(length == maximum for _, length, _ in selected)))
    return sum(hits) / max(1, len(hits))


def _ranking_ndcg(grouped: dict[str, list[tuple[float, int, int]]]) -> float:
    values: list[float] = []
    for rows in grouped.values():
        minimum = min(length for _, length, _ in rows)
        gains = [max(0.0, float(length - minimum)) for _, length, _ in rows]
        predicted = [
            max(0.0, float(length - minimum))
            for _, length, _ in sorted(rows, key=lambda row: (-row[0], row[2]))
        ]
        ideal = sorted(gains, reverse=True)
        ideal_dcg = _dcg(ideal)
        values.append(_dcg(predicted) / ideal_dcg if ideal_dcg else 1.0)
    return sum(values) / max(1, len(values))


def _dcg(gains: list[float]) -> float:
    return sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))


def _make_examples(
    traces: list[TraceDataset],
    *,
    label_name: str,
    warmup_tokens: int,
    horizon: int,
    checkpoint_mode: str,
) -> list[TrainingExample]:
    examples: list[TrainingExample] = []
    global_thresholds = {
        trace.name: percentile(
            (sample.final_length for sample in trace.samples),
            0.90,
        )
        for trace in traces
    }
    for trace in traces:
        for group in trace.groups:
            lengths = sorted(sample.final_length for sample in group.samples)
            top2_threshold = lengths[-min(2, len(lengths))]
            for sample in group.samples:
                if checkpoint_mode == "static":
                    checkpoints = [
                        item
                        for item in sample.checkpoints
                        if item.generated_tokens == warmup_tokens
                    ]
                elif checkpoint_mode == "dynamic":
                    checkpoints = [
                        item
                        for item in sample.checkpoints
                        if warmup_tokens <= item.generated_tokens < sample.final_length
                    ]
                else:
                    raise ValueError(f"Unsupported checkpoint_mode: {checkpoint_mode}")
                for checkpoint in checkpoints:
                    if label_name == "group_max":
                        label = int(sample.final_length >= lengths[-1])
                    elif label_name == "group_top2":
                        label = int(sample.final_length >= top2_threshold)
                    elif label_name == "global_p90":
                        label = int(
                            sample.final_length >= global_thresholds[trace.name]
                        )
                    elif label_name == "survive_horizon":
                        boundary = checkpoint.generated_tokens + horizon
                        if sample.censored and sample.final_length <= boundary:
                            continue
                        label = int(sample.final_length > boundary)
                    else:
                        raise ValueError(f"Unsupported label: {label_name}")
                    raw = dict(checkpoint.features)
                    raw["prompt_token_count"] = sample.prompt_length
                    examples.append(
                        TrainingExample(
                            group_id=group.group_id,
                            sample_id=sample.sample_id,
                            label=label,
                            features=tuple(
                                _number(raw.get(name)) for name in MODEL_FEATURES
                            ),
                        )
                    )
    return examples


def _is_test(group_id: str, fraction: float) -> bool:
    digest = hashlib.sha256(group_id.encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / float(2**64)
    return value < fraction


def _number(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _fit_scaler(examples: list[TrainingExample]) -> tuple[list[float], list[float]]:
    means: list[float] = []
    scales: list[float] = []
    for index in range(len(MODEL_FEATURES)):
        values = [
            example.features[index]
            for example in examples
            if example.features[index] is not None
        ]
        mean = sum(values) / max(1, len(values))
        variance = sum((value - mean) ** 2 for value in values) / max(1, len(values))
        means.append(mean)
        scales.append(max(1e-6, math.sqrt(variance)))
    return means, scales


def _normalize(
    values: tuple[float | None, ...],
    means: list[float],
    scales: list[float],
) -> list[float]:
    return [
        0.0 if value is None else (value - mean) / scale
        for value, mean, scale in zip(values, means, scales)
    ]


def _auc(labels: list[int], scores: list[float]) -> float:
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


def _group_hit_at_k(
    examples: list[TrainingExample],
    scores: list[float],
    k: int,
) -> float:
    grouped: dict[str, list[tuple[float, int]]] = {}
    for example, score in zip(examples, scores):
        grouped.setdefault(example.group_id, []).append((score, example.label))
    hits = []
    for rows in grouped.values():
        if not any(label for _, label in rows):
            continue
        selected = sorted(rows, reverse=True)[:k]
        hits.append(int(any(label for _, label in selected)))
    return sum(hits) / max(1, len(hits))
