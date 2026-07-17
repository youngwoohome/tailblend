# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Train offline TailBlend branch tail predictors from feature replay traces.

This script intentionally avoids heavyweight ML dependencies. It flattens
checkpoint-rich replay traces into examples, trains a small logistic model with
SGD, and reports both row-level prediction metrics and parent-level branch
ranking metrics. The model is a research baseline, not a scheduler integration.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_FEATURES = [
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
    "recent_newline_count",
    "recent_punctuation_count",
    "recent_stop_marker_count",
    "has_think_close",
    "has_boxed_answer",
    "has_code_fence_close",
    "prompt_token_count",
    "prefix_cache_block_footprint",
    "finished_sibling_count",
    "live_sibling_count",
    "live_branch_count",
    "survival_fraction",
    "branch_survived_sibling_count",
    "branch_survived_sibling_fraction",
    "completed_sibling_length_mean",
    "completed_sibling_length_min",
    "completed_sibling_length_max",
    "completed_sibling_length_p25",
    "completed_sibling_length_p50",
    "completed_sibling_length_p75",
    "completed_sibling_length_p90",
]

DERIVED_FEATURES = [
    "log_generated_tokens",
    "generated_fraction_of_cap",
    "cap_remaining_fraction",
    "inv_eos_rank",
    "eos_probability_x_generated_fraction",
    "entropy_x_generated_fraction",
    "finished_sibling_fraction",
    "live_sibling_fraction",
    "completed_mean_minus_generated",
    "completed_max_minus_generated",
    "completed_p90_minus_generated",
    "generated_minus_completed_p50",
]


@dataclass
class Example:
    key: tuple[str, int, int, int]
    split: str
    label: int | None
    features: dict[str, float | None]
    dataset: str
    request_index: int
    branch_index: int
    generated_tokens: int
    target_tokens: int
    finish_reason: str | None


def stable_fraction(*parts: Any) -> float:
    text = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def value_or_zero(features: dict[str, float | None], name: str) -> float:
    value = features.get(name)
    return value if value is not None else 0.0


def add_missing_and_derived_features(
    features: dict[str, float | None],
    *,
    max_tokens: int,
    bon_n: int,
) -> None:
    for name in list(DEFAULT_FEATURES):
        features[f"{name}__missing"] = float(features.get(name) is None)
    generated = value_or_zero(features, "generated_tokens")
    generated_fraction = generated / max(1, max_tokens)
    eos_probability = value_or_zero(features, "eos_probability")
    entropy = value_or_zero(features, "top_logprob_entropy")
    eos_rank = features.get("eos_rank")
    completed_mean = features.get("completed_sibling_length_mean")
    completed_max = features.get("completed_sibling_length_max")
    completed_p90 = features.get("completed_sibling_length_p90")
    completed_p50 = features.get("completed_sibling_length_p50")
    features.update(
        {
            "log_generated_tokens": math.log1p(max(0.0, generated)),
            "generated_fraction_of_cap": generated_fraction,
            "cap_remaining_fraction": max(0.0, 1.0 - generated_fraction),
            "inv_eos_rank": 0.0 if eos_rank is None else 1.0 / max(1.0, eos_rank),
            "eos_probability_x_generated_fraction": (
                eos_probability * generated_fraction
            ),
            "entropy_x_generated_fraction": entropy * generated_fraction,
            "finished_sibling_fraction": (
                value_or_zero(features, "finished_sibling_count") / max(1, bon_n - 1)
            ),
            "live_sibling_fraction": (
                value_or_zero(features, "live_sibling_count") / max(1, bon_n - 1)
            ),
            "completed_mean_minus_generated": (
                None if completed_mean is None else completed_mean - generated
            ),
            "completed_max_minus_generated": (
                None if completed_max is None else completed_max - generated
            ),
            "completed_p90_minus_generated": (
                None if completed_p90 is None else completed_p90 - generated
            ),
            "generated_minus_completed_p50": (
                None if completed_p50 is None else generated - completed_p50
            ),
        }
    )


def percentile(sorted_values: list[int], q: float) -> float:
    if not sorted_values:
        raise ValueError("percentile needs at least one value")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def make_label(
    *,
    label_name: str,
    generated_tokens: int,
    target_tokens: int,
    parent_lengths: list[int],
    finish_reason: str | None,
    horizon: int,
    max_tokens: int,
) -> int | None:
    if label_name == "survive_horizon":
        boundary = generated_tokens + horizon
        if target_tokens > boundary:
            return 1
        if finish_reason == "length" and target_tokens >= max_tokens:
            # Right-censored: we do not know whether it would have survived
            # beyond the horizon after the cap.
            return None
        return 0
    if label_name == "parent_max":
        return int(target_tokens >= max(parent_lengths))
    if label_name == "parent_top_quartile":
        threshold = percentile(sorted(parent_lengths), 0.75)
        return int(target_tokens >= threshold)
    raise ValueError(f"Unsupported label: {label_name}")


def load_examples(
    trace_root: Path,
    label_name: str,
    horizon: int,
    test_fraction: float,
    holdout_dataset: str | None,
    checkpoint_tokens: set[int] | None,
) -> list[Example]:
    examples: list[Example] = []
    for path in sorted(trace_root.glob("*_seed*_bon*.json")):
        trace = json.loads(path.read_text(encoding="utf-8"))
        metadata = trace.get("metadata", {})
        feature_meta = metadata.get("feature_collection")
        if not feature_meta:
            continue
        dataset = str(metadata.get("dataset") or path.name.split("_seed")[0])
        max_tokens = int(metadata["max_tokens"])
        bon_n = int(metadata["generated_bon"])
        for request in trace["requests"]:
            request_index = int(request["request_index"])
            split = (
                "test"
                if holdout_dataset == dataset
                or stable_fraction(dataset, request_index) < test_fraction
                else "train"
            )
            branches = [branch for branch in request["branches"] if branch]
            parent_lengths = [int(branch["target_tokens"]) for branch in branches]
            for branch in branches:
                prompt_features = branch.get("prompt", {})
                branch_index = int(branch["index"])
                target_tokens = int(branch["target_tokens"])
                finish_reason = branch.get("finish_reason")
                for checkpoint in branch.get("checkpoints", []):
                    generated_tokens = int(checkpoint["generated_tokens"])
                    if checkpoint_tokens and generated_tokens not in checkpoint_tokens:
                        continue
                    parent_state = checkpoint.get("parent_state", {})
                    label = make_label(
                        label_name=label_name,
                        generated_tokens=generated_tokens,
                        target_tokens=target_tokens,
                        parent_lengths=parent_lengths,
                        finish_reason=finish_reason,
                        horizon=horizon,
                        max_tokens=max_tokens,
                    )
                    features: dict[str, float | None] = {}
                    for name in DEFAULT_FEATURES:
                        if name == "prompt_token_count":
                            value = prompt_features.get("token_count")
                        elif name in prompt_features:
                            value = prompt_features.get(name)
                        elif name in parent_state:
                            value = parent_state.get(name)
                        else:
                            value = checkpoint.get(name)
                        features[name] = to_float(value)
                    add_missing_and_derived_features(
                        features,
                        max_tokens=max_tokens,
                        bon_n=bon_n,
                    )
                    features[f"dataset={dataset}"] = 1.0
                    examples.append(
                        Example(
                            key=(
                                dataset,
                                request_index,
                                branch_index,
                                generated_tokens,
                            ),
                            split=split,
                            label=label,
                            features=features,
                            dataset=dataset,
                            request_index=request_index,
                            branch_index=branch_index,
                            generated_tokens=generated_tokens,
                            target_tokens=target_tokens,
                            finish_reason=finish_reason,
                        )
                    )
    return examples


def feature_names_from_examples(examples: list[Example]) -> list[str]:
    names: set[str] = set(DEFAULT_FEATURES + DERIVED_FEATURES)
    for example in examples:
        names.update(example.features)
    return sorted(names)


def fit_preprocessor(
    examples: list[Example],
    feature_names: list[str],
) -> tuple[dict[str, float], dict[str, float]]:
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for name in feature_names:
        values = [
            value
            for example in examples
            for value in [example.features.get(name)]
            if value is not None
        ]
        mean = sum(values) / len(values) if values else 0.0
        variance = (
            sum((value - mean) ** 2 for value in values) / len(values)
            if values
            else 0.0
        )
        std = math.sqrt(variance)
        means[name] = mean
        stds[name] = std if std > 1e-12 else 1.0
    return means, stds


def vectorize(
    example: Example,
    feature_names: list[str],
    means: dict[str, float],
    stds: dict[str, float],
) -> list[float]:
    values: list[float] = []
    for name in feature_names:
        value = example.features.get(name)
        if value is None:
            value = 0.0 if name.startswith("dataset=") else means[name]
        values.append((value - means[name]) / stds[name])
    return values


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1 / (1 + z)
    z = math.exp(value)
    return z / (1 + z)


def predict_raw(weights: list[float], bias: float, values: list[float]) -> float:
    return bias + sum(weight * value for weight, value in zip(weights, values))


def train_logistic(
    train_examples: list[Example],
    feature_names: list[str],
    means: dict[str, float],
    stds: dict[str, float],
    *,
    epochs: int,
    lr: float,
    l2: float,
    seed: int,
) -> tuple[list[float], float]:
    rng = random.Random(seed)
    weights = [0.0] * len(feature_names)
    bias = 0.0
    rows = [example for example in train_examples if example.label is not None]
    for epoch in range(epochs):
        rng.shuffle(rows)
        step_lr = lr / math.sqrt(epoch + 1)
        for example in rows:
            assert example.label is not None
            values = vectorize(example, feature_names, means, stds)
            pred = sigmoid(predict_raw(weights, bias, values))
            error = pred - example.label
            for index, value in enumerate(values):
                weights[index] -= step_lr * (error * value + l2 * weights[index])
            bias -= step_lr * error
    return weights, bias


def train_pairwise_ranker(
    train_examples: list[Example],
    feature_names: list[str],
    means: dict[str, float],
    stds: dict[str, float],
    *,
    epochs: int,
    lr: float,
    l2: float,
    seed: int,
    pairs_per_group: int,
) -> tuple[list[float], float, int]:
    rng = random.Random(seed)
    weights = [0.0] * len(feature_names)
    groups: dict[tuple[str, int, int], list[Example]] = {}
    for example in train_examples:
        groups.setdefault(
            (example.dataset, example.request_index, example.generated_tokens), []
        ).append(example)
    pair_groups: list[list[tuple[Example, Example]]] = []
    total_pairs = 0
    for rows in groups.values():
        pairs: list[tuple[Example, Example]] = []
        for left in rows:
            for right in rows:
                if left.target_tokens > right.target_tokens:
                    pairs.append((left, right))
        if not pairs:
            continue
        rng.shuffle(pairs)
        selected = pairs[:pairs_per_group]
        pair_groups.append(selected)
        total_pairs += len(selected)
    for epoch in range(epochs):
        rng.shuffle(pair_groups)
        step_lr = lr / math.sqrt(epoch + 1)
        for pairs in pair_groups:
            rng.shuffle(pairs)
            for longer, shorter in pairs:
                left = vectorize(longer, feature_names, means, stds)
                right = vectorize(shorter, feature_names, means, stds)
                diff_values = [
                    left_value - right_value
                    for left_value, right_value in zip(left, right)
                ]
                margin = sum(
                    weight * value for weight, value in zip(weights, diff_values)
                )
                error = sigmoid(margin) - 1.0
                for index, value in enumerate(diff_values):
                    weights[index] -= step_lr * (error * value + l2 * weights[index])
    # Pairwise scores only need relative order, so a bias is not identifiable.
    return weights, 0.0, total_pairs


def score_examples(
    examples: list[Example],
    feature_names: list[str],
    means: dict[str, float],
    stds: dict[str, float],
    weights: list[float],
    bias: float,
) -> list[tuple[Example, float]]:
    scored: list[tuple[Example, float]] = []
    for example in examples:
        values = vectorize(example, feature_names, means, stds)
        scored.append((example, sigmoid(predict_raw(weights, bias, values))))
    return scored


def auc(labels: list[int], scores: list[float]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    rank_sum = 0.0
    index = 0
    while index < len(order):
        tie_end = index + 1
        while tie_end < len(order) and scores[order[tie_end]] == scores[order[index]]:
            tie_end += 1
        avg_rank = (index + 1 + tie_end) / 2
        for tied in order[index:tie_end]:
            if labels[tied] == 1:
                rank_sum += avg_rank
        index = tie_end
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def row_metrics(scored: list[tuple[Example, float]]) -> dict[str, Any]:
    labeled = [
        (example, score) for example, score in scored if example.label is not None
    ]
    if not labeled:
        return {"n": 0}
    labels = [int(example.label) for example, _ in labeled]
    scores = [score for _, score in labeled]
    eps = 1e-12
    return {
        "n": len(labeled),
        "positive_rate": sum(labels) / len(labels),
        "auc": auc(labels, scores),
        "accuracy_at_0.5": sum(
            int((score >= 0.5) == bool(label)) for label, score in zip(labels, scores)
        )
        / len(labels),
        "brier": sum((score - label) ** 2 for label, score in zip(labels, scores))
        / len(labels),
        "logloss": -sum(
            label * math.log(max(eps, score))
            + (1 - label) * math.log(max(eps, 1 - score))
            for label, score in zip(labels, scores)
        )
        / len(labels),
    }


def ranking_metrics(scored: list[tuple[Example, float]]) -> dict[str, Any]:
    groups: dict[tuple[str, int, int], list[tuple[Example, float]]] = {}
    for example, score in scored:
        if example.split != "test":
            continue
        groups.setdefault(
            (example.dataset, example.request_index, example.generated_tokens), []
        ).append((example, score))
    recall_at = {1: 0, 2: 0, 4: 0}
    mrr_total = 0.0
    evaluated = 0
    for rows in groups.values():
        if len(rows) < 2:
            continue
        max_length = max(example.target_tokens for example, _ in rows)
        positives = {
            example.branch_index
            for example, _ in rows
            if example.target_tokens >= max_length
        }
        ranked = sorted(rows, key=lambda item: item[1], reverse=True)
        ranked_branch_ids = [example.branch_index for example, _ in ranked]
        for k in recall_at:
            if positives.intersection(ranked_branch_ids[:k]):
                recall_at[k] += 1
        rank = next(
            index + 1
            for index, branch_index in enumerate(ranked_branch_ids)
            if branch_index in positives
        )
        mrr_total += 1 / rank
        evaluated += 1
    if evaluated == 0:
        return {"groups": 0}
    return {
        "groups": evaluated,
        "recall_at_1": recall_at[1] / evaluated,
        "recall_at_2": recall_at[2] / evaluated,
        "recall_at_4": recall_at[4] / evaluated,
        "mrr": mrr_total / evaluated,
    }


def write_predictions(path: Path, scored: list[tuple[Example, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "split",
                "dataset",
                "request_index",
                "branch_index",
                "generated_tokens",
                "target_tokens",
                "finish_reason",
                "label",
                "score",
            ]
        )
        for example, score in scored:
            writer.writerow(
                [
                    example.split,
                    example.dataset,
                    example.request_index,
                    example.branch_index,
                    example.generated_tokens,
                    example.target_tokens,
                    example.finish_reason,
                    example.label,
                    f"{score:.8f}",
                ]
            )


def parse_checkpoint_tokens(raw: str | None) -> set[int] | None:
    if not raw:
        return None
    values = {int(part) for part in raw.split(",") if part.strip()}
    return values or None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train TailBlend checkpoint-feature tail predictors."
    )
    parser.add_argument(
        "--trace-root",
        default="benchmark_outputs/tail_blend_replay_traces_bon16_features",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmark_outputs/tail_blend_tail_predictor",
    )
    parser.add_argument(
        "--objective",
        choices=("classification", "pairwise_rank"),
        default="classification",
    )
    parser.add_argument(
        "--pairs-per-group",
        type=int,
        default=32,
        help="Maximum sampled longer/shorter branch pairs per parent checkpoint.",
    )
    parser.add_argument(
        "--label",
        choices=("survive_horizon", "parent_max", "parent_top_quartile"),
        default="survive_horizon",
    )
    parser.add_argument("--horizon", type=int, default=512)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--holdout-dataset")
    parser.add_argument(
        "--checkpoint-tokens",
        help="Optional comma-separated checkpoint token filter, e.g. 128,256,512.",
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trace_root = Path(args.trace_root)
    output_dir = Path(args.output_dir)
    checkpoint_tokens = parse_checkpoint_tokens(args.checkpoint_tokens)
    examples = load_examples(
        trace_root=trace_root,
        label_name=args.label,
        horizon=args.horizon,
        test_fraction=args.test_fraction,
        holdout_dataset=args.holdout_dataset,
        checkpoint_tokens=checkpoint_tokens,
    )
    if not examples:
        raise SystemExit(f"No feature examples found under {trace_root}")
    train_examples_all = [example for example in examples if example.split == "train"]
    train_examples = [
        example
        for example in examples
        if example.split == "train" and example.label is not None
    ]
    test_examples = [
        example
        for example in examples
        if example.split == "test" and example.label is not None
    ]
    if not train_examples or not test_examples:
        raise SystemExit(
            f"Need non-empty train/test examples, got "
            f"train={len(train_examples)} test={len(test_examples)}"
        )
    feature_names = feature_names_from_examples(examples)
    means, stds = fit_preprocessor(train_examples_all, feature_names)
    pair_count = None
    if args.objective == "classification":
        weights, bias = train_logistic(
            train_examples,
            feature_names,
            means,
            stds,
            epochs=args.epochs,
            lr=args.lr,
            l2=args.l2,
            seed=args.seed,
        )
    else:
        weights, bias, pair_count = train_pairwise_ranker(
            train_examples_all,
            feature_names,
            means,
            stds,
            epochs=args.epochs,
            lr=args.lr,
            l2=args.l2,
            seed=args.seed,
            pairs_per_group=args.pairs_per_group,
        )
    scored = score_examples(examples, feature_names, means, stds, weights, bias)
    train_scored = [
        (example, score) for example, score in scored if example.split == "train"
    ]
    test_scored = [
        (example, score) for example, score in scored if example.split == "test"
    ]
    metrics = {
        "trace_root": str(trace_root),
        "objective": args.objective,
        "label": args.label,
        "horizon": args.horizon,
        "checkpoint_tokens": sorted(checkpoint_tokens) if checkpoint_tokens else None,
        "num_examples": len(examples),
        "num_train_labeled": len(train_examples),
        "num_test_labeled": len(test_examples),
        "num_pairwise_train_pairs": pair_count,
        "row_metrics_train": row_metrics(train_scored),
        "row_metrics_test": row_metrics(test_scored),
        "ranking_metrics_test": ranking_metrics(test_scored),
    }
    model = {
        "type": "linear_logistic",
        "objective": args.objective,
        "label": args.label,
        "horizon": args.horizon,
        "feature_names": feature_names,
        "means": means,
        "stds": stds,
        "weights": {name: weight for name, weight in zip(feature_names, weights)},
        "bias": bias,
        "missing_value_policy": "impute_train_mean_then_standardize",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "model.json").write_text(
        json.dumps(model, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_predictions(output_dir / "predictions.csv", scored)
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
