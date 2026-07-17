# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Predict aggregate sibling releases before the next KV-cache boundary."""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import binom
from sklearn.ensemble import HistGradientBoostingRegressor

from tailbon.predictor_gate import split_name
from tailbon.sibling_survival import (
    _actual_completions,
    _event_prefix,
    exponential_completion_probability,
    fit_global_lognormal,
    fit_parent_shift,
)
from tailbon.trace import TraceDataset

FEATURE_NAMES = (
    "bon_n",
    "observed_count",
    "observed_fraction",
    "live_count",
    "age_tokens",
    "log_age_tokens",
    "prompt_tokens",
    "horizon_tokens",
    "horizon_fraction_of_block",
    "observed_mean_over_age",
    "observed_std_over_age",
    "observed_min_over_age",
    "observed_q25_over_age",
    "observed_median_over_age",
    "observed_q75_over_age",
    "observed_range_over_age",
    "last_gap_over_age",
    "mean_gap_over_age",
    "events_per_exposure",
    "global_probability",
    "parent_probability",
    "exponential_probability",
    "parent_log_shift",
)


@dataclass(frozen=True)
class ReleaseExample:
    split_key: str
    dataset: str
    group_id: str
    observed_count: int
    actual: int
    live_count: int
    features: tuple[float, ...]
    global_probability: float
    parent_probability: float
    exponential_probability: float


@dataclass(frozen=True)
class ReleaseObservation:
    method: str
    dataset: str
    group_id: str
    observed_count: int
    actual: int
    live_count: int
    expected: float
    safe_lower: int


def _quantile(values: list[int], probability: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), probability))


def _feature_vector(
    *,
    bon_n: int,
    event_lengths: list[int],
    age: int,
    prompt_length: int,
    horizon: int,
    block_size: int,
    global_probability: float,
    parent_probability: float,
    exponential_probability: float,
    parent_shift: float,
) -> tuple[float, ...]:
    observed_count = len(event_lengths)
    live_count = bon_n - observed_count
    age_scale = max(1.0, float(age))
    gaps = [
        later - earlier for earlier, later in zip(event_lengths[:-1], event_lengths[1:])
    ]
    exposure = sum(event_lengths) + live_count * age
    return (
        float(bon_n),
        float(observed_count),
        observed_count / bon_n,
        float(live_count),
        float(age),
        math.log1p(age),
        float(prompt_length),
        float(horizon),
        horizon / block_size,
        statistics.fmean(event_lengths) / age_scale,
        statistics.pstdev(event_lengths) / age_scale,
        min(event_lengths) / age_scale,
        _quantile(event_lengths, 0.25) / age_scale,
        statistics.median(event_lengths) / age_scale,
        _quantile(event_lengths, 0.75) / age_scale,
        (max(event_lengths) - min(event_lengths)) / age_scale,
        (gaps[-1] if gaps else age) / age_scale,
        (statistics.fmean(gaps) if gaps else age) / age_scale,
        observed_count / max(1.0, exposure),
        global_probability,
        parent_probability,
        exponential_probability,
        parent_shift,
    )


def build_release_examples(
    traces: list[TraceDataset],
    *,
    observed_counts: list[int],
    block_size: int,
    split_seed: int,
    snapshot_stride: int = 0,
) -> tuple[list[ReleaseExample], dict[str, object]]:
    if not traces:
        raise ValueError("No traces supplied")
    bon_values = {trace.bon_n for trace in traces}
    if len(bon_values) != 1:
        raise ValueError(f"Mixed BoN widths are unsupported: {sorted(bon_values)}")
    bon_n = next(iter(bon_values))

    models = {}
    split_groups: dict[str, dict[str, int]] = {}
    for trace in traces:
        groups_by_split = {
            name: [
                group
                for group in trace.groups
                if split_name(
                    group.prompt_sha256 or group.group_id,
                    seed=split_seed,
                )
                == name
            ]
            for name in ("train", "validation", "test")
        }
        models[trace.name] = fit_global_lognormal(groups_by_split["train"])
        split_groups[trace.name] = {
            name: len(groups) for name, groups in groups_by_split.items()
        }

    examples: list[ReleaseExample] = []
    skipped = {"insufficient_completions": 0, "ambiguous_cap_censoring": 0}
    for trace in traces:
        model = models[trace.name]
        for group in trace.groups:
            split_key = group.prompt_sha256 or group.group_id
            prompt_length = group.samples[0].prompt_length
            for observed_count in observed_counts:
                prefix = _event_prefix(group, observed_count)
                if prefix is None:
                    skipped["insufficient_completions"] += 1
                    continue
                event_lengths, event_age = prefix
                natural_lengths = sorted(
                    sample.final_length
                    for sample in group.samples
                    if not sample.censored
                )
                next_event = (
                    natural_lengths[observed_count]
                    if len(natural_lengths) > observed_count
                    else event_age + 1
                )
                if next_event <= event_age:
                    continue
                if snapshot_stride > 0:
                    ages = list(range(event_age, next_event, snapshot_stride))
                    if next_event - 1 not in ages:
                        ages.append(next_event - 1)
                else:
                    ages = [event_age]
                for age in ages:
                    if any(
                        sample.censored and sample.final_length <= age
                        for sample in group.samples
                    ):
                        continue
                    horizon = block_size - ((prompt_length + age - 1) % block_size)
                    actual = _actual_completions(
                        group,
                        age_tokens=age,
                        horizon_tokens=horizon,
                        strict=True,
                    )
                    if actual is None:
                        skipped["ambiguous_cap_censoring"] += 1
                        continue
                    parent_shift = fit_parent_shift(
                        model,
                        event_lengths,
                        censor_time=age,
                        total_siblings=bon_n,
                    )
                    probabilities = {
                        "global": model.conditional_completion_probability(
                            age, horizon
                        ),
                        "parent": model.conditional_completion_probability(
                            age,
                            horizon,
                            shift=parent_shift,
                        ),
                        "exponential": exponential_completion_probability(
                            event_lengths,
                            censor_time=age,
                            total_siblings=bon_n,
                            horizon_tokens=horizon,
                        ),
                    }
                    examples.append(
                        ReleaseExample(
                            split_key=split_key,
                            dataset=trace.name,
                            group_id=group.group_id,
                            observed_count=observed_count,
                            actual=actual,
                            live_count=bon_n - observed_count,
                            features=_feature_vector(
                                bon_n=bon_n,
                                event_lengths=event_lengths,
                                age=age,
                                prompt_length=prompt_length,
                                horizon=horizon,
                                block_size=block_size,
                                global_probability=probabilities["global"],
                                parent_probability=probabilities["parent"],
                                exponential_probability=probabilities["exponential"],
                                parent_shift=parent_shift,
                            ),
                            global_probability=probabilities["global"],
                            parent_probability=probabilities["parent"],
                            exponential_probability=probabilities["exponential"],
                        )
                    )
    return examples, {
        "bon_n": bon_n,
        "split_groups": split_groups,
        "skipped": skipped,
        "models": {name: asdict(model) for name, model in models.items()},
    }


def _matrix(rows: list[ReleaseExample]) -> np.ndarray:
    return np.asarray([row.features for row in rows], dtype=np.float64)


def _finite_sample_quantile(values: np.ndarray, coverage: float) -> float:
    if not 0.0 < coverage < 1.0:
        raise ValueError("Coverage must be between zero and one")
    if len(values) == 0:
        raise ValueError("Cannot calibrate with an empty validation split")
    rank = min(len(values), math.ceil((len(values) + 1) * coverage))
    return float(np.partition(values, rank - 1)[rank - 1])


def _safe_binomial_lower(probability: float, live_count: int, coverage: float) -> int:
    return int(binom.ppf(1.0 - coverage, live_count, probability))


def _summarize(rows: list[ReleaseObservation]) -> dict[str, float | int]:
    errors = [row.expected - row.actual for row in rows]
    absolute = sorted(abs(error) for error in errors)
    p90_index = max(0, math.ceil(0.90 * len(absolute)) - 1)
    total_actual = sum(row.actual for row in rows)
    captured = sum(min(row.safe_lower, row.actual) for row in rows)
    return {
        "examples": len(rows),
        "mean_actual": statistics.fmean(row.actual for row in rows),
        "mean_predicted": statistics.fmean(row.expected for row in rows),
        "mae_count": statistics.fmean(absolute),
        "rmse_count": math.sqrt(statistics.fmean(error * error for error in errors)),
        "bias_count": statistics.fmean(errors),
        "p90_absolute_error": absolute[p90_index],
        "lower_bound_safety": statistics.fmean(
            row.safe_lower <= row.actual for row in rows
        ),
        "mean_safe_release_credit": statistics.fmean(row.safe_lower for row in rows),
        "safe_release_capture": captured / max(1, total_actual),
        "positive_credit_fraction": statistics.fmean(
            row.safe_lower > 0 for row in rows
        ),
        "mean_release_overclaim": statistics.fmean(
            max(0, row.safe_lower - row.actual) for row in rows
        ),
    }


def train_release_predictor(
    traces: list[TraceDataset],
    *,
    output_dir: str | Path,
    observed_counts: list[int],
    block_size: int = 544,
    split_seed: int = 0,
    coverage: float = 0.90,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    examples, metadata = build_release_examples(
        traces,
        observed_counts=observed_counts,
        block_size=block_size,
        split_seed=split_seed,
    )
    splits = {
        name: [
            row
            for row in examples
            if split_name(row.split_key, seed=split_seed) == name
        ]
        for name in ("train", "validation", "test")
    }
    if any(not rows for rows in splits.values()):
        raise ValueError("Release predictor has an empty data split")

    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=15,
        min_samples_leaf=15,
        l2_regularization=2.0,
        random_state=split_seed,
    )
    y_train = np.asarray(
        [row.actual / row.live_count for row in splits["train"]],
        dtype=np.float64,
    )
    model.fit(_matrix(splits["train"]), y_train)

    validation_fraction = np.clip(model.predict(_matrix(splits["validation"])), 0, 1)
    validation_expected = validation_fraction * np.asarray(
        [row.live_count for row in splits["validation"]]
    )
    validation_actual = np.asarray(
        [row.actual for row in splits["validation"]], dtype=np.float64
    )
    validation_scale = np.sqrt(
        np.asarray([row.live_count for row in splits["validation"]])
    )
    validation_scores = (validation_expected - validation_actual) / validation_scale
    lower_quantiles = {}
    for observed_count in observed_counts:
        selected = np.asarray(
            [row.observed_count == observed_count for row in splits["validation"]],
            dtype=bool,
        )
        if not np.any(selected):
            raise ValueError(f"No validation rows for observed_count={observed_count}")
        lower_quantiles[str(observed_count)] = _finite_sample_quantile(
            validation_scores[selected],
            coverage,
        )

    observations: list[ReleaseObservation] = []
    test_fraction = np.clip(model.predict(_matrix(splits["test"])), 0, 1)
    for row, predicted_fraction in zip(splits["test"], test_fraction):
        expected = float(predicted_fraction * row.live_count)
        safe_lower = max(
            0,
            min(
                row.live_count,
                math.floor(
                    expected
                    - lower_quantiles[str(row.observed_count)]
                    * math.sqrt(row.live_count)
                ),
            ),
        )
        observations.append(
            ReleaseObservation(
                method="learned_conformal",
                dataset=row.dataset,
                group_id=row.group_id,
                observed_count=row.observed_count,
                actual=row.actual,
                live_count=row.live_count,
                expected=expected,
                safe_lower=safe_lower,
            )
        )
        for method, probability in (
            ("global", row.global_probability),
            ("parent_adaptive", row.parent_probability),
            ("censored_exponential", row.exponential_probability),
        ):
            observations.append(
                ReleaseObservation(
                    method=method,
                    dataset=row.dataset,
                    group_id=row.group_id,
                    observed_count=row.observed_count,
                    actual=row.actual,
                    live_count=row.live_count,
                    expected=probability * row.live_count,
                    safe_lower=_safe_binomial_lower(
                        probability,
                        row.live_count,
                        coverage,
                    ),
                )
            )

    methods = (
        "global",
        "parent_adaptive",
        "censored_exponential",
        "learned_conformal",
    )
    results: dict[str, object] = {}
    for observed_count in observed_counts:
        results[str(observed_count)] = {
            method: _summarize(
                [
                    row
                    for row in observations
                    if row.observed_count == observed_count and row.method == method
                ]
            )
            for method in methods
        }

    model_path = output_dir / "sibling_release_histgb.joblib"
    joblib.dump(
        {
            "model": model,
            "feature_names": FEATURE_NAMES,
            "block_size": block_size,
            "observed_counts": observed_counts,
            "coverage": coverage,
            "lower_conformal_quantiles_by_observed_count": lower_quantiles,
            "split_seed": split_seed,
        },
        model_path,
    )
    summary: dict[str, object] = {
        "format": "tailbon_sibling_release_predictor_v1",
        "target": "aggregate_uncensored_completions_strictly_before_next_boundary",
        "feature_names": FEATURE_NAMES,
        "observed_counts": observed_counts,
        "block_size": block_size,
        "coverage": coverage,
        "split_seed": split_seed,
        "split_examples": {name: len(rows) for name, rows in splits.items()},
        "split_groups": {
            name: len({row.split_key for row in rows}) for name, rows in splits.items()
        },
        "lower_conformal_quantiles_by_observed_count": lower_quantiles,
        "results": results,
        "trace_metadata": metadata,
        "model_path": str(model_path),
        "traces": [str(trace.path) for trace in traces],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary
