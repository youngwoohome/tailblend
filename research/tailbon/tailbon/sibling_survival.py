# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parent-adaptive survival prediction from naturally completed BoN siblings."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass

from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_ndtr, ndtr
from scipy.stats import binom

from tailbon.predictor_gate import split_name
from tailbon.trace import TraceDataset, TraceGroup, TraceSample


@dataclass(frozen=True)
class LogNormalSurvivalModel:
    log_location: float
    log_scale: float
    parent_shift_std: float

    def cdf(self, tokens: float, *, shift: float = 0.0) -> float:
        if tokens <= 0.0:
            return 0.0
        z = (math.log(tokens) - self.log_location - shift) / self.log_scale
        return float(ndtr(z))

    def survival(self, tokens: float, *, shift: float = 0.0) -> float:
        if tokens <= 0.0:
            return 1.0
        z = (math.log(tokens) - self.log_location - shift) / self.log_scale
        return float(ndtr(-z))

    def conditional_completion_probability(
        self,
        age_tokens: int,
        horizon_tokens: int,
        *,
        shift: float = 0.0,
    ) -> float:
        if horizon_tokens <= 0:
            return 0.0
        survival_at_age = self.survival(age_tokens, shift=shift)
        if survival_at_age <= 1e-12:
            return 1.0
        future_survival = self.survival(
            age_tokens + horizon_tokens,
            shift=shift,
        )
        return max(
            0.0,
            min(1.0, 1.0 - future_survival / survival_at_age),
        )


@dataclass(frozen=True)
class CountPrediction:
    expected: float
    lower: int
    upper: int
    probability: float


@dataclass(frozen=True)
class CountObservation:
    dataset: str
    group_id: str
    observed_count: int
    target: str
    method: str
    actual: int
    prediction: CountPrediction


def _sample_log_likelihood(
    log_location: float,
    log_scale: float,
    sample: TraceSample,
) -> float:
    log_tokens = math.log(max(1, sample.final_length))
    z = (log_tokens - log_location) / log_scale
    if sample.censored:
        return float(log_ndtr(-z))
    return (
        -log_tokens - math.log(log_scale) - 0.5 * math.log(2.0 * math.pi) - 0.5 * z * z
    )


def fit_global_lognormal(groups: Iterable[TraceGroup]) -> LogNormalSurvivalModel:
    groups = list(groups)
    samples = [sample for group in groups for sample in group.samples]
    if not samples:
        raise ValueError("Cannot fit a survival model without samples")
    uncensored_logs = [
        math.log(sample.final_length) for sample in samples if not sample.censored
    ]
    if len(uncensored_logs) < 2:
        raise ValueError("Need at least two uncensored samples")
    initial_location = statistics.median(uncensored_logs)
    initial_scale = max(0.1, statistics.pstdev(uncensored_logs))

    def objective(parameters: list[float]) -> float:
        location, log_scale = parameters
        scale = math.exp(log_scale)
        return -sum(
            _sample_log_likelihood(location, scale, sample) for sample in samples
        )

    result = minimize(
        objective,
        x0=[initial_location, math.log(initial_scale)],
        method="L-BFGS-B",
        bounds=[
            (
                math.log(1.0),
                math.log(max(sample.final_length for sample in samples) * 8),
            ),
            (math.log(0.05), math.log(3.0)),
        ],
    )
    if not result.success:
        raise RuntimeError(f"Global survival fit failed: {result.message}")
    location = float(result.x[0])
    scale = math.exp(float(result.x[1]))

    parent_locations = []
    for group in groups:
        event_logs = [
            math.log(sample.final_length)
            for sample in group.samples
            if not sample.censored
        ]
        if len(event_logs) >= max(2, len(group.samples) // 4):
            parent_locations.append(statistics.median(event_logs))
    parent_shift_std = (
        max(0.1, statistics.pstdev(parent_locations))
        if len(parent_locations) > 1
        else 0.5
    )
    return LogNormalSurvivalModel(location, scale, parent_shift_std)


def fit_parent_shift(
    model: LogNormalSurvivalModel,
    event_lengths: list[int],
    *,
    censor_time: int,
    total_siblings: int,
) -> float:
    """Fit one parent-specific AFT shift with live siblings right-censored."""
    if not event_lengths:
        return 0.0
    if len(event_lengths) >= total_siblings:
        raise ValueError("At least one sibling must remain live")
    live_count = total_siblings - len(event_lengths)
    prior_variance = model.parent_shift_std * model.parent_shift_std

    def objective(shift: float) -> float:
        event_log_likelihood = 0.0
        for length in event_lengths:
            log_length = math.log(max(1, length))
            z = (log_length - model.log_location - shift) / model.log_scale
            event_log_likelihood += (
                -log_length
                - math.log(model.log_scale)
                - 0.5 * math.log(2.0 * math.pi)
                - 0.5 * z * z
            )
        censor_z = (
            math.log(max(1, censor_time)) - model.log_location - shift
        ) / model.log_scale
        censor_log_likelihood = live_count * float(log_ndtr(-censor_z))
        prior = -0.5 * shift * shift / prior_variance
        return -(event_log_likelihood + censor_log_likelihood + prior)

    result = minimize_scalar(
        objective,
        bounds=(-3.0, 3.0),
        method="bounded",
        options={"xatol": 1e-5},
    )
    if not result.success:
        raise RuntimeError("Parent survival shift fit failed")
    return float(result.x)


def predict_completion_count(
    probability: float,
    live_count: int,
    *,
    interval: float = 0.90,
) -> CountPrediction:
    probability = max(0.0, min(1.0, probability))
    tail = (1.0 - interval) / 2.0
    return CountPrediction(
        expected=live_count * probability,
        lower=int(binom.ppf(tail, live_count, probability)),
        upper=int(binom.ppf(1.0 - tail, live_count, probability)),
        probability=probability,
    )


def exponential_completion_probability(
    event_lengths: list[int],
    *,
    censor_time: int,
    total_siblings: int,
    horizon_tokens: int,
) -> float:
    live_count = total_siblings - len(event_lengths)
    exposure = sum(event_lengths) + live_count * censor_time
    hazard = len(event_lengths) / max(1.0, exposure)
    return 1.0 - math.exp(-hazard * horizon_tokens)


def _event_prefix(
    group: TraceGroup, observed_count: int
) -> tuple[list[int], int] | None:
    event_lengths = sorted(
        sample.final_length for sample in group.samples if not sample.censored
    )
    if len(event_lengths) < observed_count:
        return None
    observed = event_lengths[:observed_count]
    return observed, observed[-1]


def _actual_completions(
    group: TraceGroup,
    *,
    age_tokens: int,
    horizon_tokens: int,
    strict: bool = False,
) -> int | None:
    boundary = age_tokens + horizon_tokens
    if any(
        sample.censored and boundary >= sample.final_length for sample in group.samples
    ):
        return None
    if strict:
        return sum(
            not sample.censored and age_tokens < sample.final_length < boundary
            for sample in group.samples
        )
    return sum(
        not sample.censored and age_tokens < sample.final_length <= boundary
        for sample in group.samples
    )


def evaluate_sibling_survival(
    traces: list[TraceDataset],
    *,
    observed_counts: list[int],
    horizons: list[int],
    block_size: int = 544,
    split_seed: int = 0,
    interval: float = 0.90,
) -> dict[str, object]:
    if not traces:
        raise ValueError("No traces supplied")
    bon_values = {trace.bon_n for trace in traces}
    if len(bon_values) != 1:
        raise ValueError(f"Mixed BoN widths are not supported: {sorted(bon_values)}")
    bon_n = next(iter(bon_values))
    if any(count <= 0 or count >= bon_n for count in observed_counts):
        raise ValueError("Observed counts must be between zero and BoN width")

    models: dict[str, LogNormalSurvivalModel] = {}
    split_counts: dict[str, dict[str, int]] = {}
    for trace in traces:
        train_groups = [
            group
            for group in trace.groups
            if split_name(group.prompt_sha256 or group.group_id, seed=split_seed)
            == "train"
        ]
        test_groups = [
            group
            for group in trace.groups
            if split_name(group.prompt_sha256 or group.group_id, seed=split_seed)
            == "test"
        ]
        models[trace.name] = fit_global_lognormal(train_groups)
        split_counts[trace.name] = {
            "train": len(train_groups),
            "test": len(test_groups),
        }

    observations: list[CountObservation] = []
    skipped: dict[str, int] = {
        "insufficient_completions": 0,
        "ambiguous_cap_censoring": 0,
    }
    for trace in traces:
        model = models[trace.name]
        test_groups = [
            group
            for group in trace.groups
            if split_name(group.prompt_sha256 or group.group_id, seed=split_seed)
            == "test"
        ]
        for group in test_groups:
            prompt_length = group.samples[0].prompt_length
            for observed_count in observed_counts:
                prefix = _event_prefix(group, observed_count)
                if prefix is None:
                    skipped["insufficient_completions"] += 1
                    continue
                event_lengths, age = prefix
                parent_shift = fit_parent_shift(
                    model,
                    event_lengths,
                    censor_time=age,
                    total_siblings=bon_n,
                )
                target_horizons = {f"h{horizon}": horizon for horizon in horizons}
                distance = block_size - ((prompt_length + age - 1) % block_size)
                target_horizons["next_boundary"] = distance
                for target, horizon in target_horizons.items():
                    actual = _actual_completions(
                        group,
                        age_tokens=age,
                        horizon_tokens=horizon,
                        strict=target == "next_boundary",
                    )
                    if actual is None:
                        skipped["ambiguous_cap_censoring"] += 1
                        continue
                    probabilities = {
                        "global": model.conditional_completion_probability(
                            age, horizon
                        ),
                        "parent_adaptive": model.conditional_completion_probability(
                            age,
                            horizon,
                            shift=parent_shift,
                        ),
                        "censored_exponential": exponential_completion_probability(
                            event_lengths,
                            censor_time=age,
                            total_siblings=bon_n,
                            horizon_tokens=horizon,
                        ),
                    }
                    for method, probability in probabilities.items():
                        observations.append(
                            CountObservation(
                                dataset=trace.name,
                                group_id=group.group_id,
                                observed_count=observed_count,
                                target=target,
                                method=method,
                                actual=actual,
                                prediction=predict_completion_count(
                                    probability,
                                    bon_n - observed_count,
                                    interval=interval,
                                ),
                            )
                        )

    results: dict[str, object] = {}
    for observed_count in observed_counts:
        count_results: dict[str, object] = {}
        results[str(observed_count)] = count_results
        targets = sorted(
            {row.target for row in observations if row.observed_count == observed_count}
        )
        for target in targets:
            target_results: dict[str, object] = {}
            count_results[target] = target_results
            for method in ("global", "censored_exponential", "parent_adaptive"):
                rows = [
                    row
                    for row in observations
                    if row.observed_count == observed_count
                    and row.target == target
                    and row.method == method
                ]
                if rows:
                    target_results[method] = summarize_count_observations(rows)

    return {
        "format": "tailbon_sibling_survival_gate_v1",
        "bon_n": bon_n,
        "observed_counts": observed_counts,
        "horizons": horizons,
        "block_size": block_size,
        "interval": interval,
        "split_seed": split_seed,
        "split_groups": split_counts,
        "models": {
            dataset: {
                "log_location": model.log_location,
                "log_scale": model.log_scale,
                "parent_shift_std": model.parent_shift_std,
            }
            for dataset, model in models.items()
        },
        "skipped": skipped,
        "results": results,
        "traces": [str(trace.path) for trace in traces],
    }


def summarize_count_observations(
    rows: list[CountObservation],
) -> dict[str, float | int]:
    errors = [row.prediction.expected - row.actual for row in rows]
    absolute = sorted(abs(error) for error in errors)
    p90_index = max(0, math.ceil(0.90 * len(absolute)) - 1)
    return {
        "examples": len(rows),
        "mean_actual": statistics.fmean(row.actual for row in rows),
        "mean_predicted": statistics.fmean(row.prediction.expected for row in rows),
        "mae_count": statistics.fmean(absolute),
        "rmse_count": math.sqrt(statistics.fmean(error * error for error in errors)),
        "bias_count": statistics.fmean(errors),
        "p90_absolute_error": absolute[p90_index],
        "interval_coverage": statistics.fmean(
            row.prediction.lower <= row.actual <= row.prediction.upper for row in rows
        ),
        "mean_interval_width": statistics.fmean(
            row.prediction.upper - row.prediction.lower for row in rows
        ),
    }
