# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online tail-score predictors used by simulator schedulers."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from tailbon.state import GroupState, SampleState

MODEL_FEATURES = [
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

SCHEDULER_FEATURES = [
    "generated_tokens",
    "prompt_token_count",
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


class TailPredictor(Protocol):
    def score(self, sample: SampleState, group: GroupState) -> float: ...


@dataclass(frozen=True)
class RandomTailPredictor:
    seed: int = 0

    def score(self, sample: SampleState, group: GroupState) -> float:
        del group
        digest = hashlib.sha256(
            f"{self.seed}:{sample.trace.order}".encode("ascii")
        ).digest()
        return int.from_bytes(digest[:8], "big") / float(2**64)


@dataclass(frozen=True)
class HeuristicTailPredictor:
    global_median_length: float
    global_p90_length: float

    def score(self, sample: SampleState, group: GroupState) -> float:
        score = sample.current_length / max(1.0, self.global_median_length)
        if sample.current_length >= self.global_p90_length:
            score += 2.0
        finished = [item.trace.final_length for item in group.finished_samples]
        if finished:
            score += sample.current_length / max(1.0, statistics.median(finished))
            score += len(finished) / max(1, len(group.samples))
        return score


def extract_features(
    sample: SampleState,
    group: GroupState,
) -> dict[str, float | None]:
    checkpoint = sample.trace.checkpoint_at_or_before(sample.current_length)
    raw = dict(checkpoint.features) if checkpoint is not None else {}
    raw.update(group.runtime_features(sample))
    # The model is trained on checkpoint snapshots. Hold the position feature
    # constant between checkpoints instead of inventing unsupported values.
    raw["generated_tokens"] = float(
        checkpoint.generated_tokens if checkpoint is not None else sample.current_length
    )
    raw["prompt_token_count"] = float(sample.trace.prompt_length)
    return {name: _to_float(raw.get(name)) for name in MODEL_FEATURES}


@dataclass(frozen=True)
class LinearTailPredictor:
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float

    @classmethod
    def load(cls, path: str | Path) -> LinearTailPredictor:
        with Path(path).open(encoding="utf-8") as handle:
            raw = json.load(handle)
        return cls(
            feature_names=tuple(raw["feature_names"]),
            means=tuple(float(value) for value in raw["means"]),
            scales=tuple(float(value) for value in raw["scales"]),
            weights=tuple(float(value) for value in raw["weights"]),
            bias=float(raw["bias"]),
        )

    def score(self, sample: SampleState, group: GroupState) -> float:
        features = extract_features(sample, group)
        logit = self.bias
        for name, mean, scale, weight in zip(
            self.feature_names,
            self.means,
            self.scales,
            self.weights,
        ):
            value = features.get(name)
            normalized = 0.0 if value is None else (value - mean) / scale
            logit += weight * normalized
        return logit


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
