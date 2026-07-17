# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Training-free conservative BoN sibling release estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SiblingReleasePrediction:
    observed_count: int
    expected_completions: float
    safe_completions: int
    boundary_output_tokens: int


class SiblingReleaseEstimator:
    """Estimate near-boundary releases from within-parent survival exposure.

    Four natural completions provide event times, while each live sibling is
    right-censored at its current output length. A one-sided lower confidence
    bound on the exponential hazard is converted to a lower predictive
    quantile for the number of completions before the next cache boundary.
    """

    observed_count = 4
    # 0.5 * chi2.ppf(0.025, 2 * observed_count). This allocates half of a
    # 5% error budget to estimating the hazard without requiring scipy online.
    _HAZARD_LOWER_NUMERATOR = 1.0898653736263249
    _COUNT_LOWER_TAIL = 0.025

    def __init__(self, block_size: int) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = block_size

    def predict(
        self,
        event_lengths: list[int],
        *,
        total_siblings: int,
        prompt_tokens: int,
        current_output_tokens: int,
    ) -> SiblingReleasePrediction | None:
        if len(event_lengths) != self.observed_count:
            return None
        observed = sorted(event_lengths)
        age = current_output_tokens
        if age < observed[-1]:
            return None
        live_count = total_siblings - self.observed_count
        if live_count <= 0:
            return None

        horizon = self.block_size - ((prompt_tokens + age - 1) % self.block_size)
        exposure = sum(observed) + live_count * age
        hazard_lower = self._HAZARD_LOWER_NUMERATOR / max(1.0, exposure)
        completion_probability = -math.expm1(-hazard_lower * horizon)
        expected = live_count * completion_probability
        safe = self._binomial_lower_quantile(
            live_count,
            completion_probability,
            self._COUNT_LOWER_TAIL,
        )
        return SiblingReleasePrediction(
            observed_count=self.observed_count,
            expected_completions=expected,
            safe_completions=safe,
            boundary_output_tokens=age + horizon,
        )

    @staticmethod
    def _binomial_lower_quantile(
        trials: int,
        probability: float,
        tail_probability: float,
    ) -> int:
        if probability <= 0.0:
            return 0
        if probability >= 1.0:
            return trials
        cumulative = 0.0
        failure_probability = 1.0 - probability
        for count in range(trials + 1):
            cumulative += (
                math.comb(trials, count)
                * probability**count
                * failure_probability ** (trials - count)
            )
            if cumulative >= tail_probability:
                return count
        return trials
