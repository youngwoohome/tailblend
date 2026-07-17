# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from tailbon.sibling_survival import (
    CountObservation,
    LogNormalSurvivalModel,
    fit_parent_shift,
    predict_completion_count,
    summarize_count_observations,
)


def test_conditional_completion_probability_increases_with_horizon():
    model = LogNormalSurvivalModel(7.0, 0.6, 0.4)

    short = model.conditional_completion_probability(512, 128)
    long = model.conditional_completion_probability(512, 544)

    assert 0.0 < short < long < 1.0


def test_parent_shift_uses_censoring_to_distinguish_slow_parent():
    model = LogNormalSurvivalModel(7.0, 0.5, 0.5)
    fast_shift = fit_parent_shift(
        model,
        [300, 400, 500, 600],
        censor_time=600,
        total_siblings=16,
    )
    slow_shift = fit_parent_shift(
        model,
        [900, 1000, 1100, 1200],
        censor_time=1200,
        total_siblings=16,
    )

    assert fast_shift < slow_shift
    assert model.conditional_completion_probability(
        600, 272, shift=fast_shift
    ) > model.conditional_completion_probability(1200, 272, shift=slow_shift)


def test_count_summary_reports_coverage_and_error():
    rows = [
        CountObservation(
            dataset="test",
            group_id=str(index),
            observed_count=4,
            target="h272",
            method="parent_adaptive",
            actual=actual,
            prediction=predict_completion_count(0.25, 12),
        )
        for index, actual in enumerate((2, 3, 4))
    ]

    summary = summarize_count_observations(rows)

    assert summary["examples"] == 3
    assert summary["mae_count"] == 2 / 3
    assert 0.0 <= summary["interval_coverage"] <= 1.0
