# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.v1.core.sched.sibling_release_predictor import SiblingReleaseEstimator


def test_estimator_produces_a_conservative_release_count():
    estimator = SiblingReleaseEstimator(block_size=544)

    prediction = estimator.predict(
        [10, 20, 30, 40],
        total_siblings=32,
        prompt_tokens=100,
        current_output_tokens=40,
    )

    assert prediction is not None
    assert prediction.observed_count == 4
    assert prediction.expected_completions == pytest.approx(8.500185758991435)
    assert prediction.safe_completions == 4
    assert prediction.boundary_output_tokens == 445


def test_estimator_requires_exactly_four_natural_completions():
    estimator = SiblingReleaseEstimator(block_size=544)

    assert (
        estimator.predict(
            [10, 20, 30],
            total_siblings=32,
            prompt_tokens=100,
            current_output_tokens=40,
        )
        is None
    )
    assert (
        estimator.predict(
            [10, 20, 30, 40, 50],
            total_siblings=32,
            prompt_tokens=100,
            current_output_tokens=50,
        )
        is None
    )


def test_estimator_reconditions_on_survival_without_new_completions():
    estimator = SiblingReleaseEstimator(block_size=544)

    initial = estimator.predict(
        [10, 20, 30, 40],
        total_siblings=32,
        prompt_tokens=100,
        current_output_tokens=40,
    )
    later = estimator.predict(
        [10, 20, 30, 40],
        total_siblings=32,
        prompt_tokens=100,
        current_output_tokens=80,
    )

    assert initial is not None and later is not None
    assert later.expected_completions < initial.expected_completions
