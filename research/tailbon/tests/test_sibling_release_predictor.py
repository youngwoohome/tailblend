# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
from tailbon.sibling_release_predictor import (
    _finite_sample_quantile,
    _safe_binomial_lower,
)


def test_finite_sample_quantile_uses_conformal_rank():
    values = np.arange(9, dtype=np.float64)

    assert _finite_sample_quantile(values, 0.80) == 7.0


def test_safe_binomial_lower_is_more_conservative_at_higher_coverage():
    lower_90 = _safe_binomial_lower(0.5, 20, 0.90)
    lower_95 = _safe_binomial_lower(0.5, 20, 0.95)

    assert lower_95 <= lower_90 < 10
