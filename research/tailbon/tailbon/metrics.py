# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tail characterization and simulator metrics."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable

from tailbon.trace import TraceDataset


def percentile(values: Iterable[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def characterize_trace(trace: TraceDataset) -> dict[str, float | int | str]:
    samples = trace.samples
    lengths = [sample.final_length for sample in samples]
    group_ratios: list[float] = []
    max_second_gaps: list[int] = []
    censored_groups = 0
    for group in trace.groups:
        group_lengths = sorted(sample.final_length for sample in group.samples)
        group_ratios.append(
            group_lengths[-1] / max(1.0, statistics.median(group_lengths))
        )
        max_second_gaps.append(group_lengths[-1] - group_lengths[-2])
        censored_groups += int(any(sample.censored for sample in group.samples))

    p50 = percentile(lengths, 0.50)
    p95 = percentile(lengths, 0.95)
    p99 = percentile(lengths, 0.99)
    return {
        "dataset": trace.name,
        "path": str(trace.path),
        "groups": len(trace.groups),
        "branches": len(samples),
        "bon_n": trace.bon_n,
        "max_tokens": trace.max_tokens,
        "p50_length": p50,
        "p95_length": p95,
        "p99_length": p99,
        "p95_p50_ratio": p95 / max(1.0, p50),
        "p99_p50_ratio": p99 / max(1.0, p50),
        "censored_branches": sum(sample.censored for sample in samples),
        "censored_branch_fraction": sum(sample.censored for sample in samples)
        / max(1, len(samples)),
        "censored_groups": censored_groups,
        "censored_group_fraction": censored_groups / max(1, len(trace.groups)),
        "median_group_max_median_ratio": statistics.median(group_ratios),
        "p90_group_max_median_ratio": percentile(group_ratios, 0.90),
        "median_max_second_gap": statistics.median(max_second_gaps),
        "p90_max_second_gap": percentile(max_second_gaps, 0.90),
    }
