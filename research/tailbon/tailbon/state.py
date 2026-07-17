# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mutable state used by the trace-driven simulator."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from tailbon.trace import TraceSample


@dataclass
class SampleState:
    trace: TraceSample
    current_length: int = 0
    predicted_tail_score: float = 0.0

    @property
    def remaining(self) -> int:
        return max(0, self.trace.final_length - self.current_length)

    @property
    def finished(self) -> bool:
        return self.remaining == 0


@dataclass
class GroupState:
    group_id: str
    samples: list[SampleState]

    @property
    def finished_samples(self) -> list[SampleState]:
        return [sample for sample in self.samples if sample.finished]

    @property
    def unfinished_samples(self) -> list[SampleState]:
        return [sample for sample in self.samples if not sample.finished]

    def runtime_features(self, sample: SampleState) -> dict[str, float | None]:
        finished_lengths = [item.trace.final_length for item in self.finished_samples]
        live_siblings = sum(
            not item.finished for item in self.samples if item is not sample
        )
        features: dict[str, float | None] = {
            "finished_sibling_count": float(
                sum(item.finished for item in self.samples if item is not sample)
            ),
            "live_sibling_count": float(live_siblings),
            "live_branch_count": float(len(self.unfinished_samples)),
            "survival_fraction": len(self.unfinished_samples)
            / max(1, len(self.samples)),
            "branch_survived_sibling_count": float(
                sum(
                    item.finished and item.trace.final_length <= sample.current_length
                    for item in self.samples
                    if item is not sample
                )
            ),
            "completed_sibling_length_mean": None,
            "completed_sibling_length_min": None,
            "completed_sibling_length_max": None,
            "completed_sibling_length_p50": None,
            "completed_sibling_length_p90": None,
        }
        if finished_lengths:
            ordered = sorted(finished_lengths)
            features.update(
                {
                    "completed_sibling_length_mean": statistics.mean(ordered),
                    "completed_sibling_length_min": float(ordered[0]),
                    "completed_sibling_length_max": float(ordered[-1]),
                    "completed_sibling_length_p50": statistics.median(ordered),
                    "completed_sibling_length_p90": _percentile(ordered, 0.90),
                }
            )
        return features


def _percentile(ordered: list[int], q: float) -> float:
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight
