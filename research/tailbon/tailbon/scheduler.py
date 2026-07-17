# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduling policies for the trace-driven simulator."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Protocol

from tailbon.predictor import TailPredictor
from tailbon.state import GroupState, SampleState


class Scheduler(Protocol):
    name: str
    warmup_tokens: int

    def select_batch(
        self,
        candidates: list[SampleState],
        groups: dict[str, GroupState],
        batch_size: int,
    ) -> list[SampleState]: ...


@dataclass(frozen=True)
class FCFSScheduler:
    name: str = "fcfs"
    warmup_tokens: int = 0

    def select_batch(self, candidates, groups, batch_size):
        del groups
        return sorted(candidates, key=lambda sample: sample.trace.order)[:batch_size]


@dataclass(frozen=True)
class RandomStaticScheduler:
    seed: int = 0
    name: str = "random"
    warmup_tokens: int = 0

    def select_batch(self, candidates, groups, batch_size):
        del groups
        return sorted(candidates, key=self._key)[:batch_size]

    def _key(self, sample: SampleState) -> tuple[int, int]:
        digest = hashlib.sha256(
            f"{self.seed}:{sample.trace.order}".encode("ascii")
        ).digest()
        return int.from_bytes(digest[:8], "big"), sample.trace.order


@dataclass(frozen=True)
class OracleLongestFirstScheduler:
    name: str = "oracle_longest_first"
    warmup_tokens: int = 0

    def select_batch(self, candidates, groups, batch_size):
        del groups
        return sorted(
            candidates,
            key=lambda sample: (-sample.trace.final_length, sample.trace.order),
        )[:batch_size]


@dataclass(frozen=True)
class OracleLongestRemainingScheduler:
    name: str = "oracle_longest_remaining"
    warmup_tokens: int = 0

    def select_batch(self, candidates, groups, batch_size):
        del groups
        return sorted(
            candidates,
            key=lambda sample: (-sample.remaining, sample.trace.order),
        )[:batch_size]


@dataclass(frozen=True)
class TailAwareScheduler:
    predictor: TailPredictor
    warmup_tokens: int = 128
    name: str = "tail_aware"
    cache_by_checkpoint: bool = False
    _score_cache: dict[tuple[object, ...], float] = field(
        default_factory=dict,
        compare=False,
        repr=False,
    )

    def select_batch(self, candidates, groups, batch_size):
        for sample in candidates:
            group = groups[sample.trace.group_id]
            if self.cache_by_checkpoint:
                checkpoint = sample.trace.checkpoint_at_or_before(sample.current_length)
                checkpoint_tokens = (
                    checkpoint.generated_tokens if checkpoint is not None else -1
                )
                finished_signature = tuple(
                    item.trace.sample_id for item in group.samples if item.finished
                )
                key = (
                    sample.trace.order,
                    checkpoint_tokens,
                    finished_signature,
                )
                score = self._score_cache.get(key)
                if score is None:
                    score = self.predictor.score(sample, group)
                    self._score_cache[key] = score
                sample.predicted_tail_score = score
            else:
                sample.predicted_tail_score = self.predictor.score(sample, group)
        return sorted(
            candidates,
            key=lambda sample: (-sample.predicted_tail_score, sample.trace.order),
        )[:batch_size]
