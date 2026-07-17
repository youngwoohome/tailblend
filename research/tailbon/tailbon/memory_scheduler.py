# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Active-set policies for the memory-aware replay simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

from tailbon.predictor import TailPredictor
from tailbon.state import GroupState, SampleState


class MemoryCandidate(Protocol):
    sample: SampleState
    resident: bool
    resident_kv_tokens: int
    eligible_step: int

    @property
    def profiled(self) -> bool: ...


class MemoryPolicy(Protocol):
    name: str
    warmup_tokens: int

    def admission_key(
        self,
        candidate: MemoryCandidate,
        groups: dict[str, GroupState],
    ) -> tuple[object, ...]: ...

    def select_active(
        self,
        candidates: list[MemoryCandidate],
        groups: dict[str, GroupState],
        target_width: int,
    ) -> list[MemoryCandidate]: ...

    def preemption_key(
        self,
        candidate: MemoryCandidate,
        groups: dict[str, GroupState],
        selected_ids: set[int],
    ) -> tuple[object, ...]: ...


@dataclass(frozen=True)
class MemoryFCFSPolicy:
    name: str = "memory_fcfs"
    warmup_tokens: int = 0

    def admission_key(self, candidate, groups):
        del groups
        return (candidate.sample.trace.order,)

    def select_active(self, candidates, groups, target_width):
        del groups
        return sorted(candidates, key=lambda item: item.sample.trace.order)[
            :target_width
        ]

    def preemption_key(self, candidate, groups, selected_ids):
        del groups
        # Prefer a non-selected, recently admitted context with substantial KV.
        return (
            id(candidate) in selected_ids,
            -candidate.sample.trace.order,
            -candidate.resident_kv_tokens,
        )


@dataclass(frozen=True)
class MemoryOracleLPTPolicy:
    name: str = "memory_oracle_lpt"
    warmup_tokens: int = 0

    def admission_key(self, candidate, groups):
        del groups
        return (
            -candidate.sample.trace.final_length,
            candidate.sample.trace.order,
        )

    def select_active(self, candidates, groups, target_width):
        del groups
        return sorted(
            candidates,
            key=lambda item: (
                -item.sample.remaining,
                item.sample.trace.order,
            ),
        )[:target_width]

    def preemption_key(self, candidate, groups, selected_ids):
        del groups
        return (
            id(candidate) in selected_ids,
            candidate.sample.remaining,
            -candidate.resident_kv_tokens,
            -candidate.sample.trace.order,
        )


@dataclass
class MemoryTailQuotaPolicy:
    """Probe candidates, protect likely tails, then fill with local siblings."""

    predictor: TailPredictor | None = None
    warmup_tokens: int = 128
    tail_fraction: float = 0.25
    probe_fraction: float = 0.25
    preserve_parent_locality: bool = True
    oracle_scores: bool = False
    name: str = "memory_tail_quota"
    _score_cache: dict[tuple[int, int, tuple[int, ...]], float] = field(
        default_factory=dict,
        repr=False,
    )

    def __post_init__(self) -> None:
        if not 0.0 <= self.tail_fraction <= 1.0:
            raise ValueError("tail_fraction must be in [0, 1]")
        if not 0.0 <= self.probe_fraction <= 1.0:
            raise ValueError("probe_fraction must be in [0, 1]")
        if (
            self.tail_fraction > 0.0
            and not self.oracle_scores
            and self.predictor is None
        ):
            raise ValueError("A predictor is required when oracle_scores is false")

    def admission_key(self, candidate, groups):
        del groups
        return (candidate.sample.trace.order,)

    def select_active(self, candidates, groups, target_width):
        if target_width <= 0:
            return []
        selected: list[MemoryCandidate] = []
        selected_ids: set[int] = set()

        unprofiled = [item for item in candidates if not item.profiled]
        profiled = [item for item in candidates if item.profiled]
        probe_slots = min(
            len(unprofiled),
            max(1, math.ceil(target_width * self.probe_fraction)) if unprofiled else 0,
        )
        self._extend_unique(
            selected,
            selected_ids,
            sorted(unprofiled, key=lambda item: item.sample.trace.order)[:probe_slots],
        )

        scored = []
        if self.tail_fraction > 0.0:
            scored = sorted(
                profiled,
                key=lambda item: (
                    -self._score(item, groups),
                    item.sample.trace.order,
                ),
            )
        tail_slots = min(len(scored), math.ceil(target_width * self.tail_fraction))
        self._extend_unique(selected, selected_ids, scored[:tail_slots])

        remaining_slots = target_width - len(selected)
        if remaining_slots > 0:
            selected_groups = {item.sample.trace.group_id for item in selected}
            fillers = sorted(
                candidates,
                key=lambda item: self._filler_key(item, selected_groups),
            )
            self._extend_unique(
                selected,
                selected_ids,
                fillers,
                limit=target_width,
            )
        return selected[:target_width]

    def preemption_key(self, candidate, groups, selected_ids):
        score = self._score(candidate, groups) if candidate.profiled else 0.0
        return (
            id(candidate) in selected_ids,
            score,
            -candidate.resident_kv_tokens,
            -candidate.sample.trace.order,
        )

    def _score(
        self,
        candidate: MemoryCandidate,
        groups: dict[str, GroupState],
    ) -> float:
        sample = candidate.sample
        if self.oracle_scores:
            return float(sample.remaining)
        if self.predictor is None:
            return 0.0
        group = groups[sample.trace.group_id]
        checkpoint = sample.trace.checkpoint_at_or_before(sample.current_length)
        checkpoint_tokens = checkpoint.generated_tokens if checkpoint else -1
        finished = tuple(
            item.trace.sample_id for item in group.samples if item.finished
        )
        key = (sample.trace.order, checkpoint_tokens, finished)
        score = self._score_cache.get(key)
        if score is None:
            score = self.predictor.score(sample, group)
            self._score_cache[key] = score
        sample.predicted_tail_score = score
        return score

    def _filler_key(
        self,
        candidate: MemoryCandidate,
        selected_groups: set[str],
    ) -> tuple[object, ...]:
        same_parent = candidate.sample.trace.group_id in selected_groups
        locality_rank = 0 if self.preserve_parent_locality and same_parent else 1
        return (locality_rank, candidate.sample.trace.order)

    @staticmethod
    def _extend_unique(
        selected: list[MemoryCandidate],
        selected_ids: set[int],
        candidates: list[MemoryCandidate],
        limit: int | None = None,
    ) -> None:
        for candidate in candidates:
            if id(candidate) in selected_ids:
                continue
            selected.append(candidate)
            selected_ids.add(id(candidate))
            if limit is not None and len(selected) >= limit:
                return
