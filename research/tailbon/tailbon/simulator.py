# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capacity-constrained trace-driven decoder simulator."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from tailbon.scheduler import Scheduler
from tailbon.state import GroupState, SampleState
from tailbon.trace import TraceDataset


@dataclass(frozen=True)
class SimulationConfig:
    batch_size: int = 256
    decision_quantum: int = 16
    low_occupancy_threshold: int | None = None
    max_groups_per_dataset: int | None = None


@dataclass(frozen=True)
class SimulationResult:
    policy: str
    batch_size: int
    decision_quantum: int
    warmup_tokens: int
    warmup_steps: int
    bct_steps: int
    ideal_bct_lower_bound: int
    tail_gap_steps: int
    total_generated_tokens: int
    average_active_sequences: float
    utilization_proxy: float
    low_occupancy_fraction: float
    final_10pct_utilization_proxy: float
    scheduler_decisions: int
    groups: int
    branches: int
    censored_branches: int
    censored_branch_fraction: float

    def to_dict(self) -> dict[str, int | float | str]:
        return asdict(self)


def run_simulation(
    traces: list[TraceDataset],
    scheduler: Scheduler,
    config: SimulationConfig,
) -> SimulationResult:
    if config.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if config.decision_quantum <= 0:
        raise ValueError("decision_quantum must be positive")

    group_states: dict[str, GroupState] = {}
    sample_states: list[SampleState] = []
    for trace in traces:
        groups = trace.groups
        if config.max_groups_per_dataset is not None:
            groups = groups[: config.max_groups_per_dataset]
        for trace_group in groups:
            states = [SampleState(sample) for sample in trace_group.samples]
            group_states[trace_group.group_id] = GroupState(
                group_id=trace_group.group_id,
                samples=states,
            )
            sample_states.extend(states)
    if not sample_states:
        raise ValueError("No samples selected for simulation")

    total_tokens = sum(sample.trace.final_length for sample in sample_states)
    longest = max(sample.trace.final_length for sample in sample_states)
    ideal_bct = max(longest, math.ceil(total_tokens / config.batch_size))
    occupancy: list[int] = []
    decisions = 0

    warmup_steps = 0
    if scheduler.warmup_tokens > 0:
        warmup_steps, warmup_decisions = _run_warmup(
            sample_states,
            scheduler.warmup_tokens,
            config,
            occupancy,
        )
        decisions += warmup_decisions

    main_steps = 0
    while True:
        candidates = [sample for sample in sample_states if not sample.finished]
        if not candidates:
            break
        batch = scheduler.select_batch(
            candidates,
            group_states,
            config.batch_size,
        )
        if not batch:
            raise RuntimeError(f"Scheduler {scheduler.name} returned an empty batch")
        elapsed = _advance_batch(batch, config.decision_quantum, occupancy)
        main_steps += elapsed
        decisions += 1

    bct = warmup_steps + main_steps
    threshold = config.low_occupancy_threshold
    if threshold is None:
        threshold = max(1, config.batch_size // 4)
    low_fraction = sum(value < threshold for value in occupancy) / max(
        1, len(occupancy)
    )
    tail_start = int(len(occupancy) * 0.90)
    tail_occupancy = occupancy[tail_start:] or occupancy
    return SimulationResult(
        policy=scheduler.name,
        batch_size=config.batch_size,
        decision_quantum=config.decision_quantum,
        warmup_tokens=scheduler.warmup_tokens,
        warmup_steps=warmup_steps,
        bct_steps=bct,
        ideal_bct_lower_bound=ideal_bct,
        tail_gap_steps=bct - ideal_bct,
        total_generated_tokens=total_tokens,
        average_active_sequences=total_tokens / max(1, bct),
        utilization_proxy=total_tokens / max(1, bct * config.batch_size),
        low_occupancy_fraction=low_fraction,
        final_10pct_utilization_proxy=(
            sum(tail_occupancy) / max(1, len(tail_occupancy) * config.batch_size)
        ),
        scheduler_decisions=decisions,
        groups=len(group_states),
        branches=len(sample_states),
        censored_branches=sum(sample.trace.censored for sample in sample_states),
        censored_branch_fraction=sum(sample.trace.censored for sample in sample_states)
        / len(sample_states),
    )


def _run_warmup(
    samples: list[SampleState],
    warmup_tokens: int,
    config: SimulationConfig,
    occupancy: list[int],
) -> tuple[int, int]:
    elapsed_total = 0
    decisions = 0
    while True:
        candidates = [
            sample
            for sample in samples
            if not sample.finished and sample.current_length < warmup_tokens
        ]
        if not candidates:
            return elapsed_total, decisions
        candidates.sort(key=lambda sample: (sample.current_length, sample.trace.order))
        batch = candidates[: config.batch_size]
        maximum_advance = min(
            config.decision_quantum,
            min(warmup_tokens - sample.current_length for sample in batch),
        )
        elapsed = _advance_batch(batch, maximum_advance, occupancy)
        elapsed_total += elapsed
        decisions += 1


def _advance_batch(
    batch: list[SampleState],
    quantum: int,
    occupancy: list[int],
) -> int:
    elapsed = min(quantum, max(sample.remaining for sample in batch))
    remaining_before = [sample.remaining for sample in batch]
    for offset in range(1, elapsed + 1):
        occupancy.append(sum(remaining >= offset for remaining in remaining_before))
    for sample in batch:
        sample.current_length += min(elapsed, sample.remaining)
    return elapsed
