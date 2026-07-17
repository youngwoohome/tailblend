# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV-aware active-window simulator for bounded parallel generation traces."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from tailbon.memory_scheduler import MemoryPolicy
from tailbon.metrics import percentile
from tailbon.state import GroupState, SampleState
from tailbon.trace import TraceDataset


@dataclass
class MemorySampleState:
    sample: SampleState
    warmup_tokens: int
    resident: bool = False
    resident_kv_tokens: int = 0
    recompute_remaining: int = 0
    recomputing: bool = False
    admissions: int = 0
    preemptions: int = 0
    eligible_step: int = 0

    @property
    def profiled(self) -> bool:
        return self.sample.current_length >= self.warmup_tokens

    @property
    def finished(self) -> bool:
        return self.sample.finished

    @property
    def context_tokens(self) -> int:
        return self.sample.trace.prompt_length + self.sample.current_length


@dataclass(frozen=True)
class MemorySimulationConfig:
    target_batch_size: int = 256
    max_resident_samples: int = 320
    kv_budget_tokens: int = 2_411_104
    decision_quantum: int = 16
    dynamic_width: bool = True
    min_batch_size: int = 64
    kv_high_watermark: float = 0.85
    kv_critical_watermark: float = 0.95
    low_occupancy_threshold: int | None = None
    max_groups_per_dataset: int | None = None

    def validate(self) -> None:
        if self.target_batch_size <= 0:
            raise ValueError("target_batch_size must be positive")
        if self.max_resident_samples < self.target_batch_size:
            raise ValueError("max_resident_samples must be >= target_batch_size")
        if self.kv_budget_tokens <= 0:
            raise ValueError("kv_budget_tokens must be positive")
        if self.decision_quantum <= 0:
            raise ValueError("decision_quantum must be positive")
        if not 0.0 < self.kv_high_watermark < self.kv_critical_watermark <= 1.0:
            raise ValueError("KV watermarks must satisfy 0 < high < critical <= 1")


@dataclass(frozen=True)
class MemorySimulationResult:
    policy: str
    target_batch_size: int
    max_resident_samples: int
    kv_budget_tokens: int
    dynamic_width: bool
    warmup_tokens: int
    bct_steps: int
    ideal_output_lower_bound: int
    output_tokens: int
    prompt_compute_tokens: int
    recompute_tokens: int
    total_compute_tokens: int
    preemptions: int
    admissions: int
    scheduler_decisions: int
    average_active_sequences: float
    average_resident_sequences: float
    average_kv_usage: float
    max_kv_usage: float
    low_occupancy_fraction: float
    final_10pct_active_fraction: float
    mean_parent_completion_steps: float
    p99_parent_completion_steps: float
    groups: int
    branches: int
    censored_branch_fraction: float

    def to_dict(self) -> dict[str, int | float | str | bool]:
        return asdict(self)


def run_memory_simulation(
    traces: list[TraceDataset],
    policy: MemoryPolicy,
    config: MemorySimulationConfig,
) -> MemorySimulationResult:
    config.validate()
    groups: dict[str, GroupState] = {}
    runtimes: list[MemorySampleState] = []
    group_finished_at: dict[str, int] = {}
    for trace in traces:
        trace_groups = trace.groups
        if config.max_groups_per_dataset is not None:
            trace_groups = trace_groups[: config.max_groups_per_dataset]
        for trace_group in trace_groups:
            samples = [SampleState(sample) for sample in trace_group.samples]
            groups[trace_group.group_id] = GroupState(trace_group.group_id, samples)
            runtimes.extend(
                MemorySampleState(sample=sample, warmup_tokens=policy.warmup_tokens)
                for sample in samples
            )
    if not runtimes:
        raise ValueError("No samples selected for simulation")
    largest_context = max(runtime.context_tokens for runtime in runtimes)
    if largest_context > config.kv_budget_tokens:
        raise ValueError(
            "KV budget cannot hold the largest individual branch context: "
            f"required={largest_context}, budget={config.kv_budget_tokens}"
        )

    output_tokens = sum(runtime.sample.trace.final_length for runtime in runtimes)
    longest = max(runtime.sample.trace.final_length for runtime in runtimes)
    ideal_lower_bound = max(
        longest,
        math.ceil(output_tokens / config.target_batch_size),
    )
    active_history: list[int] = []
    resident_history: list[int] = []
    kv_history: list[float] = []
    active: list[MemorySampleState] = []
    prompt_compute = 0
    recompute_compute = 0
    decisions = 0
    step = 0

    while not all(runtime.finished for runtime in runtimes):
        _admit_candidates(runtimes, groups, policy, config, step)
        resident = [
            runtime for runtime in runtimes if runtime.resident and not runtime.finished
        ]
        if not resident:
            raise RuntimeError("No resident sample can make progress")

        target_width = _target_width(resident, config)
        active = [
            runtime for runtime in active if runtime.resident and not runtime.finished
        ]
        if step % config.decision_quantum == 0 or len(active) < target_width:
            active = policy.select_active(resident, groups, target_width)
            decisions += 1

        selected_ids = {id(runtime) for runtime in active}
        _make_kv_room(
            runtimes,
            active,
            groups,
            policy,
            config,
            selected_ids,
            step,
        )
        active = [runtime for runtime in active if runtime.resident]
        if not active:
            raise RuntimeError("KV pressure removed every active sample")

        for runtime in active:
            if runtime.recompute_remaining > 0:
                runtime.recompute_remaining -= 1
                runtime.resident_kv_tokens += 1
                if runtime.recomputing:
                    recompute_compute += 1
                else:
                    prompt_compute += 1
                continue

            runtime.sample.current_length += 1
            runtime.resident_kv_tokens += 1
            if runtime.finished:
                runtime.resident = False
                runtime.resident_kv_tokens = 0
                group_id = runtime.sample.trace.group_id
                if all(sample.finished for sample in groups[group_id].samples):
                    group_finished_at[group_id] = step + 1

        step += 1
        active_history.append(len(active))
        resident_history.append(
            sum(runtime.resident and not runtime.finished for runtime in runtimes)
        )
        kv_history.append(_kv_tokens(runtimes) / config.kv_budget_tokens)

    threshold = config.low_occupancy_threshold
    if threshold is None:
        threshold = max(1, config.target_batch_size // 4)
    tail_start = int(len(active_history) * 0.90)
    tail_history = active_history[tail_start:] or active_history
    completion_steps = list(group_finished_at.values())
    total_preemptions = sum(runtime.preemptions for runtime in runtimes)
    total_admissions = sum(runtime.admissions for runtime in runtimes)
    return MemorySimulationResult(
        policy=policy.name,
        target_batch_size=config.target_batch_size,
        max_resident_samples=config.max_resident_samples,
        kv_budget_tokens=config.kv_budget_tokens,
        dynamic_width=config.dynamic_width,
        warmup_tokens=policy.warmup_tokens,
        bct_steps=step,
        ideal_output_lower_bound=ideal_lower_bound,
        output_tokens=output_tokens,
        prompt_compute_tokens=prompt_compute,
        recompute_tokens=recompute_compute,
        total_compute_tokens=output_tokens + prompt_compute + recompute_compute,
        preemptions=total_preemptions,
        admissions=total_admissions,
        scheduler_decisions=decisions,
        average_active_sequences=sum(active_history) / max(1, len(active_history)),
        average_resident_sequences=sum(resident_history)
        / max(1, len(resident_history)),
        average_kv_usage=sum(kv_history) / max(1, len(kv_history)),
        max_kv_usage=max(kv_history, default=0.0),
        low_occupancy_fraction=sum(width < threshold for width in active_history)
        / max(1, len(active_history)),
        final_10pct_active_fraction=sum(tail_history)
        / max(1, len(tail_history) * config.target_batch_size),
        mean_parent_completion_steps=sum(completion_steps)
        / max(1, len(completion_steps)),
        p99_parent_completion_steps=percentile(completion_steps, 0.99),
        groups=len(groups),
        branches=len(runtimes),
        censored_branch_fraction=sum(
            runtime.sample.trace.censored for runtime in runtimes
        )
        / len(runtimes),
    )


def _admit_candidates(
    runtimes: list[MemorySampleState],
    groups: dict[str, GroupState],
    policy: MemoryPolicy,
    config: MemorySimulationConfig,
    step: int,
) -> None:
    resident_count = sum(
        runtime.resident and not runtime.finished for runtime in runtimes
    )
    slots = config.max_resident_samples - resident_count
    if slots <= 0:
        return
    waiting = [
        runtime
        for runtime in runtimes
        if not runtime.resident
        and not runtime.finished
        and runtime.eligible_step <= step
    ]
    waiting.sort(key=lambda item: policy.admission_key(item, groups))
    for runtime in waiting[:slots]:
        runtime.resident = True
        runtime.admissions += 1
        runtime.resident_kv_tokens = 0
        runtime.recompute_remaining = runtime.context_tokens
        runtime.recomputing = runtime.preemptions > 0


def _target_width(
    resident: list[MemorySampleState],
    config: MemorySimulationConfig,
) -> int:
    target = min(config.target_batch_size, len(resident))
    if not config.dynamic_width:
        return target
    usage = sum(item.resident_kv_tokens for item in resident) / config.kv_budget_tokens
    if usage >= config.kv_critical_watermark:
        target = min(target, max(config.min_batch_size, target // 2))
    elif usage >= config.kv_high_watermark:
        span = config.kv_critical_watermark - config.kv_high_watermark
        pressure = (usage - config.kv_high_watermark) / span
        scale = 1.0 - 0.5 * min(1.0, pressure)
        target = min(target, max(config.min_batch_size, int(target * scale)))
    return max(1, target)


def _make_kv_room(
    runtimes: list[MemorySampleState],
    active: list[MemorySampleState],
    groups: dict[str, GroupState],
    policy: MemoryPolicy,
    config: MemorySimulationConfig,
    selected_ids: set[int],
    step: int,
) -> None:
    required = len(active)
    while _kv_tokens(runtimes) + required > config.kv_budget_tokens:
        victims = [
            runtime for runtime in runtimes if runtime.resident and not runtime.finished
        ]
        if not victims:
            raise RuntimeError("KV budget is too small for one resident sample")
        victim = min(
            victims,
            key=lambda item: policy.preemption_key(
                item,
                groups,
                selected_ids,
            ),
        )
        was_active = victim in active
        _preempt(victim, step)
        if was_active:
            active.remove(victim)
            selected_ids.discard(id(victim))
            required -= 1


def _preempt(runtime: MemorySampleState, step: int) -> None:
    runtime.resident = False
    runtime.resident_kv_tokens = 0
    runtime.recompute_remaining = 0
    runtime.recomputing = False
    runtime.preemptions += 1
    runtime.eligible_step = step + 1


def _kv_tokens(runtimes: list[MemorySampleState]) -> int:
    return sum(runtime.resident_kv_tokens for runtime in runtimes if runtime.resident)
