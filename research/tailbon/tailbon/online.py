# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def poisson_arrival_offsets(count: int, rate: float, seed: int) -> list[float]:
    """Return deterministic Poisson arrival offsets with the first arrival at 0."""
    if count < 0:
        raise ValueError("count must be non-negative")
    if count == 0:
        return []
    if rate <= 0.0:
        raise ValueError("rate must be positive")

    rng = random.Random(seed)
    offsets = [0.0]
    for _ in range(1, count):
        offsets.append(offsets[-1] + rng.expovariate(rate))
    return offsets


def poisson_arrival_offsets_for_duration(
    duration_s: float, rate: float, seed: int
) -> list[float]:
    """Return Poisson arrivals in ``[0, duration_s)`` with the first at zero."""
    if duration_s <= 0.0:
        raise ValueError("duration_s must be positive")
    if rate <= 0.0:
        raise ValueError("rate must be positive")

    rng = random.Random(seed)
    offsets = [0.0]
    while True:
        next_offset = offsets[-1] + rng.expovariate(rate)
        if next_offset >= duration_s:
            return offsets
        offsets.append(next_offset)


def balanced_seeded_order(
    items: Sequence[T],
    *,
    key: Callable[[T], str],
    seed: int,
) -> list[T]:
    """Shuffle within classes, then interleave classes in a seeded order."""
    rng = random.Random(seed)
    buckets: dict[str, list[T]] = defaultdict(list)
    for item in items:
        buckets[key(item)].append(item)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    labels = sorted(buckets)
    rng.shuffle(labels)
    ordered: list[T] = []
    while labels:
        next_labels: list[str] = []
        for label in labels:
            bucket = buckets[label]
            if bucket:
                ordered.append(bucket.pop())
            if bucket:
                next_labels.append(label)
        labels = next_labels
    return ordered


def slo_attainment_and_goodput(
    e2e_seconds: Sequence[float],
    *,
    duration_seconds: float,
    deadline_seconds: float,
) -> tuple[int, float, float]:
    if not e2e_seconds:
        raise ValueError("e2e_seconds must not be empty")
    if duration_seconds <= 0.0:
        raise ValueError("duration_seconds must be positive")
    if deadline_seconds <= 0.0:
        raise ValueError("deadline_seconds must be positive")
    completed = sum(value <= deadline_seconds for value in e2e_seconds)
    return (
        completed,
        completed / len(e2e_seconds),
        completed / duration_seconds,
    )
