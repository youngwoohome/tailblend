# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay-trace loading and validation."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TraceCheckpoint:
    generated_tokens: int
    features: dict[str, Any]


@dataclass(frozen=True)
class TraceSample:
    dataset: str
    group_id: str
    request_index: int
    sample_id: int
    order: int
    seed: int | None
    final_length: int
    prompt_length: int
    finish_reason: str | None
    checkpoints: tuple[TraceCheckpoint, ...]

    @property
    def censored(self) -> bool:
        return self.finish_reason == "length"

    def checkpoint_at_or_before(self, generated_tokens: int) -> TraceCheckpoint | None:
        if not self.checkpoints:
            return None
        lower = 0
        upper = len(self.checkpoints)
        while lower < upper:
            middle = (lower + upper) // 2
            if self.checkpoints[middle].generated_tokens <= generated_tokens:
                lower = middle + 1
            else:
                upper = middle
        return self.checkpoints[lower - 1] if lower else None


@dataclass(frozen=True)
class TraceGroup:
    group_id: str
    dataset: str
    request_index: int
    prompt_sha256: str | None
    samples: tuple[TraceSample, ...]


@dataclass(frozen=True)
class TraceDataset:
    path: Path
    name: str
    max_tokens: int
    bon_n: int
    checkpoint_interval: int
    groups: tuple[TraceGroup, ...]

    @property
    def samples(self) -> tuple[TraceSample, ...]:
        return tuple(sample for group in self.groups for sample in group.samples)


def _flatten_checkpoint(raw: dict[str, Any]) -> dict[str, Any]:
    features = {key: value for key, value in raw.items() if key != "parent_state"}
    features.update(raw.get("parent_state") or {})
    return features


def load_trace_file(path: str | Path, *, require_complete: bool = True) -> TraceDataset:
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)

    if require_complete and not raw.get("complete"):
        raise ValueError(f"Trace is incomplete: {path}")
    metadata = raw.get("metadata") or {}
    name = str(metadata.get("dataset") or path.name.split("_seed", 1)[0])
    max_tokens = int(metadata["max_tokens"])
    bon_n = int(metadata["generated_bon"])
    feature_metadata = metadata.get("feature_collection") or {}
    checkpoint_interval = int(feature_metadata.get("checkpoint_interval") or 0)

    groups: list[TraceGroup] = []
    global_order = 0
    for raw_request in raw.get("requests") or []:
        request_index = int(raw_request["request_index"])
        group_id = f"{name}:{request_index}"
        samples: list[TraceSample] = []
        for raw_branch in raw_request.get("branches") or []:
            if not raw_branch:
                continue
            prompt = raw_branch.get("prompt") or {}
            checkpoints = tuple(
                TraceCheckpoint(
                    generated_tokens=int(checkpoint["generated_tokens"]),
                    features=_flatten_checkpoint(checkpoint),
                )
                for checkpoint in raw_branch.get("checkpoints") or []
            )
            samples.append(
                TraceSample(
                    dataset=name,
                    group_id=group_id,
                    request_index=request_index,
                    sample_id=int(raw_branch["index"]),
                    order=global_order,
                    seed=(
                        int(raw_branch["seed"])
                        if raw_branch.get("seed") is not None
                        else None
                    ),
                    final_length=int(raw_branch["target_tokens"]),
                    prompt_length=int(prompt.get("token_count") or 0),
                    finish_reason=raw_branch.get("finish_reason"),
                    checkpoints=checkpoints,
                )
            )
            global_order += 1
        if len(samples) != bon_n:
            raise ValueError(
                f"{path}: request {request_index} has {len(samples)} branches, "
                f"expected {bon_n}"
            )
        groups.append(
            TraceGroup(
                group_id=group_id,
                dataset=name,
                request_index=request_index,
                prompt_sha256=raw_request.get("prompt_sha256"),
                samples=tuple(samples),
            )
        )

    expected_branches = len(groups) * bon_n
    completed_branches = int(raw.get("completed_branches") or expected_branches)
    if require_complete and completed_branches != expected_branches:
        raise ValueError(
            f"{path}: completed_branches={completed_branches}, "
            f"expected={expected_branches}"
        )
    return TraceDataset(
        path=path,
        name=name,
        max_tokens=max_tokens,
        bon_n=bon_n,
        checkpoint_interval=checkpoint_interval,
        groups=tuple(groups),
    )


def iter_trace_files(root: str | Path) -> Iterable[Path]:
    root = Path(root)
    yield from sorted(root.glob("*_seed*_bon*.json"))


def load_trace_root(root: str | Path) -> list[TraceDataset]:
    paths = list(iter_trace_files(root))
    if not paths:
        raise FileNotFoundError(f"No replay traces found under {root}")
    return [load_trace_file(path) for path in paths]
