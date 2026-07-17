# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Non-preemptive committed-wave TailBlend replay.

Ground-truth output lengths are used only by the simulated environment to emit
completion events. Scheduling decisions use prompt length, observed progress,
and multi-horizon survival predictions revealed after the pilot checkpoint.

As with ``tail_blend_scheduler_replay.py``, latency is analytical rather than a
measured GPU timeline. This replay validates policy logic before vLLM core
integration.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.tail_blend_scheduler_replay import percentile  # noqa: E402


@dataclass
class OnlineBranch:
    dataset: str
    request_id: str
    request_index: int
    branch_index: int
    prompt_tokens: int
    target_tokens: int
    trace_order: int
    survival: dict[int, float]
    generated_tokens: int = 0
    resident: bool = False
    committed: bool = False
    completion_ms: float | None = None

    @property
    def finished(self) -> bool:
        return self.generated_tokens >= self.target_tokens

    @property
    def current_kv_tokens(self) -> int:
        return self.prompt_tokens + self.generated_tokens


@dataclass
class OnlineParent:
    request_id: str
    request_index: int
    branches: list[OnlineBranch] = field(default_factory=list)
    admitted: bool = False

    @property
    def finished(self) -> bool:
        return all(branch.finished for branch in self.branches)

    @property
    def completion_ms(self) -> float | None:
        if not self.finished:
            return None
        return max(branch.completion_ms or 0.0 for branch in self.branches)


@dataclass(frozen=True)
class OnlineConfig:
    kv_capacity_tokens: int
    max_active_width: int
    pilot_tokens: int
    max_output_tokens: int
    forecast_safety_fraction: float
    survival_quantile: float
    control_interval_tokens: int
    step_base_ms: float
    step_per_seq_ms: float
    step_context_ms_per_1k: float
    max_steps: int


def load_survival_predictions(
    path: Path,
) -> tuple[int, list[int], dict[tuple[str, int, int], dict[int, float]]]:
    scores: dict[tuple[str, int, int], dict[int, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Missing CSV header: {path}")
        horizons = sorted(
            int(name.removeprefix("survival_"))
            for name in reader.fieldnames
            if name.startswith("survival_")
        )
        if not horizons:
            raise ValueError(f"No survival heads in {path}")
        pilot_tokens: int | None = None
        for row in reader:
            generated_tokens = int(row["generated_tokens"])
            if pilot_tokens is None:
                pilot_tokens = generated_tokens
            elif generated_tokens != pilot_tokens:
                raise ValueError("Predictions contain multiple pilot checkpoints")
            key = (
                str(row["dataset"]),
                int(row["request_index"]),
                int(row["branch_index"]),
            )
            monotone: dict[int, float] = {}
            previous = 1.0
            for horizon in horizons:
                raw = min(1.0, max(0.0, float(row[f"survival_{horizon}"])))
                previous = min(previous, raw)
                monotone[horizon] = previous
            scores[key] = monotone
    if pilot_tokens is None:
        raise ValueError(f"No prediction rows in {path}")
    return pilot_tokens, horizons, scores


def load_online_trace(
    path: Path,
    prediction_scores: dict[tuple[str, int, int], dict[int, float]],
) -> tuple[dict[str, Any], list[OnlineParent]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != "tail_blend_length_replay_v1":
        raise ValueError(f"Unsupported trace format: {path}")
    if not payload.get("complete"):
        raise ValueError(f"Incomplete trace: {path}")
    metadata = dict(payload.get("metadata", {}))
    dataset = str(metadata.get("dataset", path.stem.split("_seed")[0]))
    parents: list[OnlineParent] = []
    trace_order = 0
    for request in payload["requests"]:
        request_id = str(request["request_id"])
        request_index = int(request["request_index"])
        parent = OnlineParent(request_id=request_id, request_index=request_index)
        for branch in request["branches"]:
            prompt = branch.get("prompt")
            if not isinstance(prompt, dict) or prompt.get("token_count") is None:
                raise ValueError(
                    f"Trace branch lacks exact prompt token count: {request_id}"
                )
            branch_index = int(branch["index"])
            parent.branches.append(
                OnlineBranch(
                    dataset=dataset,
                    request_id=request_id,
                    request_index=request_index,
                    branch_index=branch_index,
                    prompt_tokens=int(prompt["token_count"]),
                    target_tokens=int(branch["target_tokens"]),
                    trace_order=trace_order,
                    survival=prediction_scores.get(
                        (dataset, request_index, branch_index), {}
                    ),
                )
            )
            trace_order += 1
        parents.append(parent)
    return metadata, parents


class OnlineTailBlendReplay:
    def __init__(
        self,
        parents: list[OnlineParent],
        horizons: list[int],
        config: OnlineConfig,
    ) -> None:
        self.parents = parents
        self.branches = [branch for parent in parents for branch in parent.branches]
        self.parent_by_id = {parent.request_id: parent for parent in parents}
        self.horizons = horizons
        self.config = config
        self.now_ms = 0.0
        self.steps = 0
        self.decode_tokens = 0
        self.pilot_decode_tokens = 0
        self.recomputed_tokens = 0
        self.preemption_count = 0
        self.forecast_overflow_count = 0
        self.peak_kv_tokens = 0
        self.width_time_integral = 0.0
        self.width_decisions: Counter[int] = Counter()
        self.scheduler_decisions = 0

    def _pilot_complete(self, branch: OnlineBranch) -> bool:
        return branch.finished or branch.generated_tokens >= self.config.pilot_tokens

    def _actual_kv(self) -> int:
        return sum(
            branch.current_kv_tokens
            for branch in self.branches
            if branch.resident and not branch.finished
        )

    def _capacity_limit(self) -> int:
        return int(
            self.config.kv_capacity_tokens * self.config.forecast_safety_fraction
        )

    def _remaining_distribution(self, branch: OnlineBranch) -> tuple[float, int]:
        if not branch.survival:
            cap = max(self.horizons, default=self.config.pilot_tokens)
            return float(cap), cap
        progress_after_pilot = max(
            0, branch.generated_tokens - self.config.pilot_tokens
        )
        max_remaining = max(
            self.horizons[-1],
            self.config.max_output_tokens - self.config.pilot_tokens,
        )
        previous_h = 0
        previous_s = 1.0
        expected = 0.0
        quantile_at = max_remaining
        threshold = 1.0 - self.config.survival_quantile
        found_quantile = False
        for horizon in self.horizons:
            survival = branch.survival[horizon]
            expected += (horizon - previous_h) * (previous_s + survival) / 2.0
            if not found_quantile and survival <= threshold:
                quantile_at = horizon
                found_quantile = True
            previous_h = horizon
            previous_s = survival
        if previous_h < max_remaining:
            expected += (max_remaining - previous_h) * previous_s
        return (
            max(0.0, expected - progress_after_pilot),
            max(0, quantile_at - progress_after_pilot),
        )

    def _committed(self) -> list[OnlineBranch]:
        return [
            branch
            for branch in self.branches
            if branch.committed and not branch.finished
        ]

    def _resident_pilots(self) -> list[OnlineBranch]:
        return [
            branch
            for branch in self.branches
            if branch.resident
            and not branch.finished
            and not self._pilot_complete(branch)
        ]

    def _profiled_uncommitted(self) -> list[OnlineBranch]:
        ready = [
            branch
            for branch in self.branches
            if branch.resident
            and not branch.finished
            and self._pilot_complete(branch)
            and not branch.committed
        ]
        distributions = {
            id(branch): self._remaining_distribution(branch) for branch in ready
        }
        parent_expected: dict[str, float] = {}
        for branch in ready:
            parent_expected[branch.request_id] = (
                parent_expected.get(branch.request_id, 0.0)
                + distributions[id(branch)][0]
            )
        ready.sort(
            key=lambda branch: (
                parent_expected[branch.request_id],
                branch.request_index,
                -distributions[id(branch)][1],
                branch.branch_index,
            )
        )
        return ready

    def _committed_peak_reservation(self) -> int:
        """Worst-case KV peak for the immutable committed set.

        The max-output bound, unlike a predicted quantile, gives the invariant
        that every committed branch can finish without eviction.
        """
        growth = sum(
            max(0, self.config.max_output_tokens - branch.generated_tokens)
            for branch in self._committed()
        )
        return self._actual_kv() + growth

    def _fill_committed_wave(self) -> None:
        committed_count = len(self._committed())
        if committed_count >= self.config.max_active_width:
            return
        reservation = self._committed_peak_reservation()
        for branch in self._profiled_uncommitted():
            if committed_count >= self.config.max_active_width:
                break
            worst_case_growth = max(
                0, self.config.max_output_tokens - branch.generated_tokens
            )
            if reservation + worst_case_growth > self._capacity_limit():
                continue
            branch.committed = True
            committed_count += 1
            reservation += worst_case_growth

    def _next_pilot_parent(self) -> OnlineParent | None:
        unfinished = [parent for parent in self.parents if not parent.finished]
        if not unfinished:
            return None
        admitted = [
            parent
            for parent in unfinished
            if parent.admitted
            and any(
                not branch.resident for branch in parent.branches if not branch.finished
            )
        ]
        if admitted:
            return min(admitted, key=lambda parent: parent.request_index)
        waiting = [parent for parent in unfinished if not parent.admitted]
        return (
            min(waiting, key=lambda parent: parent.request_index) if waiting else None
        )

    def _admit_pilot_wave(self) -> None:
        # Do not accumulate unresolved pilot state. Profiled branches must be
        # committed first, and an existing pilot wave must finish first.
        if self._resident_pilots() or self._profiled_uncommitted():
            return
        slots = self.config.max_active_width - len(self._committed())
        if slots <= 0:
            return
        parent = self._next_pilot_parent()
        if parent is None:
            return
        candidates = [
            branch
            for branch in parent.branches
            if not branch.finished and not branch.resident
        ]
        reservation = self._committed_peak_reservation()
        admitted: list[OnlineBranch] = []
        pilot_kv = 0
        worst_case_after_pilot = max(
            0, self.config.max_output_tokens - self.config.pilot_tokens
        )
        for branch in candidates[:slots]:
            need = branch.prompt_tokens + self.config.pilot_tokens
            # Keep enough capacity to commit at least one branch from this
            # pilot wave after its prediction becomes available.
            if (
                reservation + pilot_kv + need + worst_case_after_pilot
                > self._capacity_limit()
            ):
                break
            admitted.append(branch)
            pilot_kv += need
        if not admitted:
            return
        parent.admitted = True
        for branch in admitted:
            branch.resident = True

    def _choose_action(self) -> list[OnlineBranch]:
        committed = sorted(
            self._committed(),
            key=lambda branch: (branch.request_index, branch.trace_order),
        )
        remaining = self.config.max_active_width - len(committed)
        pilots = sorted(
            self._resident_pilots(),
            key=lambda branch: (branch.request_index, branch.branch_index),
        )
        selected = committed + pilots[: max(0, remaining)]
        self.scheduler_decisions += 1
        self.width_decisions[len(selected)] += 1
        return selected

    def _round_latency_ms(self, selected: list[OnlineBranch]) -> float:
        width = len(selected)
        context = sum(branch.current_kv_tokens for branch in selected)
        return max(
            1e-6,
            self.config.step_base_ms
            + self.config.step_per_seq_ms * width
            + self.config.step_context_ms_per_1k * context / 1000.0,
        )

    def _advance(self, selected: list[OnlineBranch]) -> None:
        growing = selected
        headroom = self._capacity_limit() - self._actual_kv()
        if growing and headroom < len(growing):
            raise AssertionError("Committed-wave KV reservation invariant violated")

        limits = [self.config.control_interval_tokens]
        for branch in selected:
            if not self._pilot_complete(branch):
                limits.append(
                    max(1, self.config.pilot_tokens - branch.generated_tokens)
                )
            # Environment completion event; this value is not exposed to
            # action selection or KV forecasting.
            limits.append(max(1, branch.target_tokens - branch.generated_tokens))
        if growing:
            limits.append(max(1, headroom // len(growing)))
        rounds = max(1, min(limits))

        per_round_ms = self._round_latency_ms(selected)
        elapsed_ms = per_round_ms * rounds
        self.now_ms += elapsed_ms
        self.steps += rounds
        self.width_time_integral += len(selected) * elapsed_ms

        for branch in selected:
            before = branch.generated_tokens
            branch.generated_tokens += rounds
            if before < self.config.pilot_tokens:
                self.pilot_decode_tokens += max(
                    0,
                    min(branch.generated_tokens, self.config.pilot_tokens) - before,
                )
            self.decode_tokens += rounds
            if branch.finished:
                branch.generated_tokens = branch.target_tokens
                branch.completion_ms = self.now_ms
                branch.resident = False
                branch.committed = False

        self.peak_kv_tokens = max(self.peak_kv_tokens, self._actual_kv())

    def run(self) -> dict[str, Any]:
        while not all(branch.finished for branch in self.branches):
            if self.steps >= self.config.max_steps:
                raise RuntimeError(f"Exceeded max_steps={self.config.max_steps}")
            self._fill_committed_wave()
            self._admit_pilot_wave()
            self._fill_committed_wave()
            selected = self._choose_action()
            if not selected:
                raise RuntimeError(
                    "Committed-wave controller cannot make progress: capacity "
                    "cannot hold one branch's bounded completion. Reduce "
                    "max_output_tokens or increase KV capacity."
                )
            self._advance(selected)
        return self._metrics()

    def _metrics(self) -> dict[str, Any]:
        parent_times = [float(parent.completion_ms or 0.0) for parent in self.parents]
        bct_s = self.now_ms / 1000.0
        return {
            "policy": "tail_blend_committed_wave",
            "kv_capacity_tokens": self.config.kv_capacity_tokens,
            "num_parents": len(self.parents),
            "num_branches": len(self.branches),
            "bct_s": bct_s,
            "mean_parent_completion_s": statistics.fmean(parent_times) / 1000.0,
            "p95_parent_completion_s": percentile(parent_times, 95) / 1000.0,
            "p99_parent_completion_s": percentile(parent_times, 99) / 1000.0,
            "logical_goodput_parents_s": len(self.parents) / max(bct_s, 1e-9),
            "decode_throughput_tokens_s": self.decode_tokens / max(bct_s, 1e-9),
            "preemption_count": self.preemption_count,
            "recomputed_tokens": self.recomputed_tokens,
            "pilot_decode_tokens": self.pilot_decode_tokens,
            "peak_actual_kv_tokens": self.peak_kv_tokens,
            "average_active_width": self.width_time_integral / max(self.now_ms, 1e-9),
            "forecast_overflow_count": self.forecast_overflow_count,
            "scheduler_decisions": self.scheduler_decisions,
            "width_decisions": json.dumps(dict(sorted(self.width_decisions.items()))),
            "simulation_steps": self.steps,
        }


def fresh_parents(parents: list[OnlineParent]) -> list[OnlineParent]:
    return [
        OnlineParent(
            request_id=parent.request_id,
            request_index=parent.request_index,
            branches=[
                OnlineBranch(
                    dataset=branch.dataset,
                    request_id=branch.request_id,
                    request_index=branch.request_index,
                    branch_index=branch.branch_index,
                    prompt_tokens=branch.prompt_tokens,
                    target_tokens=branch.target_tokens,
                    trace_order=branch.trace_order,
                    survival=dict(branch.survival),
                )
                for branch in parent.branches
            ],
        )
        for parent in parents
    ]


def parse_int_csv(raw: str) -> list[int]:
    values = sorted({int(part.strip()) for part in raw.split(",") if part.strip()})
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("Expected positive comma-separated integers")
    return values


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--trace-glob", default="*_bon16.json")
    parser.add_argument(
        "--num-requests",
        type=int,
        help="Optional per-trace request limit for smoke tests",
    )
    parser.add_argument("--survival-predictions", type=Path, required=True)
    parser.add_argument("--kv-capacities", default="131072,262144,524288")
    parser.add_argument("--max-active-width", type=int, default=256)
    parser.add_argument("--pilot-tokens", type=int, default=128)
    parser.add_argument("--forecast-safety-fraction", type=float, default=1.0)
    parser.add_argument("--survival-quantile", type=float, default=0.9)
    parser.add_argument("--control-interval-tokens", type=int, default=128)
    parser.add_argument("--step-base-ms", type=float, default=4.0)
    parser.add_argument("--step-per-seq-ms", type=float, default=0.18)
    parser.add_argument("--step-context-ms-per-1k", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=10_000_000)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    prediction_pilot, horizons, prediction_scores = load_survival_predictions(
        args.survival_predictions
    )
    if prediction_pilot != args.pilot_tokens:
        raise SystemExit(
            f"Prediction pilot={prediction_pilot}, requested pilot={args.pilot_tokens}"
        )
    capacities = parse_int_csv(args.kv_capacities)
    if args.max_active_width <= 0:
        raise SystemExit("--max-active-width must be positive")
    if not 0.0 < args.forecast_safety_fraction <= 1.0:
        raise SystemExit("--forecast-safety-fraction must be in (0, 1]")
    if not 0.5 <= args.survival_quantile < 1.0:
        raise SystemExit("--survival-quantile must be in [0.5, 1)")

    trace_paths = sorted(args.trace_root.glob(args.trace_glob))
    if not trace_paths:
        raise SystemExit(f"No matching traces under {args.trace_root}")
    rows: list[dict[str, Any]] = []
    for trace_path in trace_paths:
        metadata, parents = load_online_trace(trace_path, prediction_scores)
        if args.num_requests is not None:
            parents = parents[: args.num_requests]
        dataset = str(metadata.get("dataset", trace_path.stem))
        for capacity in capacities:
            print(
                f"Online replay dataset={dataset} capacity={capacity}",
                flush=True,
            )
            config = OnlineConfig(
                kv_capacity_tokens=capacity,
                max_active_width=args.max_active_width,
                pilot_tokens=args.pilot_tokens,
                max_output_tokens=int(metadata.get("max_tokens", 8192)),
                forecast_safety_fraction=args.forecast_safety_fraction,
                survival_quantile=args.survival_quantile,
                control_interval_tokens=args.control_interval_tokens,
                step_base_ms=args.step_base_ms,
                step_per_seq_ms=args.step_per_seq_ms,
                step_context_ms_per_1k=args.step_context_ms_per_1k,
                max_steps=args.max_steps,
            )
            metrics = OnlineTailBlendReplay(
                fresh_parents(parents), horizons, config
            ).run()
            rows.append(
                {
                    "dataset": dataset,
                    "trace_path": str(trace_path),
                    "pilot_tokens": args.pilot_tokens,
                    "survival_quantile": args.survival_quantile,
                    "forecast_safety_fraction": args.forecast_safety_fraction,
                    **metrics,
                }
            )

    write_csv(args.output_csv, rows)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(
            {
                "model_kind": "non-preemptive committed-wave analytical replay",
                "warning": "Times are modeled, not measured GPU latency.",
                "oracle_decision_inputs": False,
                "config": vars(args),
                "horizons": horizons,
                "results": rows,
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} rows to {args.output_csv}")
    print(f"Wrote details to {args.output_json}")


if __name__ == "__main__":
    main()
