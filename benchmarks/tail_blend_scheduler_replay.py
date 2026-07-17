# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay TailBlend branch-length traces through simple batch schedulers.

This is a feasibility simulator, not a GPU performance simulator. It answers a
deliberately narrower question before changing the vLLM scheduler: if exact
branch lengths were known, can memory-aware dynamic width and BoN-aware
ordering improve batch/parent completion while avoiding destructive KV
evictions?

The simulator models decode in one-token rounds. Its configurable latency model
turns rounds into illustrative time estimates, while KV usage is represented in
token-equivalent units. Reported times must therefore be interpreted relative
to other policies run with the same model, not as measured device latency.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

POLICIES = (
    "eager",
    "static",
    "oracle_lpt",
    "oracle_joint",
    "predicted_lpt",
)


@dataclass
class ReplayBranch:
    request_id: str
    request_index: int
    branch_index: int
    target_tokens: int
    prompt_tokens: int
    trace_order: int
    generated_tokens: int = 0
    resident: bool = False
    recompute_remaining: int = 0
    admission_order: int = -1
    preemptions: int = 0
    completion_ms: float | None = None
    predicted_tail_score: float | None = None

    @property
    def branch_id(self) -> str:
        return f"{self.request_id}:{self.branch_index}"

    @property
    def finished(self) -> bool:
        return self.generated_tokens >= self.target_tokens

    @property
    def current_kv_tokens(self) -> int:
        return self.prompt_tokens + self.generated_tokens

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.target_tokens - self.generated_tokens)


@dataclass
class ReplayParent:
    request_id: str
    request_index: int
    branches: list[ReplayBranch] = field(default_factory=list)

    @property
    def finished(self) -> bool:
        return all(branch.finished for branch in self.branches)

    @property
    def completion_ms(self) -> float | None:
        if not self.finished:
            return None
        return max(branch.completion_ms or 0.0 for branch in self.branches)

    @property
    def remaining_work(self) -> int:
        return sum(branch.remaining_tokens for branch in self.branches)


@dataclass(frozen=True)
class ReplayConfig:
    policy: str
    kv_capacity_tokens: int
    max_active_width: int
    max_output_tokens: int
    step_base_ms: float
    step_per_seq_ms: float
    step_context_ms_per_1k: float
    prompt_chars_per_token: float
    max_steps: int


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def estimate_prompt_tokens(prompt: str, chars_per_token: float) -> int:
    if chars_per_token <= 0.0:
        raise ValueError("prompt_chars_per_token must be positive")
    return max(1, math.ceil(len(prompt) / chars_per_token))


def load_trace(
    path: Path,
    *,
    prompt_chars_per_token: float,
    prediction_scores: dict[tuple[str, int, int], float] | None = None,
) -> tuple[dict[str, Any], list[ReplayParent]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("format") != "tail_blend_length_replay_v1":
        raise ValueError(f"Unsupported trace format in {path}")
    if not payload.get("complete"):
        raise ValueError(f"Trace is incomplete: {path}")

    metadata = dict(payload.get("metadata", {}))
    dataset = str(metadata.get("dataset", path.stem.split("_seed")[0]))
    parents: list[ReplayParent] = []
    trace_order = 0
    for request in payload.get("requests", []):
        request_id = str(request["request_id"])
        request_index = int(request["request_index"])
        parent = ReplayParent(request_id=request_id, request_index=request_index)
        for branch in request.get("branches", []):
            prompt_data = branch.get("prompt")
            if isinstance(prompt_data, dict) and prompt_data.get("token_count"):
                prompt_tokens = int(prompt_data["token_count"])
            else:
                prompt_tokens = estimate_prompt_tokens(
                    str(prompt_data or ""), prompt_chars_per_token
                )
            parent.branches.append(
                ReplayBranch(
                    request_id=request_id,
                    request_index=request_index,
                    branch_index=int(branch["index"]),
                    target_tokens=int(branch["target_tokens"]),
                    prompt_tokens=prompt_tokens,
                    trace_order=trace_order,
                    predicted_tail_score=(
                        prediction_scores.get(
                            (dataset, request_index, int(branch["index"]))
                        )
                        if prediction_scores is not None
                        else None
                    ),
                )
            )
            trace_order += 1
        if not parent.branches:
            raise ValueError(f"Request {request_id} has no branches in {path}")
        parents.append(parent)
    if not parents:
        raise ValueError(f"Trace contains no requests: {path}")
    # Do not retain the hundreds of MiB of checkpoint features during the
    # scheduling replay. Predictor replay will consume those separately.
    return metadata, parents


class BatchReplay:
    def __init__(self, parents: list[ReplayParent], config: ReplayConfig) -> None:
        if config.policy not in POLICIES:
            raise ValueError(f"Unknown policy: {config.policy}")
        if config.kv_capacity_tokens <= 0:
            raise ValueError("kv_capacity_tokens must be positive")
        if config.max_active_width <= 0:
            raise ValueError("max_active_width must be positive")
        self.parents = parents
        self.branches = [branch for parent in parents for branch in parent.branches]
        self.parent_by_id = {parent.request_id: parent for parent in parents}
        self.config = config
        self.now_ms = 0.0
        self.steps = 0
        self.admission_serial = 0
        self.preemption_count = 0
        self.recomputed_tokens = 0
        self.peak_actual_kv_tokens = 0
        self.peak_reserved_kv_tokens = 0
        self.width_time_integral = 0.0
        self.decode_tokens = 0

    def actual_kv_tokens(self) -> int:
        return sum(
            branch.current_kv_tokens
            for branch in self.branches
            if branch.resident and not branch.finished
        )

    def reserved_kv_tokens(self) -> int:
        if self.config.policy == "eager":
            return self.actual_kv_tokens()
        return sum(
            self._reservation_tokens(branch)
            for branch in self.branches
            if branch.resident and not branch.finished
        )

    def _reservation_tokens(self, branch: ReplayBranch) -> int:
        if self.config.policy == "static":
            output_reservation = self.config.max_output_tokens
        else:
            output_reservation = branch.target_tokens
        return branch.prompt_tokens + output_reservation

    def _candidate_key(self, branch: ReplayBranch) -> tuple[Any, ...]:
        if self.config.policy in ("eager", "static"):
            return (branch.trace_order,)
        if self.config.policy == "oracle_lpt":
            return (-branch.remaining_tokens, branch.trace_order)
        if self.config.policy == "predicted_lpt":
            score = branch.predicted_tail_score
            return (
                score is None,
                -(score if score is not None else 0.0),
                branch.trace_order,
            )

        parent = self.parent_by_id[branch.request_id]
        # Inter-request SRPT improves logical-parent goodput. Within the chosen
        # parent, LPT starts the likely straggler first to reduce its makespan.
        return (
            parent.remaining_work,
            parent.request_index,
            -branch.remaining_tokens,
            branch.branch_index,
        )

    def _pending_candidates(self) -> list[ReplayBranch]:
        candidates = [
            branch
            for branch in self.branches
            if not branch.finished and not branch.resident
        ]
        candidates.sort(key=self._candidate_key)
        return candidates

    def _admit_pending(self) -> None:
        resident_count = sum(
            1 for branch in self.branches if branch.resident and not branch.finished
        )
        if resident_count >= self.config.max_active_width:
            return
        occupancy = (
            self.actual_kv_tokens()
            if self.config.policy == "eager"
            else self.reserved_kv_tokens()
        )
        for branch in self._pending_candidates():
            if resident_count >= self.config.max_active_width:
                break
            need = (
                branch.current_kv_tokens
                if self.config.policy == "eager"
                else self._reservation_tokens(branch)
            )
            if occupancy + need > self.config.kv_capacity_tokens:
                continue
            branch.resident = True
            branch.admission_order = self.admission_serial
            self.admission_serial += 1
            resident_count += 1
            occupancy += need
            if branch.generated_tokens > 0:
                branch.recompute_remaining += branch.current_kv_tokens
                self.recomputed_tokens += branch.current_kv_tokens

    def _evict_until_decode_fits(self) -> None:
        if self.config.policy != "eager":
            return
        while True:
            decode_growth = sum(
                1
                for branch in self.branches
                if branch.resident
                and not branch.finished
                and branch.recompute_remaining == 0
            )
            if (
                self.actual_kv_tokens() + decode_growth
                <= self.config.kv_capacity_tokens
            ):
                return
            candidates = [
                branch
                for branch in self.branches
                if branch.resident and not branch.finished
            ]
            if len(candidates) <= 1:
                return
            # Match vLLM's default FCFS fallback: evict the most recently
            # admitted/running branch first.
            victim = max(candidates, key=lambda branch: branch.admission_order)
            victim.resident = False
            victim.recompute_remaining = 0
            victim.preemptions += 1
            self.preemption_count += 1

    def _rounds_latency_ms(
        self,
        resident: list[ReplayBranch],
        decode_width: int,
        rounds: int,
    ) -> float:
        width = len(resident)
        context_tokens = sum(branch.current_kv_tokens for branch in resident)
        fixed_per_round_ms = (
            self.config.step_base_ms
            + self.config.step_per_seq_ms * width
            + self.config.step_context_ms_per_1k * context_tokens / 1000.0
        )
        # Decode branches add one context token per round. Sum the linear
        # context term analytically so event batching is equivalent to stepping
        # one token at a time under this model.
        growing_context_ms = (
            self.config.step_context_ms_per_1k
            * decode_width
            * rounds
            * (rounds - 1)
            / 2.0
            / 1000.0
        )
        return max(1e-6, rounds * fixed_per_round_ms + growing_context_ms)

    def _rounds_until_next_event(self, resident: list[ReplayBranch]) -> int:
        limits = [
            branch.recompute_remaining
            if branch.recompute_remaining > 0
            else branch.remaining_tokens
            for branch in resident
        ]
        rounds = min(limit for limit in limits if limit > 0)
        decode_width = sum(branch.recompute_remaining == 0 for branch in resident)
        if self.config.policy == "eager" and decode_width > 0:
            headroom = self.config.kv_capacity_tokens - self.actual_kv_tokens()
            rounds = min(rounds, max(1, headroom // decode_width))
        return max(1, rounds)

    def _record_memory_peaks(self) -> None:
        self.peak_actual_kv_tokens = max(
            self.peak_actual_kv_tokens, self.actual_kv_tokens()
        )
        self.peak_reserved_kv_tokens = max(
            self.peak_reserved_kv_tokens, self.reserved_kv_tokens()
        )

    def run(self) -> dict[str, Any]:
        self._admit_pending()
        while not all(branch.finished for branch in self.branches):
            if self.steps >= self.config.max_steps:
                raise RuntimeError(
                    f"Replay exceeded max_steps={self.config.max_steps}; "
                    "the policy may be thrashing"
                )

            self._evict_until_decode_fits()
            resident = [
                branch
                for branch in self.branches
                if branch.resident and not branch.finished
            ]
            if not resident:
                smallest_need = min(
                    self._reservation_tokens(branch)
                    if self.config.policy != "eager"
                    else branch.current_kv_tokens
                    for branch in self.branches
                    if not branch.finished
                )
                raise RuntimeError(
                    "No branch can be admitted: capacity="
                    f"{self.config.kv_capacity_tokens}, smallest_need={smallest_need}"
                )

            rounds = self._rounds_until_next_event(resident)
            rounds = min(rounds, self.config.max_steps - self.steps)
            decode_width = sum(branch.recompute_remaining == 0 for branch in resident)
            elapsed_ms = self._rounds_latency_ms(resident, decode_width, rounds)
            self.width_time_integral += len(resident) * elapsed_ms
            self.now_ms += elapsed_ms
            self.steps += rounds

            for branch in resident:
                if branch.recompute_remaining > 0:
                    branch.recompute_remaining = max(
                        0, branch.recompute_remaining - rounds
                    )
                    continue
                branch.generated_tokens += rounds
                self.decode_tokens += rounds
                if branch.finished:
                    branch.generated_tokens = branch.target_tokens
                    branch.completion_ms = self.now_ms
                    branch.resident = False

            self._record_memory_peaks()
            self._admit_pending()

        return self._metrics()

    def _metrics(self) -> dict[str, Any]:
        parent_completion = [
            float(parent.completion_ms or 0.0) for parent in self.parents
        ]
        branch_completion = [
            float(branch.completion_ms or 0.0) for branch in self.branches
        ]
        bct_s = self.now_ms / 1000.0
        return {
            "policy": self.config.policy,
            "kv_capacity_tokens": self.config.kv_capacity_tokens,
            "max_active_width": self.config.max_active_width,
            "num_parents": len(self.parents),
            "num_branches": len(self.branches),
            "total_output_tokens": sum(
                branch.target_tokens for branch in self.branches
            ),
            "bct_s": bct_s,
            "mean_parent_completion_s": statistics.fmean(parent_completion) / 1000.0,
            "p95_parent_completion_s": percentile(parent_completion, 95) / 1000.0,
            "p99_parent_completion_s": percentile(parent_completion, 99) / 1000.0,
            "mean_branch_completion_s": statistics.fmean(branch_completion) / 1000.0,
            "logical_goodput_parents_s": len(self.parents) / max(bct_s, 1e-9),
            "decode_throughput_tokens_s": self.decode_tokens / max(bct_s, 1e-9),
            "preemption_count": self.preemption_count,
            "recomputed_tokens": self.recomputed_tokens,
            "peak_actual_kv_tokens": self.peak_actual_kv_tokens,
            "peak_reserved_kv_tokens": self.peak_reserved_kv_tokens,
            "average_active_width": self.width_time_integral / max(self.now_ms, 1e-9),
            "simulation_steps": self.steps,
        }


def fresh_parents(parents: list[ReplayParent]) -> list[ReplayParent]:
    return [
        ReplayParent(
            request_id=parent.request_id,
            request_index=parent.request_index,
            branches=[
                ReplayBranch(
                    request_id=branch.request_id,
                    request_index=branch.request_index,
                    branch_index=branch.branch_index,
                    target_tokens=branch.target_tokens,
                    prompt_tokens=branch.prompt_tokens,
                    trace_order=branch.trace_order,
                    predicted_tail_score=branch.predicted_tail_score,
                )
                for branch in parent.branches
            ],
        )
        for parent in parents
    ]


def parse_csv_values(raw: str, cast: Any) -> list[Any]:
    values = [cast(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one comma-separated value")
    return values


def load_prediction_scores(
    path: Path,
    *,
    checkpoint_tokens: int,
) -> dict[tuple[str, int, int], float]:
    scores: dict[tuple[str, int, int], float] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["generated_tokens"]) != checkpoint_tokens:
                continue
            key = (
                str(row["dataset"]),
                int(row["request_index"]),
                int(row["branch_index"]),
            )
            scores[key] = float(row["score"])
    if not scores:
        raise ValueError(f"No predictions at checkpoint {checkpoint_tokens} in {path}")
    return scores


def select_best_width_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["dataset"]),
            int(row["kv_capacity_tokens"]),
            str(row["policy"]),
        )
        grouped.setdefault(key, []).append(row)

    best: list[dict[str, Any]] = []
    for key in sorted(grouped):
        candidates = grouped[key]
        selected = min(
            candidates,
            key=lambda row: (
                float(row["bct_s"]),
                float(row["mean_parent_completion_s"]),
                int(row["max_active_width"]),
            ),
        )
        best.append(dict(selected))

    best_index = {
        (
            str(row["dataset"]),
            int(row["kv_capacity_tokens"]),
            str(row["policy"]),
        ): row
        for row in best
    }
    for row in best:
        static = best_index.get(
            (
                str(row["dataset"]),
                int(row["kv_capacity_tokens"]),
                "static",
            )
        )
        if static is None:
            continue
        static_bct = float(static["bct_s"])
        static_parent = float(static["mean_parent_completion_s"])
        row["bct_vs_best_static_pct"] = 100.0 * (float(row["bct_s"]) / static_bct - 1.0)
        row["mean_parent_vs_best_static_pct"] = 100.0 * (
            float(row["mean_parent_completion_s"]) / static_parent - 1.0
        )

    for row in best:
        if row["policy"] != "predicted_lpt":
            continue
        prefix = (str(row["dataset"]), int(row["kv_capacity_tokens"]))
        static = best_index.get((*prefix, "static"))
        oracle = best_index.get((*prefix, "oracle_lpt"))
        if static is None or oracle is None:
            continue
        denominator = float(static["bct_s"]) - float(oracle["bct_s"])
        if denominator > 0.0:
            row["oracle_bct_gap_retained_pct"] = (
                100.0 * (float(static["bct_s"]) - float(row["bct_s"])) / denominator
            )
    return best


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--trace-glob", default="*_bon16.json")
    parser.add_argument(
        "--policies",
        default=",".join(POLICIES),
        help=f"Comma-separated subset of: {','.join(POLICIES)}",
    )
    parser.add_argument(
        "--kv-capacities",
        default="131072,262144,524288",
        help="Comma-separated token-equivalent KV capacities",
    )
    parser.add_argument(
        "--max-active-width",
        type=int,
        help="Deprecated single-width alias for --max-active-widths",
    )
    parser.add_argument(
        "--max-active-widths",
        default="8,16,32,64,128,256",
        help="Comma-separated active-width sweep",
    )
    parser.add_argument(
        "--predictions-csv",
        type=Path,
        help="Predictions emitted by train_tail_blend_tail_predictor.py",
    )
    parser.add_argument("--prediction-checkpoint-tokens", type=int, default=128)
    parser.add_argument("--step-base-ms", type=float, default=4.0)
    parser.add_argument("--step-per-seq-ms", type=float, default=0.18)
    parser.add_argument("--step-context-ms-per-1k", type=float, default=0.0)
    parser.add_argument("--prompt-chars-per-token", type=float, default=4.0)
    parser.add_argument("--max-steps", type=int, default=10_000_000)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--best-output-csv", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    policies = parse_csv_values(args.policies, str)
    unknown = sorted(set(policies) - set(POLICIES))
    if unknown:
        raise SystemExit(f"Unknown policies: {','.join(unknown)}")
    capacities = parse_csv_values(args.kv_capacities, int)
    widths = (
        [args.max_active_width]
        if args.max_active_width is not None
        else parse_csv_values(args.max_active_widths, int)
    )
    if any(width <= 0 for width in widths):
        raise SystemExit("All active widths must be positive")
    prediction_scores = None
    if "predicted_lpt" in policies:
        if args.predictions_csv is None:
            raise SystemExit("predicted_lpt requires --predictions-csv")
        prediction_scores = load_prediction_scores(
            args.predictions_csv,
            checkpoint_tokens=args.prediction_checkpoint_tokens,
        )
    trace_paths = sorted(args.trace_root.glob(args.trace_glob))
    if not trace_paths:
        raise SystemExit(
            f"No traces matching {args.trace_glob!r} under {args.trace_root}"
        )

    rows: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for trace_path in trace_paths:
        metadata, parents = load_trace(
            trace_path,
            prompt_chars_per_token=args.prompt_chars_per_token,
            prediction_scores=prediction_scores,
        )
        max_output_tokens = int(metadata.get("max_tokens", 8192))
        dataset = str(metadata.get("dataset", trace_path.stem))
        inputs.append(
            {
                "path": str(trace_path),
                "dataset": dataset,
                "num_parents": len(parents),
                "num_branches": sum(len(parent.branches) for parent in parents),
                "max_output_tokens": max_output_tokens,
            }
        )
        for capacity in capacities:
            for width in widths:
                for policy in policies:
                    config = ReplayConfig(
                        policy=policy,
                        kv_capacity_tokens=capacity,
                        max_active_width=width,
                        max_output_tokens=max_output_tokens,
                        step_base_ms=args.step_base_ms,
                        step_per_seq_ms=args.step_per_seq_ms,
                        step_context_ms_per_1k=args.step_context_ms_per_1k,
                        prompt_chars_per_token=args.prompt_chars_per_token,
                        max_steps=args.max_steps,
                    )
                    print(
                        f"Replaying dataset={dataset} capacity={capacity} "
                        f"width={width} policy={policy}",
                        flush=True,
                    )
                    metrics = BatchReplay(fresh_parents(parents), config).run()
                    rows.append(
                        {
                            "dataset": dataset,
                            "trace_path": str(trace_path),
                            **metrics,
                        }
                    )

    write_csv(args.output_csv, rows)
    best_rows = select_best_width_rows(rows)
    best_output_csv = args.best_output_csv or args.output_csv.with_name(
        f"{args.output_csv.stem}_best_width{args.output_csv.suffix}"
    )
    write_csv(best_output_csv, best_rows)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(
            {
                "model_kind": "decode-round feasibility simulation",
                "warning": (
                    "Times are produced by a configurable analytical latency "
                    "model and are not measured GPU latency."
                ),
                "prediction_scope_note": (
                    "predicted_lpt treats checkpoint scores as available before "
                    "scheduling and still uses true target lengths for KV "
                    "reservation. It isolates ordering quality; it is not an "
                    "end-to-end deployable predictor policy."
                    if prediction_scores is not None
                    else None
                ),
                "config": {
                    "policies": policies,
                    "kv_capacities": capacities,
                    "max_active_widths": widths,
                    "step_base_ms": args.step_base_ms,
                    "step_per_seq_ms": args.step_per_seq_ms,
                    "step_context_ms_per_1k": args.step_context_ms_per_1k,
                    "prompt_chars_per_token": args.prompt_chars_per_token,
                    "predictions_csv": (
                        str(args.predictions_csv)
                        if args.predictions_csv is not None
                        else None
                    ),
                    "prediction_checkpoint_tokens": (
                        args.prediction_checkpoint_tokens
                        if prediction_scores is not None
                        else None
                    ),
                },
                "inputs": inputs,
                "results": rows,
                "best_width_results": best_rows,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} rows to {args.output_csv}")
    print(f"Wrote {len(best_rows)} best-width rows to {best_output_csv}")
    print(f"Wrote replay details to {args.output_json}")


if __name__ == "__main__":
    main()
