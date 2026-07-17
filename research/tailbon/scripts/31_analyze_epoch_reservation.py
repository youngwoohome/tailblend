#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gate the threshold-free epoch-reservation pilot against tuned Step-0.90."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

POLICIES = ("fcfs", "step_090", "boundary_aware", "epoch_reservation")


def load_result(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("length_mismatches"):
        raise RuntimeError(f"Replay length mismatch in {path}")
    return result


def gain(reference: float, value: float) -> float:
    return (reference - value) / reference if reference else 0.0


def mean_stdev(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-base", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--required-repeats", type=int, default=3)
    parser.add_argument("--max-step-regression", type=float, default=0.05)
    args = parser.parse_args()

    repeats: list[dict[str, Any]] = []
    missing: dict[str, list[str]] = {}
    for repeat_dir in sorted(args.result_base.glob("repeat_*")):
        paths = {policy: repeat_dir / f"{policy}.json" for policy in POLICIES}
        absent = [policy for policy, path in paths.items() if not path.is_file()]
        if absent:
            missing[repeat_dir.name] = absent
            continue
        results = {policy: load_result(path) for policy, path in paths.items()}
        fcfs = results["fcfs"]["metrics"]
        step = results["step_090"]["metrics"]
        row: dict[str, Any] = {"repeat": repeat_dir.name, "policies": {}}
        for policy, result in results.items():
            metrics = result["metrics"]
            telemetry = result["scheduler_telemetry"]
            row["policies"][policy] = {
                "bct_s": metrics["bct_s"],
                "mean_parent_completion_s": metrics["mean_parent_completion_s"],
                "p99_parent_completion_s": metrics["p99_parent_completion_s"],
                "throughput_tokens_s": metrics["throughput_tokens_s"],
                "bct_gain_vs_fcfs": gain(fcfs["bct_s"], metrics["bct_s"]),
                "parent_gain_vs_fcfs": gain(
                    fcfs["mean_parent_completion_s"],
                    metrics["mean_parent_completion_s"],
                ),
                "bct_gain_vs_step": gain(step["bct_s"], metrics["bct_s"]),
                "parent_gain_vs_step": gain(
                    step["mean_parent_completion_s"],
                    metrics["mean_parent_completion_s"],
                ),
                "preemptions": telemetry.get("cumulative_preemptions", 0),
                "wasted_output_tokens": telemetry.get(
                    "cumulative_preempted_output_tokens", 0
                ),
                "pressure_active_fraction": telemetry.get(
                    "pressure_active_fraction", 0.0
                ),
                "deferred_requests": telemetry.get(
                    "boundary_policy_deferred_requests", 0
                ),
                "predicted_epoch_demand_blocks": telemetry.get(
                    "boundary_policy_predicted_demand_blocks", 0
                ),
            }
        repeats.append(row)

    if len(repeats) < args.required_repeats:
        raise RuntimeError(
            f"Need {args.required_repeats} complete repeats, found {len(repeats)}; "
            f"missing={missing}"
        )

    epoch_rows = [row["policies"]["epoch_reservation"] for row in repeats]
    aggregates = {
        metric: mean_stdev([float(row[metric]) for row in epoch_rows])
        for metric in (
            "bct_gain_vs_fcfs",
            "parent_gain_vs_fcfs",
            "bct_gain_vs_step",
            "parent_gain_vs_step",
            "pressure_active_fraction",
        )
    }
    mean_step_preemptions = statistics.fmean(
        row["policies"]["step_090"]["preemptions"] for row in repeats
    )
    mean_epoch_preemptions = statistics.fmean(row["preemptions"] for row in epoch_rows)
    no_per_repeat_cliff = all(
        row["bct_gain_vs_step"] >= -2.0 * args.max_step_regression
        and row["parent_gain_vs_step"] >= -2.0 * args.max_step_regression
        for row in epoch_rows
    )
    matches_step = (
        aggregates["bct_gain_vs_step"]["mean"] >= -args.max_step_regression
        and aggregates["parent_gain_vs_step"]["mean"] >= -args.max_step_regression
    )
    controls_pressure = mean_epoch_preemptions <= max(10.0, 1.5 * mean_step_preemptions)
    activates = any(row["pressure_active_fraction"] > 0.0 for row in epoch_rows)
    if matches_step and controls_pressure and no_per_repeat_cliff and activates:
        decision = "proceed_to_generalization"
    else:
        decision = "reject_epoch_reservation"

    analysis = {
        "decision": decision,
        "complete_repeats": len(repeats),
        "missing": missing,
        "gate": {
            "max_mean_regression_vs_step": args.max_step_regression,
            "matches_step": matches_step,
            "controls_pressure": controls_pressure,
            "no_per_repeat_cliff": no_per_repeat_cliff,
            "policy_activated": activates,
        },
        "epoch_aggregates": aggregates,
        "mean_preemptions": {
            "step_090": mean_step_preemptions,
            "epoch_reservation": mean_epoch_preemptions,
        },
        "repeats": repeats,
        "method": {
            "width_bound": "N * free_blocks / mean_residual_horizon_demand",
            "horizon": "ceil(cache_block_size / 2)",
            "progress_floor": "largest live parent cohort",
            "fixed_kv_utilization_threshold": None,
        },
    }
    output = args.output or args.result_base / "epoch_reservation_analysis.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
