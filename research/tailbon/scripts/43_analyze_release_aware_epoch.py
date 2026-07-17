#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import json
from pathlib import Path


def gain(reference: float, value: float) -> float:
    return (reference - value) / reference if reference else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    paths = {
        policy: args.result_root / f"{policy}.json"
        for policy in ("epoch_reservation", "release_aware_epoch")
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing pilot results: {missing}")
    results = {policy: json.loads(path.read_text()) for policy, path in paths.items()}
    if any(result.get("length_mismatches") for result in results.values()):
        raise RuntimeError("Replay length mismatch in release-aware pilot")

    baseline = results["epoch_reservation"]
    method = results["release_aware_epoch"]
    baseline_metrics = baseline["metrics"]
    method_metrics = method["metrics"]
    baseline_telemetry = baseline["scheduler_telemetry"]
    method_telemetry = method["scheduler_telemetry"]
    comparisons = {
        "bct_gain": gain(baseline_metrics["bct_s"], method_metrics["bct_s"]),
        "mean_parent_completion_gain": gain(
            baseline_metrics["mean_parent_completion_s"],
            method_metrics["mean_parent_completion_s"],
        ),
        "p99_parent_completion_ratio": (
            method_metrics["p99_parent_completion_s"]
            / baseline_metrics["p99_parent_completion_s"]
        ),
        "throughput_gain": (
            method_metrics["throughput_tokens_s"]
            / baseline_metrics["throughput_tokens_s"]
            - 1.0
        ),
        "preemption_delta": (
            method_telemetry.get("cumulative_preemptions", 0)
            - baseline_telemetry.get("cumulative_preemptions", 0)
        ),
        "safe_release_blocks": method_telemetry.get(
            "boundary_policy_predicted_safe_release_blocks",
            0,
        ),
        "mean_planning_ms": method_telemetry.get(
            "boundary_policy_mean_planning_ms",
            0.0,
        ),
    }
    comparisons["incremental_planning_ms"] = max(
        0.0,
        comparisons["mean_planning_ms"]
        - baseline_telemetry.get("boundary_policy_mean_planning_ms", 0.0),
    )
    comparisons["planning_overhead_fraction"] = comparisons[
        "incremental_planning_ms"
    ] / max(method_telemetry.get("mean_engine_step_ms", 0.0), 1e-9)
    gate = {
        "estimator_affected_control": comparisons["safe_release_blocks"] > 0,
        "latency_gain_at_least_5pct": max(
            comparisons["bct_gain"],
            comparisons["mean_parent_completion_gain"],
        )
        >= 0.05,
        "p99_within_5pct": comparisons["p99_parent_completion_ratio"] <= 1.05,
        "preemptions_do_not_regress": comparisons["preemption_delta"] <= 0,
        "incremental_planning_below_5pct": comparisons["planning_overhead_fraction"]
        <= 0.05,
    }
    gate["passed"] = all(gate.values())
    analysis = {
        "format": "tailbon_analytic_release_epoch_pilot_v1",
        "decision": (
            "proceed_to_paired_repeats_and_open_loop"
            if gate["passed"]
            else "stop_analytic_release_estimator_as_main_method"
        ),
        "baseline_metrics": baseline_metrics,
        "method_metrics": method_metrics,
        "comparisons": comparisons,
        "gate": gate,
    }
    output = args.output or args.result_root / "analysis.json"
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
