#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Analyze event-driven oracle MPC against repeated Step-0.90 baselines."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text())
    if result.get("length_mismatches"):
        raise RuntimeError(f"Replay length mismatch in {path}")
    return result


def gain(baseline: float, value: float) -> float:
    return (baseline - value) / baseline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    event_names = ("oracle_event_u000", "oracle_event_u100", "oracle_event_u200")
    required = ("fcfs", "step_090", "step_090_post", *event_names)
    missing = [
        name for name in required if not (args.result_root / f"{name}.json").exists()
    ]
    if missing:
        raise RuntimeError(f"Missing event MPC results: {missing}")
    results = {name: load(args.result_root / f"{name}.json") for name in required}
    step_names = ("step_090", "step_090_post")
    step_bct = statistics.fmean(
        results[name]["metrics"]["bct_s"] for name in step_names
    )
    step_parent = statistics.fmean(
        results[name]["metrics"]["mean_parent_completion_s"] for name in step_names
    )
    comparisons = {}
    for name in event_names:
        metrics = results[name]["metrics"]
        telemetry = results[name]["scheduler_telemetry"]
        comparisons[name] = {
            "bct_s": metrics["bct_s"],
            "bct_gain_vs_step_mean": gain(step_bct, metrics["bct_s"]),
            "parent_gain_vs_step_mean": gain(
                step_parent, metrics["mean_parent_completion_s"]
            ),
            "throughput_tokens_s": metrics["throughput_tokens_s"],
            "preemptions": telemetry.get("cumulative_preemptions", 0),
            "wasted_output_tokens": telemetry.get("wasted_output_tokens", 0),
            "mean_planning_ms": telemetry.get("boundary_policy_mean_planning_ms", 0.0),
            "p95_planning_ms": telemetry.get("boundary_policy_p95_planning_ms", 0.0),
            "action_step_counts": telemetry.get("active_selection_step_counts", {}),
        }
    best = max(comparisons, key=lambda name: comparisons[name]["bct_gain_vs_step_mean"])
    eligible = (
        comparisons[best]["bct_gain_vs_step_mean"] >= 0.03
        and comparisons[best]["parent_gain_vs_step_mean"] >= 0.0
    )
    analysis = {
        "step_baseline": {
            "bct_mean_s": step_bct,
            "parent_mean_s": step_parent,
            "bct_drift_fraction": abs(
                results["step_090"]["metrics"]["bct_s"]
                - results["step_090_post"]["metrics"]["bct_s"]
            )
            / step_bct,
        },
        "comparisons": comparisons,
        "best_event_mpc": best,
        "decision": (
            "proceed_to_nonclairvoyant_distillation"
            if eligible
            else "reject_event_mpc_direction"
        ),
    }
    output = args.output or args.result_root / "oracle_event_mpc_analysis.json"
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
