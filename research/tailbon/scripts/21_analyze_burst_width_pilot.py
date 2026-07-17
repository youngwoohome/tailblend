#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gate model-based burst width against FCFS and the best watermark policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

POLICIES = ("fcfs", "step_090", "burst_h08", "burst_h16", "burst_h32", "burst_h64")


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

    missing = [
        name for name in POLICIES if not (args.result_root / f"{name}.json").exists()
    ]
    if missing:
        raise RuntimeError(f"Missing policies under {args.result_root}: {missing}")
    results = {name: load(args.result_root / f"{name}.json") for name in POLICIES}
    fcfs = results["fcfs"]["metrics"]
    step = results["step_090"]["metrics"]
    comparisons: dict[str, Any] = {}
    for policy in POLICIES[1:]:
        metrics = results[policy]["metrics"]
        scheduler = results[policy]["scheduler_telemetry"]
        comparisons[policy] = {
            "bct_s": metrics["bct_s"],
            "bct_gain_vs_fcfs": gain(fcfs["bct_s"], metrics["bct_s"]),
            "bct_gain_vs_step_090": gain(step["bct_s"], metrics["bct_s"]),
            "mean_parent_completion_s": metrics["mean_parent_completion_s"],
            "parent_gain_vs_fcfs": gain(
                fcfs["mean_parent_completion_s"],
                metrics["mean_parent_completion_s"],
            ),
            "parent_gain_vs_step_090": gain(
                step["mean_parent_completion_s"],
                metrics["mean_parent_completion_s"],
            ),
            "throughput_tokens_s": metrics["throughput_tokens_s"],
            "preemptions": scheduler.get("cumulative_preemptions", 0),
            "wasted_output_tokens": scheduler.get(
                "cumulative_preempted_output_tokens", 0
            ),
            "mean_admitted_decode_width": scheduler.get(
                "mean_admitted_decode_width", 0.0
            ),
            "pressure_active_fraction": scheduler.get("pressure_active_fraction", 0.0),
        }

    burst_policies = POLICIES[2:]
    best_burst = max(
        burst_policies,
        key=lambda policy: comparisons[policy]["bct_gain_vs_step_090"],
    )
    eligible = (
        comparisons[best_burst]["bct_gain_vs_step_090"] >= 0.02
        and comparisons[best_burst]["parent_gain_vs_step_090"] >= 0.0
    )
    analysis = {
        "comparisons": comparisons,
        "best_burst_policy": best_burst,
        "decision": (
            "repeat_and_generalize_burst_width"
            if eligible
            else "reject_burst_width_keep_step_baseline"
        ),
        "gate": {
            "minimum_bct_gain_over_step": 0.02,
            "require_no_mean_parent_regression": True,
        },
    }
    output = args.output or args.result_root / "burst_width_analysis.json"
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
