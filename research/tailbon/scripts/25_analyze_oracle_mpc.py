#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Analyze calibrated clairvoyant MPC against repeated step baselines."""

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

    required = ("fcfs", "step_090", "step_090_post", "oracle_mpc_h16", "oracle_mpc_h32")
    missing = [
        name for name in required if not (args.result_root / f"{name}.json").exists()
    ]
    if missing:
        raise RuntimeError(f"Missing MPC results under {args.result_root}: {missing}")
    results = {name: load(args.result_root / f"{name}.json") for name in required}
    step_bct = statistics.fmean(
        results[name]["metrics"]["bct_s"] for name in ("step_090", "step_090_post")
    )
    step_parent = statistics.fmean(
        results[name]["metrics"]["mean_parent_completion_s"]
        for name in ("step_090", "step_090_post")
    )
    comparisons = {}
    for name in ("oracle_mpc_h16", "oracle_mpc_h32"):
        metrics = results[name]["metrics"]
        scheduler = results[name]["scheduler_telemetry"]
        comparisons[name] = {
            "bct_s": metrics["bct_s"],
            "bct_gain_vs_step_mean": gain(step_bct, metrics["bct_s"]),
            "parent_gain_vs_step_mean": gain(
                step_parent, metrics["mean_parent_completion_s"]
            ),
            "throughput_tokens_s": metrics["throughput_tokens_s"],
            "preemptions": scheduler.get("cumulative_preemptions", 0),
            "mean_planning_ms": scheduler.get("boundary_policy_mean_planning_ms", 0.0),
            "p95_planning_ms": scheduler.get("boundary_policy_p95_planning_ms", 0.0),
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
            "runs": {
                name: results[name]["metrics"] for name in ("step_090", "step_090_post")
            },
        },
        "comparisons": comparisons,
        "best_mpc": best,
        "decision": (
            "distill_mpc_with_predictor"
            if eligible
            else "reject_current_mpc_action_model"
        ),
    }
    output = args.output or args.result_root / "oracle_mpc_analysis.json"
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
