#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Analyze exact-length rankings under an identical Step-0.90 width policy."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

RANKINGS = (
    "step_oracle_lpt",
    "step_oracle_spt",
    "step_oracle_release",
    "step_boundary_safe",
)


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

    required = ("fcfs", "step_090", "step_090_post", *RANKINGS)
    missing = [
        name for name in required if not (args.result_root / f"{name}.json").exists()
    ]
    if missing:
        raise RuntimeError(f"Missing fixed-width ranking results: {missing}")
    results = {name: load(args.result_root / f"{name}.json") for name in required}
    step_runs = ("step_090", "step_090_post")
    step_bct = statistics.fmean(results[name]["metrics"]["bct_s"] for name in step_runs)
    step_parent = statistics.fmean(
        results[name]["metrics"]["mean_parent_completion_s"] for name in step_runs
    )

    comparisons: dict[str, Any] = {}
    for name in RANKINGS:
        metrics = results[name]["metrics"]
        telemetry = results[name]["scheduler_telemetry"]
        per_dataset = {}
        for dataset, dataset_metrics in results[name]["per_dataset"].items():
            dataset_baseline = statistics.fmean(
                results[step]["per_dataset"][dataset]["mean_parent_completion_s"]
                for step in step_runs
            )
            per_dataset[dataset] = {
                "parent_gain_vs_step_mean": gain(
                    dataset_baseline,
                    dataset_metrics["mean_parent_completion_s"],
                )
            }
        comparisons[name] = {
            "bct_s": metrics["bct_s"],
            "bct_gain_vs_step_mean": gain(step_bct, metrics["bct_s"]),
            "parent_gain_vs_step_mean": gain(
                step_parent, metrics["mean_parent_completion_s"]
            ),
            "throughput_tokens_s": metrics["throughput_tokens_s"],
            "preemptions": telemetry.get("cumulative_preemptions", 0),
            "preempted_output_tokens": telemetry.get(
                "cumulative_preempted_output_tokens", 0
            ),
            "kv_ge_99pct_steps": sum(
                float(row.get("kv_cache_usage", 0.0)) >= 0.99
                for row in _load_csv(args.result_root / f"{name}.scheduler.csv")
            ),
            "per_dataset": per_dataset,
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
        "best_ranking": best,
        "decision": (
            "output_length_has_actionable_headroom"
            if eligible
            else "keep_step_fcfs_and_drop_length_ranking"
        ),
    }
    output = (
        args.output or args.result_root / "fixed_width_oracle_ranking_analysis.json"
    )
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    main()
