#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Analyze grouped-vs-staggered BoN sibling phase ablations."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

DEFAULT_RUNS = ("grouped", "branch_aligned", "branch_staggered", "branch_random")


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"Missing result: {path}")
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("length_mismatches"):
        raise RuntimeError(f"Replay length mismatch in {path}")
    return result


def load_scheduler_rows(path: Path) -> list[dict[str, float]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            {key: float(value or 0.0) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def summarize_hazard(rows: list[dict[str, float]]) -> dict[str, Any]:
    boundary_rows = [
        row for row in rows if row.get("hybrid_boundary_attempted", 0.0) > 0
    ]
    failure_rows = [
        row for row in rows if row.get("hybrid_decode_allocation_failures", 0.0) > 0
    ]
    preemption_rows = [
        row for row in rows if row.get("hybrid_step_preemptions", 0.0) > 0
    ]
    attempted = [row.get("hybrid_boundary_attempted", 0.0) for row in boundary_rows]
    same_parent = [
        row.get("hybrid_boundary_max_parent_width", 0.0) for row in boundary_rows
    ]
    free_before_failures = [
        row.get("hybrid_free_blocks_before", 0.0) for row in failure_rows
    ]
    demand_bins: dict[str, dict[str, float]] = {}
    for lower, upper in ((1, 1), (2, 3), (4, 7), (8, 15), (16, 10**9)):
        selected = [
            row
            for row in boundary_rows
            if lower <= row.get("hybrid_boundary_attempted", 0.0) <= upper
        ]
        if not selected:
            continue
        failures = sum(
            row.get("hybrid_decode_allocation_failures", 0.0) > 0 for row in selected
        )
        label = f"{lower}" if lower == upper else f"{lower}-{upper}"
        if upper == 10**9:
            label = f"{lower}+"
        demand_bins[label] = {
            "steps": len(selected),
            "failure_steps": failures,
            "failure_probability": failures / len(selected),
        }
    return {
        "steps": len(rows),
        "boundary_steps": len(boundary_rows),
        "failure_steps": len(failure_rows),
        "preemption_steps": len(preemption_rows),
        "boundary_step_fraction": len(boundary_rows) / max(1, len(rows)),
        "p90_boundary_attempted": percentile(attempted, 0.90),
        "p99_boundary_attempted": percentile(attempted, 0.99),
        "max_boundary_attempted": max(attempted, default=0.0),
        "p90_same_parent_boundary_width": percentile(same_parent, 0.90),
        "p99_same_parent_boundary_width": percentile(same_parent, 0.99),
        "max_same_parent_boundary_width": max(same_parent, default=0.0),
        "p50_failure_free_blocks_before": percentile(free_before_failures, 0.50),
        "p90_failure_free_blocks_before": percentile(free_before_failures, 0.90),
        "failure_probability_by_boundary_attempted": demand_bins,
    }


def summarize_run(result_root: Path, name: str) -> dict[str, Any]:
    result = load_json(result_root / f"{name}.json")
    rows = load_scheduler_rows(result_root / f"{name}.scheduler.csv")
    metrics = result["metrics"]
    scheduler = result["scheduler_telemetry"]
    token_timing = result.get("token_timing_metrics") or {}
    return {
        "mode": result["mode"],
        "branch_layout": result["config"].get("branch_layout", "grouped"),
        "arrival_mode": result["config"].get("arrival_mode", "batch"),
        "arrival_rate_requests_s": result["config"].get("arrival_rate_requests_s"),
        "bct_s": metrics["bct_s"],
        "mean_parent_completion_s": metrics["mean_parent_completion_s"],
        "p99_parent_completion_s": metrics["p99_parent_completion_s"],
        "throughput_tokens_s": metrics["throughput_tokens_s"],
        "preemptions": scheduler.get("cumulative_preemptions", 0),
        "wasted_output_tokens": scheduler.get("cumulative_preempted_output_tokens", 0),
        "decode_allocation_failures": scheduler.get(
            "hybrid_decode_allocation_failures", 0
        ),
        "boundary_allocation_failures": scheduler.get(
            "hybrid_boundary_allocation_failures", 0
        ),
        "boundary_allocation_failure_fraction": scheduler.get(
            "hybrid_boundary_allocation_failure_fraction", 0.0
        ),
        "max_boundary_width": scheduler.get("hybrid_max_boundary_width", 0),
        "max_same_parent_boundary_width": scheduler.get(
            "hybrid_max_parent_boundary_width", 0
        ),
        "p99_branch_ttft_s": token_timing.get("p99_branch_ttft_s", 0.0),
        "p99_branch_tpot_s": token_timing.get("p99_branch_tpot_s", 0.0),
        "p99_branch_itl_s": token_timing.get("p99_branch_itl_s", 0.0),
        "p99_first_branch_ttft_s": token_timing.get("p99_first_branch_ttft_s", 0.0),
        "p99_max_branch_ttft_s": token_timing.get("p99_max_branch_ttft_s", 0.0),
        "hazard": summarize_hazard(rows),
    }


def reduction(baseline: float, value: float) -> float:
    return (baseline - value) / baseline if baseline else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    parser.add_argument("--baseline", default="grouped")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    summaries = {
        name: summarize_run(args.result_root, name)
        for name in args.runs
        if (args.result_root / f"{name}.json").is_file()
    }
    if args.baseline not in summaries:
        raise RuntimeError(f"Missing baseline run: {args.baseline}")
    baseline = summaries[args.baseline]
    comparisons = {}
    for name, summary in summaries.items():
        if name == args.baseline:
            continue
        comparisons[name] = {
            "p99_boundary_attempted_reduction": reduction(
                baseline["hazard"]["p99_boundary_attempted"],
                summary["hazard"]["p99_boundary_attempted"],
            ),
            "max_same_parent_width_reduction": reduction(
                baseline["max_same_parent_boundary_width"],
                summary["max_same_parent_boundary_width"],
            ),
            "preemption_reduction": reduction(
                baseline["preemptions"], summary["preemptions"]
            ),
            "allocation_failure_reduction": reduction(
                baseline["decode_allocation_failures"],
                summary["decode_allocation_failures"],
            ),
            "parent_completion_change": (
                summary["mean_parent_completion_s"]
                / baseline["mean_parent_completion_s"]
                - 1.0
                if baseline["mean_parent_completion_s"]
                else 0.0
            ),
        }

    preemption_reductions = [
        item["preemption_reduction"] for item in comparisons.values()
    ]
    tail_reductions = [
        item["p99_boundary_attempted_reduction"] for item in comparisons.values()
    ]
    analysis = {
        "runs": summaries,
        "baseline": args.baseline,
        "comparisons_vs_baseline": comparisons,
        "aggregate": {
            "mean_preemption_reduction": (
                statistics.fmean(preemption_reductions)
                if preemption_reductions
                else 0.0
            ),
            "mean_p99_boundary_attempted_reduction": (
                statistics.fmean(tail_reductions) if tail_reductions else 0.0
            ),
        },
        "claim_gate": {
            "supports_sibling_phase_causality": any(
                item["p99_boundary_attempted_reduction"] > 0.20
                and item["preemption_reduction"] > 0.20
                for item in comparisons.values()
            ),
            "note": (
                "This gate is deliberately conservative: it requires the phase "
                "ablation to reduce both boundary-demand tail and preemptions."
            ),
        },
    }
    output = args.output or args.result_root / "sibling_phase_ablation_analysis.json"
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
