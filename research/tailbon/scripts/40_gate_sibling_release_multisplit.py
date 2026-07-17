#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import replace
from pathlib import Path

from tailbon.sibling_release_predictor import train_release_predictor
from tailbon.trace import load_trace_root


def comma_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a prompt-split robustness gate for sibling release prediction."
    )
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--observed-counts", type=comma_ints, default=[4, 8, 16])
    parser.add_argument("--gate-observed-count", type=int, required=True)
    parser.add_argument("--split-seeds", type=comma_ints, default=[0, 1, 2, 3, 4])
    parser.add_argument("--block-size", type=int, default=544)
    parser.add_argument("--coverage", type=float, default=0.90)
    parser.add_argument("--max-groups-per-dataset", type=int)
    args = parser.parse_args()
    if args.gate_observed_count not in args.observed_counts:
        parser.error("--gate-observed-count must be in --observed-counts")
    if len(args.split_seeds) < 3:
        parser.error("Use at least three split seeds for the robustness gate")

    traces = load_trace_root(args.trace_root)
    if args.max_groups_per_dataset is not None:
        traces = [
            replace(trace, groups=trace.groups[: args.max_groups_per_dataset])
            for trace in traces
        ]
    bon_n = traces[0].bon_n
    runs = []
    for seed in args.split_seeds:
        summary = train_release_predictor(
            traces,
            output_dir=args.output_root / f"split_seed_{seed}",
            observed_counts=args.observed_counts,
            block_size=args.block_size,
            split_seed=seed,
            coverage=args.coverage,
        )
        selected = summary["results"][str(args.gate_observed_count)]
        global_metrics = selected["global"]
        learned = selected["learned_conformal"]
        reduction = (global_metrics["mae_count"] - learned["mae_count"]) / max(
            1e-12, global_metrics["mae_count"]
        )
        runs.append(
            {
                "split_seed": seed,
                "test_examples": learned["examples"],
                "mae_reduction_vs_global": reduction,
                "p90_non_regression_vs_global": (
                    learned["p90_absolute_error"]
                    <= global_metrics["p90_absolute_error"]
                ),
                "lower_bound_safety": learned["lower_bound_safety"],
                "safe_release_capture": learned["safe_release_capture"],
                "positive_credit_fraction": learned["positive_credit_fraction"],
                "global_mae": global_metrics["mae_count"],
                "learned_mae": learned["mae_count"],
                "global_p90_error": global_metrics["p90_absolute_error"],
                "learned_p90_error": learned["p90_absolute_error"],
            }
        )

    reductions = [run["mae_reduction_vs_global"] for run in runs]
    safeties = [run["lower_bound_safety"] for run in runs]
    captures = [run["safe_release_capture"] for run in runs]
    minimum_improved_seeds = math_ceil_fraction(0.80, len(runs))
    aggregate = {
        "mean_mae_reduction_vs_global": statistics.fmean(reductions),
        "median_mae_reduction_vs_global": statistics.median(reductions),
        "minimum_mae_reduction_vs_global": min(reductions),
        "improved_seed_count": sum(reduction > 0.0 for reduction in reductions),
        "required_improved_seed_count": minimum_improved_seeds,
        "p90_non_regression_seed_count": sum(
            run["p90_non_regression_vs_global"] for run in runs
        ),
        "minimum_lower_bound_safety": min(safeties),
        "mean_safe_release_capture": statistics.fmean(captures),
    }
    gate = {
        "mean_mae_reduction_at_least_15pct": (
            aggregate["mean_mae_reduction_vs_global"] >= 0.15
        ),
        "worst_seed_not_below_minus_5pct": (
            aggregate["minimum_mae_reduction_vs_global"] >= -0.05
        ),
        "at_least_80pct_seeds_improve": (
            aggregate["improved_seed_count"] >= minimum_improved_seeds
        ),
        "at_least_80pct_seeds_improve_p90": (
            aggregate["p90_non_regression_seed_count"] >= minimum_improved_seeds
        ),
        "minimum_lower_bound_safety_at_least_85pct": (
            aggregate["minimum_lower_bound_safety"] >= args.coverage - 0.05
        ),
        "mean_safe_release_capture_at_least_25pct": (
            aggregate["mean_safe_release_capture"] >= 0.25
        ),
    }
    gate["passed"] = all(gate.values())
    result = {
        "format": "tailbon_sibling_release_multisplit_gate_v1",
        "trace_root": str(args.trace_root),
        "bon_n": bon_n,
        "live_count_at_gate": bon_n - args.gate_observed_count,
        "max_groups_per_dataset": args.max_groups_per_dataset,
        "observed_counts": args.observed_counts,
        "gate_observed_count": args.gate_observed_count,
        "split_seeds": args.split_seeds,
        "coverage": args.coverage,
        "runs": runs,
        "aggregate": aggregate,
        "gate": gate,
        "decision": (
            "proceed_to_n64_trace_generation"
            if gate["passed"]
            else "do_not_spend_n64_gpu_budget"
        ),
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    output = args.output_root / "multisplit_gate.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({**result, "output": str(output)}, indent=2, sort_keys=True))


def math_ceil_fraction(fraction: float, count: int) -> int:
    quotient, remainder = divmod(int(fraction * 100) * count, 100)
    return quotient + bool(remainder)


if __name__ == "__main__":
    main()
