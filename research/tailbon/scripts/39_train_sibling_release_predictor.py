#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from tailbon.sibling_release_predictor import train_release_predictor
from tailbon.trace import load_trace_root


def comma_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and gate aggregate sibling release prediction."
    )
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--observed-counts", type=comma_ints, default=[4, 8, 16])
    parser.add_argument("--gate-observed-count", type=int, required=True)
    parser.add_argument("--block-size", type=int, default=544)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--coverage", type=float, default=0.90)
    parser.add_argument("--max-groups-per-dataset", type=int)
    args = parser.parse_args()
    if args.gate_observed_count not in args.observed_counts:
        parser.error("--gate-observed-count must be in --observed-counts")

    traces = load_trace_root(args.trace_root)
    if args.max_groups_per_dataset is not None:
        traces = [
            replace(trace, groups=trace.groups[: args.max_groups_per_dataset])
            for trace in traces
        ]
    result = train_release_predictor(
        traces,
        output_dir=args.output_dir,
        observed_counts=args.observed_counts,
        block_size=args.block_size,
        split_seed=args.split_seed,
        coverage=args.coverage,
    )
    selected = result["results"][str(args.gate_observed_count)]
    global_metrics = selected["global"]
    learned = selected["learned_conformal"]
    mae_reduction = (global_metrics["mae_count"] - learned["mae_count"]) / max(
        1e-12, global_metrics["mae_count"]
    )
    p90_non_regression = (
        learned["p90_absolute_error"] <= global_metrics["p90_absolute_error"]
    )
    gate = {
        "observed_count": args.gate_observed_count,
        "mae_reduction_vs_global": mae_reduction,
        "p90_non_regression_vs_global": p90_non_regression,
        "lower_bound_safety": learned["lower_bound_safety"],
        "safe_release_capture": learned["safe_release_capture"],
        "positive_credit_fraction": learned["positive_credit_fraction"],
        "passed": (
            mae_reduction >= 0.20
            and p90_non_regression
            and learned["lower_bound_safety"] >= args.coverage - 0.05
            and learned["safe_release_capture"] >= 0.25
        ),
    }
    result["gate"] = gate
    result["decision"] = (
        "proceed_to_n64_trace_generation"
        if gate["passed"]
        else "do_not_spend_n64_gpu_budget"
    )
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "gate": gate,
                "selected_results": selected,
                "summary": str(summary_path),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
