#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tailbon.sibling_survival import evaluate_sibling_survival
from tailbon.trace import load_trace_root


def comma_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate parent-adaptive aggregate sibling survival."
    )
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observed-counts", type=comma_ints, default=[4, 8, 16])
    parser.add_argument("--gate-observed-count", type=int)
    parser.add_argument("--horizons", type=comma_ints, default=[272, 544, 1024])
    parser.add_argument("--block-size", type=int, default=544)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--interval", type=float, default=0.90)
    args = parser.parse_args()

    result = evaluate_sibling_survival(
        load_trace_root(args.trace_root),
        observed_counts=args.observed_counts,
        horizons=args.horizons,
        block_size=args.block_size,
        split_seed=args.split_seed,
        interval=args.interval,
    )
    gate_observed_count = args.gate_observed_count or max(args.observed_counts)
    if gate_observed_count not in args.observed_counts:
        parser.error("--gate-observed-count must be in --observed-counts")
    selected_observation = str(gate_observed_count)
    boundary = result["results"][selected_observation]["next_boundary"]
    global_mae = boundary["global"]["mae_count"]
    adaptive = boundary["parent_adaptive"]
    reduction = (global_mae - adaptive["mae_count"]) / max(1e-12, global_mae)
    live_count = result["bon_n"] - gate_observed_count
    gate = {
        "observed_count": gate_observed_count,
        "boundary_mae_reduction_vs_global": reduction,
        "boundary_p90_error": adaptive["p90_absolute_error"],
        "interval_coverage": adaptive["interval_coverage"],
        "passed": (
            reduction >= 0.20
            and adaptive["p90_absolute_error"] <= max(2.0, 0.10 * live_count)
            and adaptive["interval_coverage"] >= 0.85
        ),
    }
    result["gate"] = gate
    result["decision"] = (
        "proceed_to_trace_scheduler_replay"
        if gate["passed"]
        else "reject_parent_survival_controller"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "bon_n": result["bon_n"],
                "decision": result["decision"],
                "gate": gate,
                "selected_observation_boundary": boundary,
                "output": str(args.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
