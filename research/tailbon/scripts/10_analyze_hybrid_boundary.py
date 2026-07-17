#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize the N=32 hybrid-boundary causality pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load_result(path: Path) -> dict[str, Any]:
    if not path.is_file():
        log_path = path.parent / "logs" / f"{path.stem}.log"
        raise RuntimeError(
            f"Missing experiment result: {path}. The GPU task did not finish "
            f"successfully; inspect {log_path}."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def mode_summary(result: dict[str, Any]) -> dict[str, Any]:
    metrics = result["metrics"]
    scheduler = result["scheduler_telemetry"]
    return {
        "bct_s": metrics["bct_s"],
        "throughput_tokens_s": metrics["throughput_tokens_s"],
        "mean_running_width": metrics["mean_running_width_time_weighted"],
        "cumulative_preemptions": scheduler["cumulative_preemptions"],
        "wasted_output_tokens": scheduler["cumulative_preempted_output_tokens"],
        "cache_block_size": scheduler["hybrid_cache_block_size"],
        "boundary_steps": scheduler["hybrid_boundary_steps"],
        "boundary_step_fraction": scheduler["hybrid_boundary_step_fraction"],
        "boundary_attempted": scheduler["hybrid_boundary_attempted"],
        "boundary_scheduled": scheduler["hybrid_boundary_scheduled"],
        "decode_allocation_failures": scheduler["hybrid_decode_allocation_failures"],
        "boundary_allocation_failures": scheduler[
            "hybrid_boundary_allocation_failures"
        ],
        "boundary_allocation_failure_fraction": scheduler[
            "hybrid_boundary_allocation_failure_fraction"
        ],
        "max_boundary_width": scheduler["hybrid_max_boundary_width"],
        "max_parent_boundary_width": scheduler["hybrid_max_parent_boundary_width"],
        "step_preemptions": scheduler["hybrid_step_preemptions"],
        "preemptions_on_boundary_steps": scheduler[
            "hybrid_preemptions_on_boundary_steps"
        ],
        "boundary_preemption_fraction": scheduler[
            "hybrid_boundary_preemption_fraction"
        ],
        "pressure_on_nonboundary_fraction": scheduler[
            "hybrid_pressure_on_nonboundary_fraction"
        ],
        "min_free_blocks_before": scheduler["hybrid_min_free_blocks_before"],
        "min_free_blocks_after": scheduler["hybrid_min_free_blocks_after"],
    }


def main() -> None:
    args = parse_args()
    fcfs_result = load_result(args.result_root / "fcfs.json")
    dynamic_result = load_result(args.result_root / "adaptive_width_fcfs.json")
    fcfs = mode_summary(fcfs_result)
    dynamic = mode_summary(dynamic_result)

    bon_n = int(fcfs_result["config"]["bon_n"])
    bct_improvement = (float(fcfs["bct_s"]) - float(dynamic["bct_s"])) / float(
        fcfs["bct_s"]
    )
    boundary_concentration = float(fcfs["boundary_allocation_failure_fraction"])
    parent_synchronization = int(fcfs["max_parent_boundary_width"]) / max(1, bon_n)
    boundary_signal = boundary_concentration >= 0.70
    synchronization_signal = parent_synchronization >= 0.50
    dynamic_overthrottling_signal = (
        float(dynamic["pressure_on_nonboundary_fraction"]) >= 0.10
    )

    if boundary_signal and synchronization_signal and dynamic_overthrottling_signal:
        decision = "proceed_to_boundary_aware_scheduler"
    elif boundary_signal and synchronization_signal:
        decision = "boundary_mechanism_confirmed_but_no_clear_headroom"
    else:
        decision = "stop_hybrid_boundary_direction"

    analysis = {
        "bon_n": bon_n,
        "fcfs": fcfs,
        "adaptive_width_fcfs": dynamic,
        "comparison": {
            "dynamic_bct_improvement": bct_improvement,
            "fcfs_boundary_allocation_failure_fraction": (boundary_concentration),
            "fcfs_boundary_preemption_fraction": fcfs["boundary_preemption_fraction"],
            "fcfs_parent_synchronization_fraction": parent_synchronization,
            "dynamic_pressure_on_nonboundary_fraction": dynamic[
                "pressure_on_nonboundary_fraction"
            ],
        },
        "signals": {
            "boundary_causes_at_least_70pct_allocation_failures": (boundary_signal),
            "one_parent_crosses_at_least_half_n_together": (synchronization_signal),
            "dynamic_throttles_at_least_10pct_nonboundary_steps": (
                dynamic_overthrottling_signal
            ),
        },
        "decision": decision,
        "note": (
            "The first two signals test the hybrid-boundary cause. The third "
            "only indicates potential headroom over generic dynamic width."
        ),
    }

    output = args.output or args.result_root / "boundary_analysis.json"
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
