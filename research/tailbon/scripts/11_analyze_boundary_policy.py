#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare stock, dynamic-width, and exact boundary-aware scheduling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

MODES = ("fcfs", "adaptive_width_fcfs", "boundary_aware_fcfs")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"Missing result {path}; inspect {path.parent / 'logs'}")
    return json.loads(path.read_text(encoding="utf-8"))


def ratio_improvement(baseline: float, candidate: float) -> float:
    return (baseline - candidate) / baseline if baseline else 0.0


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    metrics = result["metrics"]
    scheduler = result["scheduler_telemetry"]
    gpu = result["gpu_telemetry"]
    target_tokens = int(metrics["target_tokens"])
    wasted_computed = int(scheduler["cumulative_preempted_computed_tokens"])
    boundary_full = int(scheduler.get("hybrid_boundary_new_full_attention_blocks", 0))
    boundary_mamba = int(scheduler.get("hybrid_boundary_new_mamba_blocks", 0))
    bct_s = float(metrics["bct_s"])
    mean_power_w = float(gpu.get("mean_power_w", 0.0))
    return {
        "bct_s": bct_s,
        "throughput_tokens_s": metrics["throughput_tokens_s"],
        "mean_parent_completion_s": metrics["mean_parent_completion_s"],
        "p99_parent_completion_s": metrics["p99_parent_completion_s"],
        "engine_steps": metrics["steps"],
        "length_mismatches": metrics["length_mismatches"],
        "preemptions": scheduler["cumulative_preemptions"],
        "wasted_computed_tokens": wasted_computed,
        "wasted_output_tokens": scheduler["cumulative_preempted_output_tokens"],
        "useful_compute_fraction": target_tokens
        / max(1, target_tokens + wasted_computed),
        "mean_gpu_util_pct": gpu.get("mean_gpu_util_pct", 0.0),
        "mean_memory_util_pct": gpu.get("mean_memory_util_pct", 0.0),
        "mean_power_w": mean_power_w,
        "estimated_energy_wh": mean_power_w * bct_s / 3600.0,
        "mean_decode_scheduled": scheduler.get("hybrid_mean_decode_scheduled", 0.0),
        "p95_decode_scheduled": scheduler.get("hybrid_p95_decode_scheduled", 0.0),
        "mean_engine_step_ms": scheduler.get("mean_engine_step_ms", 0.0),
        "p95_engine_step_ms": scheduler.get("p95_engine_step_ms", 0.0),
        "mean_boundary_step_ms": scheduler.get("mean_boundary_step_ms", 0.0),
        "mean_nonboundary_step_ms": scheduler.get("mean_nonboundary_step_ms", 0.0),
        "boundary_allocation_failures": scheduler[
            "hybrid_boundary_allocation_failures"
        ],
        "boundary_full_attention_blocks": boundary_full,
        "boundary_mamba_blocks": boundary_mamba,
        "boundary_mamba_block_fraction": boundary_mamba
        / max(1, boundary_full + boundary_mamba),
        "boundary_defer_steps": scheduler.get("boundary_policy_defer_steps", 0),
        "boundary_deferred_crossings": scheduler.get(
            "boundary_policy_deferred_crossings", 0
        ),
        "boundary_forced_progress_steps": scheduler.get(
            "boundary_policy_forced_progress_steps", 0
        ),
        "boundary_max_predicted_demand_blocks": scheduler.get(
            "boundary_policy_max_predicted_demand_blocks", 0
        ),
        "boundary_min_available_blocks_when_deferred": scheduler.get(
            "boundary_policy_min_available_blocks", 0
        ),
        "pressure_active_fraction": scheduler["pressure_active_fraction"],
        "pressure_on_nonboundary_fraction": scheduler[
            "hybrid_pressure_on_nonboundary_fraction"
        ],
        "pressure_without_boundary_candidate_fraction": scheduler.get(
            "hybrid_pressure_without_boundary_candidate_fraction", 0.0
        ),
    }


def main() -> None:
    args = parse_args()
    raw = {mode: load(args.result_root / f"{mode}.json") for mode in MODES}
    summaries = {mode: summarize(result) for mode, result in raw.items()}
    fcfs = summaries["fcfs"]
    dynamic = summaries["adaptive_width_fcfs"]
    boundary = summaries["boundary_aware_fcfs"]

    comparisons = {
        "dynamic_vs_fcfs": {
            "bct_improvement": ratio_improvement(
                float(fcfs["bct_s"]), float(dynamic["bct_s"])
            ),
            "throughput_improvement": float(dynamic["throughput_tokens_s"])
            / float(fcfs["throughput_tokens_s"])
            - 1.0,
        },
        "boundary_vs_fcfs": {
            "bct_improvement": ratio_improvement(
                float(fcfs["bct_s"]), float(boundary["bct_s"])
            ),
            "throughput_improvement": float(boundary["throughput_tokens_s"])
            / float(fcfs["throughput_tokens_s"])
            - 1.0,
        },
        "boundary_vs_dynamic": {
            "bct_improvement": ratio_improvement(
                float(dynamic["bct_s"]), float(boundary["bct_s"])
            ),
            "throughput_improvement": float(boundary["throughput_tokens_s"])
            / float(dynamic["throughput_tokens_s"])
            - 1.0,
            "decode_width_change": float(boundary["mean_decode_scheduled"])
            - float(dynamic["mean_decode_scheduled"]),
            "gpu_util_change_pct_points": float(boundary["mean_gpu_util_pct"])
            - float(dynamic["mean_gpu_util_pct"]),
            "energy_reduction": ratio_improvement(
                float(dynamic["estimated_energy_wh"]),
                float(boundary["estimated_energy_wh"]),
            ),
        },
    }

    incremental_bct = comparisons["boundary_vs_dynamic"]["bct_improvement"]
    if incremental_bct >= 0.03:
        decision = "proceed_to_repeats_and_n64"
    elif incremental_bct >= -0.01 and int(boundary["preemptions"]) <= int(
        dynamic["preemptions"]
    ):
        decision = "promising_but_optimize_boundary_budget"
    else:
        decision = "keep_dynamic_width_and_stop_boundary_policy"

    analysis = {
        "config": {
            "bon_n": raw["fcfs"]["config"]["bon_n"],
            "branch_requests": raw["fcfs"]["metrics"]["branch_requests"],
            "target_tokens": raw["fcfs"]["metrics"]["target_tokens"],
        },
        "modes": summaries,
        "comparisons": comparisons,
        "decision": decision,
        "interpretation_guards": {
            "all_lengths_match": all(
                int(summary["length_mismatches"]) == 0 for summary in summaries.values()
            ),
            "mamba_dominates_boundary_allocations": float(
                boundary["boundary_mamba_block_fraction"]
            )
            >= 0.50,
            "boundary_policy_avoids_broad_nonboundary_throttling": float(
                boundary["pressure_without_boundary_candidate_fraction"]
            )
            < float(dynamic["pressure_without_boundary_candidate_fraction"]),
        },
    }
    output = args.output or args.result_root / "boundary_policy_analysis.json"
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
