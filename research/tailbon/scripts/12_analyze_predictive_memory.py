#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Analyze paired predictive-memory controller experiments."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

MODES = (
    "fcfs",
    "adaptive_width_fcfs",
    "predictive_fcfs",
    "predictive_oracle_release",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-base", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def summarize(result: dict[str, Any]) -> dict[str, float | int | bool]:
    metrics = result["metrics"]
    scheduler = result["scheduler_telemetry"]
    gpu = result["gpu_telemetry"]
    bct = float(metrics["bct_s"])
    power = float(gpu.get("mean_power_w", 0.0))
    return {
        "bct_s": bct,
        "throughput_tokens_s": float(metrics["throughput_tokens_s"]),
        "mean_parent_completion_s": float(metrics["mean_parent_completion_s"]),
        "p99_parent_completion_s": float(metrics["p99_parent_completion_s"]),
        "preemptions": int(scheduler["cumulative_preemptions"]),
        "wasted_computed_tokens": int(
            scheduler["cumulative_preempted_computed_tokens"]
        ),
        "wasted_output_tokens": int(scheduler["cumulative_preempted_output_tokens"]),
        "mean_decode_scheduled": float(
            scheduler.get("hybrid_mean_decode_scheduled", 0.0)
        ),
        "mean_engine_step_ms": float(scheduler.get("mean_engine_step_ms", 0.0)),
        "mean_gpu_util_pct": float(gpu.get("mean_gpu_util_pct", 0.0)),
        "estimated_energy_wh": power * bct / 3600.0,
        "controller_horizon_tokens": int(
            scheduler.get("boundary_policy_horizon_tokens", 0)
        ),
        "controller_mean_selected": float(
            scheduler.get("boundary_policy_mean_selected_requests", 0.0)
        ),
        "controller_mean_deferred": float(
            scheduler.get("boundary_policy_mean_deferred_requests", 0.0)
        ),
        "controller_max_predicted_peak_blocks": int(
            scheduler.get("boundary_policy_max_predicted_peak_blocks", 0)
        ),
        "controller_forced_progress_steps": int(
            scheduler.get("boundary_policy_forced_progress_steps", 0)
        ),
        "controller_mean_planning_ms": float(
            scheduler.get("boundary_policy_mean_planning_ms", 0.0)
        ),
        "controller_p95_planning_ms": float(
            scheduler.get("boundary_policy_p95_planning_ms", 0.0)
        ),
        "oracle_ranking": bool(scheduler.get("boundary_policy_oracle_ranking", False)),
        "length_mismatches": int(metrics["length_mismatches"]),
    }


def improvement(baseline: float, candidate: float) -> float:
    return (baseline - candidate) / baseline if baseline else 0.0


def main() -> None:
    args = parse_args()
    repeats: dict[str, dict[str, dict[str, float | int | bool]]] = {}
    for repeat_dir in sorted(args.result_base.glob("repeat_*")):
        paths = {mode: repeat_dir / f"{mode}.json" for mode in MODES}
        if not all(path.is_file() for path in paths.values()):
            continue
        repeats[repeat_dir.name] = {
            mode: summarize(json.loads(path.read_text(encoding="utf-8")))
            for mode, path in paths.items()
        }
    if not repeats:
        discovered = {
            repeat_dir.name: [
                mode for mode in MODES if not (repeat_dir / f"{mode}.json").is_file()
            ]
            for repeat_dir in sorted(args.result_base.glob("repeat_*"))
        }
        raise RuntimeError(
            f"No complete paired repeats under {args.result_base}. "
            f"Missing modes by repeat: {discovered}. Inspect each logs/ directory."
        )

    normalized: dict[str, list[float]] = {mode: [] for mode in MODES[1:]}
    oracle_vs_predictive: list[float] = []
    predictive_vs_dynamic_bct: list[float] = []
    predictive_vs_dynamic_mean_parent: list[float] = []
    oracle_vs_dynamic_mean_parent: list[float] = []
    for modes in repeats.values():
        fcfs_bct = float(modes["fcfs"]["bct_s"])
        for mode in MODES[1:]:
            normalized[mode].append(improvement(fcfs_bct, float(modes[mode]["bct_s"])))
        oracle_vs_predictive.append(
            improvement(
                float(modes["predictive_fcfs"]["bct_s"]),
                float(modes["predictive_oracle_release"]["bct_s"]),
            )
        )
        predictive_vs_dynamic_bct.append(
            improvement(
                float(modes["adaptive_width_fcfs"]["bct_s"]),
                float(modes["predictive_fcfs"]["bct_s"]),
            )
        )
        predictive_vs_dynamic_mean_parent.append(
            improvement(
                float(modes["adaptive_width_fcfs"]["mean_parent_completion_s"]),
                float(modes["predictive_fcfs"]["mean_parent_completion_s"]),
            )
        )
        oracle_vs_dynamic_mean_parent.append(
            improvement(
                float(modes["adaptive_width_fcfs"]["mean_parent_completion_s"]),
                float(modes["predictive_oracle_release"]["mean_parent_completion_s"]),
            )
        )

    aggregate = {
        mode: {
            "mean_bct_improvement_vs_fcfs": statistics.fmean(values),
            "min_bct_improvement_vs_fcfs": min(values),
            "max_bct_improvement_vs_fcfs": max(values),
        }
        for mode, values in normalized.items()
    }
    oracle_gain = statistics.fmean(oracle_vs_predictive)
    predictive_gain = statistics.fmean(normalized["predictive_fcfs"])
    dynamic_gain = statistics.fmean(normalized["adaptive_width_fcfs"])
    predictive_mean_parent_gain = statistics.fmean(predictive_vs_dynamic_mean_parent)
    oracle_mean_parent_gain = statistics.fmean(oracle_vs_dynamic_mean_parent)
    if (
        predictive_gain < dynamic_gain - 0.02
        and oracle_gain < 0.02
        and oracle_mean_parent_gain < 0.0
    ):
        decision = "stop_predictive_memory_direction"
    elif oracle_gain >= 0.03:
        decision = "predictor_has_value_continue_to_online_model"
    elif predictive_gain >= dynamic_gain:
        decision = "predictive_memory_works_without_length_predictor"
    else:
        decision = "optimize_forecast_then_retest"

    analysis = {
        "complete_repeats": len(repeats),
        "repeats": repeats,
        "aggregate": aggregate,
        "oracle_release_gain_over_predictive_fcfs": oracle_gain,
        "predictive_fcfs_gain_over_dynamic": {
            "bct": statistics.fmean(predictive_vs_dynamic_bct),
            "mean_parent_completion": predictive_mean_parent_gain,
        },
        "oracle_release_mean_parent_gain_over_dynamic": oracle_mean_parent_gain,
        "decision": decision,
        "all_lengths_match": all(
            int(summary["length_mismatches"]) == 0
            for modes in repeats.values()
            for summary in modes.values()
        ),
    }
    output = args.output or args.result_base / "predictive_memory_analysis.json"
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
