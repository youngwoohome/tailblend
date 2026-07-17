#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Analyze paired utilization-based dynamic-width grid experiments."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-base", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def improvement(baseline: float, candidate: float) -> float:
    return (baseline - candidate) / baseline if baseline else 0.0


def summarize(result: dict[str, Any]) -> dict[str, float | int]:
    metrics = result["metrics"]
    scheduler = result["scheduler_telemetry"]
    gpu = result["gpu_telemetry"]
    return {
        "bct_s": float(metrics["bct_s"]),
        "mean_parent_e2e_s": float(metrics["mean_parent_completion_s"]),
        "p99_parent_e2e_s": float(metrics["p99_parent_completion_s"]),
        "throughput_tokens_s": float(metrics["throughput_tokens_s"]),
        "preemptions": int(scheduler["cumulative_preemptions"]),
        "wasted_computed_tokens": int(
            scheduler["cumulative_preempted_computed_tokens"]
        ),
        "wasted_output_tokens": int(scheduler["cumulative_preempted_output_tokens"]),
        "pressure_active_fraction": float(
            scheduler.get("pressure_active_fraction", 0.0)
        ),
        "mean_admitted_decode_width": float(
            scheduler.get("mean_admitted_decode_width", 0.0)
        ),
        "max_kv_cache_usage": float(scheduler.get("max_kv_cache_usage", 0.0)),
        "mean_gpu_util_pct": float(gpu.get("mean_gpu_util_pct", 0.0)),
        "length_mismatches": int(metrics["length_mismatches"]),
    }


def main() -> None:
    args = parse_args()
    configurations = []
    incomplete = {}
    for config_dir in sorted(args.result_base.glob("high_*/critical_*/curve_*")):
        fcfs_path = config_dir / "fcfs.json"
        dynamic_path = config_dir / "adaptive_width_fcfs.json"
        missing = [
            path.name for path in (fcfs_path, dynamic_path) if not path.is_file()
        ]
        if missing:
            incomplete[str(config_dir.relative_to(args.result_base))] = missing
            continue

        fcfs_result = json.loads(fcfs_path.read_text(encoding="utf-8"))
        dynamic_result = json.loads(dynamic_path.read_text(encoding="utf-8"))
        if fcfs_result["parent_order_sha256"] != dynamic_result["parent_order_sha256"]:
            raise RuntimeError(f"Parent order mismatch under {config_dir}")
        if (
            fcfs_result["arrival_schedule_sha256"]
            != dynamic_result["arrival_schedule_sha256"]
        ):
            raise RuntimeError(f"Arrival schedule mismatch under {config_dir}")

        fcfs = summarize(fcfs_result)
        dynamic = summarize(dynamic_result)
        config = dynamic_result["config"]
        bct_gain = improvement(float(fcfs["bct_s"]), float(dynamic["bct_s"]))
        e2e_gain = improvement(
            float(fcfs["mean_parent_e2e_s"]),
            float(dynamic["mean_parent_e2e_s"]),
        )
        configurations.append(
            {
                "high": float(config["kv_high_watermark"]),
                "critical": float(config["kv_critical_watermark"]),
                "curve": str(config["width_curve"]),
                "bct_gain_vs_paired_fcfs": bct_gain,
                "mean_parent_e2e_gain_vs_paired_fcfs": e2e_gain,
                "throughput_gain_vs_paired_fcfs": (
                    float(dynamic["throughput_tokens_s"])
                    / float(fcfs["throughput_tokens_s"])
                    - 1.0
                ),
                "eligible_no_mean_e2e_regression": e2e_gain >= -0.02,
                "fcfs": fcfs,
                "dynamic": dynamic,
            }
        )
    if not configurations:
        raise RuntimeError(
            f"No complete paired configurations under {args.result_base}. "
            f"Incomplete: {incomplete}"
        )

    configurations.sort(key=lambda item: item["bct_gain_vs_paired_fcfs"], reverse=True)
    eligible = [
        item for item in configurations if item["eligible_no_mean_e2e_regression"]
    ]
    by_curve = {}
    for curve in sorted({str(item["curve"]) for item in configurations}):
        members = [item for item in configurations if item["curve"] == curve]
        by_curve[curve] = {
            "complete_configurations": len(members),
            "mean_bct_gain": statistics.fmean(
                float(item["bct_gain_vs_paired_fcfs"]) for item in members
            ),
            "best_bct_gain": max(
                float(item["bct_gain_vs_paired_fcfs"]) for item in members
            ),
        }

    fcfs_bcts = [float(item["fcfs"]["bct_s"]) for item in configurations]
    analysis = {
        "complete_configurations": len(configurations),
        "incomplete_configurations": incomplete,
        "all_lengths_match": all(
            int(side["length_mismatches"]) == 0
            for item in configurations
            for side in (item["fcfs"], item["dynamic"])
        ),
        "paired_fcfs_bct_mean_s": statistics.fmean(fcfs_bcts),
        "paired_fcfs_bct_stdev_s": (
            statistics.stdev(fcfs_bcts) if len(fcfs_bcts) > 1 else 0.0
        ),
        "by_curve": by_curve,
        "best_eligible_configuration": eligible[0] if eligible else None,
        "ranked_configurations": configurations,
    }
    output = args.output or args.result_base / "dynamic_width_grid_analysis.json"
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
