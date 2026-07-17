#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Analyze paired safe-regime oracle tail-admission experiments."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

MODES = (
    "adaptive_width_fcfs",
    "regime_oracle_q125",
    "regime_oracle_q250",
    "regime_oracle_q500",
)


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
        "throughput_tokens_s": float(metrics["throughput_tokens_s"]),
        "mean_parent_completion_s": float(metrics["mean_parent_completion_s"]),
        "p99_parent_completion_s": float(metrics["p99_parent_completion_s"]),
        "preemptions": int(scheduler["cumulative_preemptions"]),
        "wasted_output_tokens": int(scheduler["cumulative_preempted_output_tokens"]),
        "mean_gpu_util_pct": float(gpu.get("mean_gpu_util_pct", 0.0)),
        "safe_admissions": int(scheduler.get("regime_tail_safe_admissions", 0)),
        "tail_admissions": int(scheduler.get("regime_tail_admissions", 0)),
        "pressure_fcfs_admissions": int(
            scheduler.get("regime_tail_pressure_fcfs_admissions", 0)
        ),
        "tail_target_tokens": int(scheduler.get("regime_tail_target_tokens", 0)),
        "fcfs_target_tokens": int(scheduler.get("regime_tail_fcfs_target_tokens", 0)),
        "length_mismatches": int(metrics["length_mismatches"]),
    }


def main() -> None:
    args = parse_args()
    repeats: dict[str, dict[str, dict[str, float | int]]] = {}
    missing: dict[str, list[str]] = {}
    for repeat_dir in sorted(args.result_base.glob("repeat_*")):
        absent = [mode for mode in MODES if not (repeat_dir / f"{mode}.json").is_file()]
        if absent:
            missing[repeat_dir.name] = absent
            continue
        repeats[repeat_dir.name] = {
            mode: summarize(
                json.loads((repeat_dir / f"{mode}.json").read_text(encoding="utf-8"))
            )
            for mode in MODES
        }
    if not repeats:
        raise RuntimeError(
            f"No complete paired repeats under {args.result_base}. Missing: {missing}"
        )

    aggregate: dict[str, dict[str, float | bool]] = {}
    for mode in MODES[1:]:
        bct_gains = []
        throughput_gains = []
        mean_parent_regressions = []
        for result in repeats.values():
            baseline = result[MODES[0]]
            candidate = result[mode]
            bct_gains.append(
                improvement(float(baseline["bct_s"]), float(candidate["bct_s"]))
            )
            throughput_gains.append(
                float(candidate["throughput_tokens_s"])
                / float(baseline["throughput_tokens_s"])
                - 1.0
            )
            mean_parent_regressions.append(
                float(candidate["mean_parent_completion_s"])
                / float(baseline["mean_parent_completion_s"])
                - 1.0
            )
        mean_bct_gain = statistics.fmean(bct_gains)
        mean_parent_regression = statistics.fmean(mean_parent_regressions)
        aggregate[mode] = {
            "mean_bct_gain_over_dynamic": mean_bct_gain,
            "min_bct_gain_over_dynamic": min(bct_gains),
            "mean_throughput_gain_over_dynamic": statistics.fmean(throughput_gains),
            "mean_parent_regression": mean_parent_regression,
            "passes_oracle_gate": (
                mean_bct_gain >= 0.05
                and min(bct_gains) > 0.0
                and mean_parent_regression <= 0.02
            ),
        }

    passing = [
        mode for mode, values in aggregate.items() if values["passes_oracle_gate"]
    ]
    analysis = {
        "complete_repeats": len(repeats),
        "missing_incomplete_repeats": missing,
        "repeats": repeats,
        "aggregate": aggregate,
        "decision": (
            "continue_to_online_tail_predictor"
            if passing
            else "drop_tail_first_direction"
        ),
        "passing_modes": passing,
        "all_lengths_match": all(
            int(summary["length_mismatches"]) == 0
            for result in repeats.values()
            for summary in result.values()
        ),
    }
    output = args.output or args.result_base / "regime_tail_analysis.json"
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
