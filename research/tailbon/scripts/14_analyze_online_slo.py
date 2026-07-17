#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Analyze paired FCFS and dynamic-width online BoN SLO experiments."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tailbon.online import slo_attainment_and_goodput  # noqa: E402

MODES = ("fcfs", "adaptive_width_fcfs")
LOADS = ("070", "090", "110")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-base", type=Path, required=True)
    parser.add_argument(
        "--deadline-multipliers",
        type=float,
        nargs="+",
        default=(1.25, 1.5, 2.0),
    )
    parser.add_argument("--primary-deadline-multiplier", type=float, default=1.5)
    parser.add_argument("--attainment-target", type=float, default=0.90)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load_parent_e2e(path: Path) -> list[float]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [float(row["e2e_s"]) for row in csv.DictReader(handle)]


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize_run(
    result_path: Path,
    deadlines: list[float],
) -> dict[str, Any]:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    e2e = load_parent_e2e(result_path.with_suffix(".parents.csv"))
    duration = float(result["metrics"]["bct_s"])
    arrival_rate = float(result["config"]["arrival_rate_requests_s"])
    deadline_metrics = {}
    for deadline in deadlines:
        completed, attainment, drained_goodput = slo_attainment_and_goodput(
            e2e,
            duration_seconds=duration,
            deadline_seconds=deadline,
        )
        deadline_metrics[f"{deadline:.6f}"] = {
            "deadline_s": deadline,
            "completed_within_slo": completed,
            "attainment": attainment,
            "goodput_requests_s": arrival_rate * attainment,
            "drained_goodput_requests_s": drained_goodput,
        }
    return {
        "arrival_rate_requests_s": arrival_rate,
        "duration_s": duration,
        "arrival_span_s": float(result["metrics"]["arrival_span_s"]),
        "drain_time_s": duration - float(result["metrics"]["arrival_span_s"]),
        "mean_e2e_s": statistics.fmean(e2e),
        "p90_e2e_s": percentile(e2e, 0.90),
        "p99_e2e_s": percentile(e2e, 0.99),
        "request_throughput_s": len(e2e) / duration,
        "preemptions": result["scheduler_telemetry"]["cumulative_preemptions"],
        "wasted_computed_tokens": result["scheduler_telemetry"][
            "cumulative_preempted_computed_tokens"
        ],
        "wasted_output_tokens": result["scheduler_telemetry"][
            "cumulative_preempted_output_tokens"
        ],
        "mean_gpu_util_pct": result["gpu_telemetry"].get("mean_gpu_util_pct", 0.0),
        "max_kv_cache_usage": result["scheduler_telemetry"].get(
            "max_kv_cache_usage", 0.0
        ),
        "pressure_active_steps": result["scheduler_telemetry"].get(
            "pressure_active_steps", 0
        ),
        "pressure_active_fraction": result["scheduler_telemetry"].get(
            "pressure_active_fraction", 0.0
        ),
        "length_mismatches": result["metrics"]["length_mismatches"],
        "parent_order_sha256": result["parent_order_sha256"],
        "arrival_schedule_sha256": result["arrival_schedule_sha256"],
        "deadlines": deadline_metrics,
    }


def gain(baseline: float, candidate: float) -> float:
    return candidate / baseline - 1.0 if baseline else 0.0


def main() -> None:
    args = parse_args()
    if args.primary_deadline_multiplier not in args.deadline_multipliers:
        raise ValueError("primary multiplier must be in --deadline-multipliers")
    if not 0.0 < args.attainment_target <= 1.0:
        raise ValueError("--attainment-target must be in (0, 1]")

    repeats: dict[str, Any] = {}
    missing: dict[str, list[str]] = {}
    for repeat_dir in sorted(args.result_base.glob("repeat_*")):
        required = [
            repeat_dir / "calibration_serial_fcfs.json",
            repeat_dir / "calibration_serial_fcfs.parents.csv",
            repeat_dir / "calibration_saturation_fcfs.json",
        ]
        required.extend(
            repeat_dir / f"load_{load}_{mode}{suffix}"
            for load in LOADS
            for mode in MODES
            for suffix in (".json", ".parents.csv")
        )
        absent = [
            str(path.relative_to(repeat_dir)) for path in required if not path.is_file()
        ]
        if absent:
            missing[repeat_dir.name] = absent
            continue

        serial = json.loads(required[0].read_text(encoding="utf-8"))
        unloaded_p90 = float(serial["metrics"]["p90_request_e2e_s"])
        deadlines = [unloaded_p90 * value for value in args.deadline_multipliers]
        repeat_runs = {
            load: {
                mode: summarize_run(
                    repeat_dir / f"load_{load}_{mode}.json",
                    deadlines,
                )
                for mode in MODES
            }
            for load in LOADS
        }
        for load, modes in repeat_runs.items():
            fcfs = modes["fcfs"]
            dynamic = modes["adaptive_width_fcfs"]
            if fcfs["parent_order_sha256"] != dynamic["parent_order_sha256"]:
                raise RuntimeError(
                    f"Parent order mismatch in {repeat_dir.name}, load {load}"
                )
            if fcfs["arrival_schedule_sha256"] != dynamic["arrival_schedule_sha256"]:
                raise RuntimeError(
                    f"Arrival schedule mismatch in {repeat_dir.name}, load {load}"
                )
        primary_deadline = unloaded_p90 * args.primary_deadline_multiplier
        primary_key = f"{primary_deadline:.6f}"
        sustainable = {}
        sustainable_load = {}
        for mode in MODES:
            feasible = [
                (load, repeat_runs[load][mode]["deadlines"][primary_key])
                for load in LOADS
                if repeat_runs[load][mode]["deadlines"][primary_key]["attainment"]
                >= args.attainment_target
            ]
            sustainable[mode] = max(
                (metrics["goodput_requests_s"] for _, metrics in feasible),
                default=0.0,
            )
            sustainable_load[mode] = max(
                (int(load) / 100.0 for load, _ in feasible),
                default=0.0,
            )
        low_fcfs = repeat_runs[LOADS[0]]["fcfs"]["mean_e2e_s"]
        low_dynamic = repeat_runs[LOADS[0]]["adaptive_width_fcfs"]["mean_e2e_s"]
        repeats[repeat_dir.name] = {
            "unloaded_p90_s": unloaded_p90,
            "primary_deadline_s": primary_deadline,
            "runs": repeat_runs,
            "sustainable_goodput_requests_s": sustainable,
            "sustainable_load_factor": sustainable_load,
            "dynamic_sustainable_goodput_gain": gain(
                sustainable["fcfs"], sustainable["adaptive_width_fcfs"]
            ),
            "dynamic_low_load_mean_e2e_regression": gain(low_fcfs, low_dynamic),
        }

    if not repeats:
        raise RuntimeError(
            f"No complete repeats under {args.result_base}. Missing: {missing}"
        )

    sustainable_gains = [
        repeat["dynamic_sustainable_goodput_gain"] for repeat in repeats.values()
    ]
    low_load_regressions = [
        repeat["dynamic_low_load_mean_e2e_regression"] for repeat in repeats.values()
    ]
    all_lengths_match = all(
        run["length_mismatches"] == 0
        for repeat in repeats.values()
        for load in repeat["runs"].values()
        for run in load.values()
    )
    max_load_feasible_for_both = all(
        repeat["sustainable_load_factor"][mode] >= 1.10
        for repeat in repeats.values()
        for mode in MODES
    )
    dynamic_activated = any(
        repeat["runs"][load]["adaptive_width_fcfs"]["pressure_active_steps"] > 0
        for repeat in repeats.values()
        for load in LOADS
    )
    lowest_load_feasible_for_both = all(
        repeat["runs"][LOADS[0]][mode]["deadlines"][
            f"{repeat['primary_deadline_s']:.6f}"
        ]["attainment"]
        >= args.attainment_target
        for repeat in repeats.values()
        for mode in MODES
    )
    mean_gain = statistics.fmean(sustainable_gains)
    mean_low_regression = statistics.fmean(low_load_regressions)
    if not dynamic_activated:
        decision = "inconclusive_policy_never_activated"
    elif not lowest_load_feasible_for_both:
        decision = "lower_offered_load_range"
    elif max_load_feasible_for_both:
        decision = "increase_offered_load_range"
    elif (
        mean_gain >= 0.10
        and min(sustainable_gains) > 0.0
        and mean_low_regression <= 0.02
        and all_lengths_match
    ):
        decision = "proceed_to_self_tuning_width"
    elif mean_gain > 0.0 and mean_low_regression <= 0.02:
        decision = "promising_expand_repeats_or_load_resolution"
    else:
        decision = "stop_online_dynamic_width_direction"

    analysis = {
        "complete_repeats": len(repeats),
        "missing_incomplete_repeats": missing,
        "deadline_multipliers": args.deadline_multipliers,
        "primary_deadline_multiplier": args.primary_deadline_multiplier,
        "attainment_target": args.attainment_target,
        "repeats": repeats,
        "aggregate": {
            "mean_dynamic_sustainable_goodput_gain": mean_gain,
            "min_dynamic_sustainable_goodput_gain": min(sustainable_gains),
            "mean_dynamic_low_load_e2e_regression": mean_low_regression,
        },
        "all_lengths_match": all_lengths_match,
        "dynamic_policy_activated": dynamic_activated,
        "primary_slo_bracketed": lowest_load_feasible_for_both,
        "decision": decision,
    }
    output = args.output or args.result_base / "online_slo_analysis.json"
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
