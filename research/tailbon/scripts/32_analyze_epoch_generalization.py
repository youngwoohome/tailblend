#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Analyze epoch reservation across BoN width and physical cache capacity."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

POLICIES = ("fcfs", "step_090", "epoch_reservation")


def load(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("length_mismatches"):
        raise RuntimeError(f"Replay length mismatch in {path}")
    return result


def gain(reference: float, value: float) -> float:
    return (reference - value) / reference if reference else 0.0


def stats(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-base", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-repeats", type=int, default=3)
    args = parser.parse_args()

    configurations: dict[str, Any] = {}
    incomplete: dict[str, list[str]] = {}
    pressure_epoch_vs_step: list[float] = []
    pressure_epoch_parent_vs_step: list[float] = []
    no_pressure_epoch_vs_fcfs: list[float] = []
    no_pressure_parent_vs_fcfs: list[float] = []

    for bon_dir in sorted(args.result_base.glob("bon_n_*")):
        for memory_dir in sorted(bon_dir.glob("memory_*")):
            key = f"{bon_dir.name}/{memory_dir.name}"
            repeat_rows: list[dict[str, Any]] = []
            for repeat_dir in sorted(memory_dir.glob("repeat_*")):
                paths = {policy: repeat_dir / f"{policy}.json" for policy in POLICIES}
                absent = [p for p, path in paths.items() if not path.is_file()]
                if absent:
                    incomplete[str(repeat_dir.relative_to(args.result_base))] = absent
                    continue
                results = {policy: load(path) for policy, path in paths.items()}
                fcfs = results["fcfs"]["metrics"]
                step = results["step_090"]["metrics"]
                epoch = results["epoch_reservation"]["metrics"]
                repeat_rows.append(
                    {
                        "repeat": repeat_dir.name,
                        "fcfs_preemptions": results["fcfs"]["scheduler_telemetry"].get(
                            "cumulative_preemptions", 0
                        ),
                        "epoch_preemptions": results["epoch_reservation"][
                            "scheduler_telemetry"
                        ].get("cumulative_preemptions", 0),
                        "epoch_pressure_fraction": results["epoch_reservation"][
                            "scheduler_telemetry"
                        ].get("pressure_active_fraction", 0.0),
                        "epoch_bct_gain_vs_fcfs": gain(fcfs["bct_s"], epoch["bct_s"]),
                        "epoch_parent_gain_vs_fcfs": gain(
                            fcfs["mean_parent_completion_s"],
                            epoch["mean_parent_completion_s"],
                        ),
                        "epoch_bct_gain_vs_step": gain(step["bct_s"], epoch["bct_s"]),
                        "epoch_parent_gain_vs_step": gain(
                            step["mean_parent_completion_s"],
                            epoch["mean_parent_completion_s"],
                        ),
                    }
                )
            if not repeat_rows:
                continue
            metric_names = [name for name in repeat_rows[0] if name != "repeat"]
            aggregate = {
                name: stats([float(row[name]) for row in repeat_rows])
                for name in metric_names
            }
            pressure = aggregate["fcfs_preemptions"]["mean"] > 0.0
            configurations[key] = {
                "complete_repeats": len(repeat_rows),
                "pressure_regime": pressure,
                "aggregate": aggregate,
                "repeats": repeat_rows,
            }
            if pressure:
                pressure_epoch_vs_step.append(
                    aggregate["epoch_bct_gain_vs_step"]["mean"]
                )
                pressure_epoch_parent_vs_step.append(
                    aggregate["epoch_parent_gain_vs_step"]["mean"]
                )
            else:
                no_pressure_epoch_vs_fcfs.append(
                    aggregate["epoch_bct_gain_vs_fcfs"]["mean"]
                )
                no_pressure_parent_vs_fcfs.append(
                    aggregate["epoch_parent_gain_vs_fcfs"]["mean"]
                )

    complete = bool(configurations) and all(
        row["complete_repeats"] >= args.expected_repeats
        for row in configurations.values()
    )
    pressure_matches_step = bool(pressure_epoch_vs_step) and (
        statistics.fmean(pressure_epoch_vs_step) >= -0.05
        and statistics.fmean(pressure_epoch_parent_vs_step) >= -0.05
        and min(pressure_epoch_vs_step) >= -0.10
        and min(pressure_epoch_parent_vs_step) >= -0.10
    )
    low_pressure_neutral = not no_pressure_epoch_vs_fcfs or (
        statistics.fmean(no_pressure_epoch_vs_fcfs) >= -0.03
        and statistics.fmean(no_pressure_parent_vs_fcfs) >= -0.03
    )
    if complete and pressure_matches_step and low_pressure_neutral:
        decision = "proceed_to_open_loop"
    else:
        decision = "do_not_proceed_to_open_loop"

    analysis = {
        "decision": decision,
        "complete": complete,
        "incomplete": incomplete,
        "gate": {
            "pressure_matches_step": pressure_matches_step,
            "low_pressure_neutral": low_pressure_neutral,
            "mean_pressure_bct_gain_vs_step": (
                statistics.fmean(pressure_epoch_vs_step)
                if pressure_epoch_vs_step
                else None
            ),
            "mean_pressure_parent_gain_vs_step": (
                statistics.fmean(pressure_epoch_parent_vs_step)
                if pressure_epoch_parent_vs_step
                else None
            ),
        },
        "configurations": configurations,
        "method": {
            "fixed_utilization_threshold": None,
            "capacity_inputs": [
                "free_blocks",
                "blocks_per_crossing",
                "cache_block_size",
                "request_block_phase",
            ],
            "horizon": "ceil(cache_block_size / 2)",
        },
    }
    output = args.output or args.result_base / "epoch_generalization_analysis.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
