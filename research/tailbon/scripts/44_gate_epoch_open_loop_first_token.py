#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fail closed before the paired interactive Epoch experiment is submitted."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def mean_csv_field(path: Path, field: str) -> float:
    with path.open(newline="", encoding="utf-8") as handle:
        values = [float(row[field]) for row in csv.DictReader(handle)]
    if not values:
        raise RuntimeError(f"No rows in {path}")
    return statistics.fmean(values)


def prior_first_token_gains(roots: list[Path]) -> list[float]:
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for root in roots:
        path = root / "sweep_summary_by_slo.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["aggregation"] != "p99" or int(row["bon"]) != 16:
                    continue
                values[row["dataset"]][row["mode"]].append(
                    float(row["goodput_tokens_s"])
                )

    gains = []
    for modes in values.values():
        if "tail_blend" not in modes or "irp_eager" not in modes:
            continue
        candidate = statistics.fmean(modes["tail_blend"])
        baseline = statistics.fmean(modes["irp_eager"])
        gains.append(candidate / baseline - 1.0)
    return gains


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tailbon-root", type=Path, required=True)
    parser.add_argument("--tailblend-root", type=Path, required=True)
    parser.add_argument("--rates", nargs=3, type=float, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    calibration_root = (
        args.tailbon_root
        / "results/epoch_open_loop_calibration/max_tokens_8192/bon_n_32"
        / "max_num_seqs_512/run_01"
    )
    saturated = json.loads(
        (calibration_root / "rate_0050_fcfs.json").read_text(encoding="utf-8")
    )
    tokens_per_parent = float(saturated["metrics"]["actual_tokens"]) / float(
        saturated["metrics"]["completed_parents"]
    )
    saturation_parent_rate = (
        float(saturated["metrics"]["throughput_tokens_s"]) / tokens_per_parent
    )
    offered_loads = [rate / saturation_parent_rate for rate in args.rates]

    epoch_root = (
        args.tailbon_root
        / "results/epoch_reservation_pilot/max_tokens_8192/bon_n_32"
        / "groups_per_dataset_08/max_num_seqs_512/run_01"
    )
    epoch_analysis = json.loads(
        (epoch_root / "epoch_reservation_analysis.json").read_text(encoding="utf-8")
    )
    epoch_gain = float(epoch_analysis["epoch_aggregates"]["bct_gain_vs_fcfs"]["mean"])
    epoch_active = float(
        epoch_analysis["epoch_aggregates"]["pressure_active_fraction"]["mean"]
    )
    planning_ms = statistics.fmean(
        mean_csv_field(
            epoch_root / f"repeat_{repeat:02d}/epoch_reservation.scheduler.csv",
            "boundary_policy_planning_ms",
        )
        for repeat in range(1, 4)
    )

    guard_roots = [
        args.tailblend_root
        / "benchmark_outputs/tail_blend_ttft_zero_output_debt_no_predictor_"
        "irp_eager_first_bon8_16_seed0",
        args.tailblend_root
        / "benchmark_outputs/tail_blend_ttft_zero_output_debt_no_predictor_"
        "tail_blend_first_bon8_16_seed0",
    ]
    guard_gains = prior_first_token_gains(guard_roots)
    mean_guard_gain = statistics.fmean(guard_gains) if guard_gains else 0.0

    gates = {
        "pressure_bracketed_by_offered_load": (
            offered_loads[0] <= 0.35
            and 0.45 <= offered_loads[1] <= 0.85
            and offered_loads[2] >= 1.0
        ),
        "epoch_actions_differ_from_fcfs": epoch_active > 0.05,
        "epoch_planning_overhead_below_1ms": planning_ms < 1.0,
        "epoch_prior_value_above_5pct": epoch_gain >= 0.05,
        "first_token_prior_value_above_5pct": mean_guard_gain >= 0.05,
    }
    analysis = {
        "decision": "submit" if all(gates.values()) else "do_not_submit",
        "gates": gates,
        "rates_requests_s": args.rates,
        "saturation_parent_rate_requests_s": saturation_parent_rate,
        "offered_load_ratios": offered_loads,
        "prior_epoch_bct_gain_vs_fcfs": epoch_gain,
        "prior_epoch_pressure_active_fraction": epoch_active,
        "prior_epoch_mean_planning_ms": planning_ms,
        "prior_first_token_goodput_gains": guard_gains,
        "prior_first_token_mean_goodput_gain": mean_guard_gain,
    }
    output = args.output
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(analysis, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(analysis, indent=2, sort_keys=True))
    if analysis["decision"] != "submit":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
