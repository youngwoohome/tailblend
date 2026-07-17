#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bracket interactive load and derive unloaded TTFT/TPOT SLOs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def branch_values(path: Path, field: str) -> list[float]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [float(row[field]) for row in csv.DictReader(handle)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--ttft-multiplier", type=float, default=2.0)
    parser.add_argument("--tpot-multiplier", type=float, default=2.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    serial_json = args.result_root / "serial_fcfs.json"
    serial_branches = args.result_root / "serial_fcfs.branches.csv"
    if not serial_json.is_file() or not serial_branches.is_file():
        raise FileNotFoundError("serial FCFS calibration is incomplete")
    serial = json.loads(serial_json.read_text(encoding="utf-8"))
    if serial.get("length_mismatches"):
        raise RuntimeError("serial FCFS replay length mismatch")
    unloaded_p90_ttft = percentile(branch_values(serial_branches, "ttft_s"), 0.90)
    unloaded_p90_tpot = percentile(branch_values(serial_branches, "tpot_s"), 0.90)

    rates = []
    for path in sorted(args.result_root.glob("rate_*_fcfs.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("length_mismatches"):
            raise RuntimeError(f"Replay length mismatch in {path}")
        rate = float(result["config"]["arrival_rate_requests_s"])
        rates.append(
            {
                "label": path.stem.removesuffix("_fcfs"),
                "arrival_rate_requests_s": rate,
                "max_kv_cache_usage": result["scheduler_telemetry"].get(
                    "max_kv_cache_usage", 0.0
                ),
                "preemptions": result["scheduler_telemetry"].get(
                    "cumulative_preemptions", 0
                ),
                "bct_s": result["metrics"]["bct_s"],
                "arrival_span_s": result["metrics"]["arrival_span_s"],
            }
        )
    if len(rates) < 4:
        raise RuntimeError(f"Need four FCFS rate runs, found {len(rates)}")

    pressure_targets = (0.70, 0.85, 0.95)
    recommended = []
    for target in pressure_targets:
        closest = min(
            rates,
            key=lambda row: abs(float(row["max_kv_cache_usage"]) - target),
        )
        if closest["arrival_rate_requests_s"] not in recommended:
            recommended.append(closest["arrival_rate_requests_s"])
    pressure_bracketed = (
        min(float(row["max_kv_cache_usage"]) for row in rates) <= 0.80
        and max(float(row["max_kv_cache_usage"]) for row in rates) >= 0.95
    )
    decision = (
        "run_paired_open_loop"
        if pressure_bracketed and len(recommended) >= 3
        else "adjust_arrival_rates"
    )
    analysis = {
        "decision": decision,
        "pressure_bracketed": pressure_bracketed,
        "recommended_arrival_rates": recommended,
        "recommended_arrival_rates_env": " ".join(str(rate) for rate in recommended),
        "slo": {
            "unloaded_p90_branch_ttft_s": unloaded_p90_ttft,
            "unloaded_p90_branch_tpot_s": unloaded_p90_tpot,
            "ttft_multiplier": args.ttft_multiplier,
            "tpot_multiplier": args.tpot_multiplier,
            "ttft_slo_s": unloaded_p90_ttft * args.ttft_multiplier,
            "tpot_slo_s": unloaded_p90_tpot * args.tpot_multiplier,
        },
        "rates": rates,
    }
    output = args.output or args.result_root / "open_loop_calibration_analysis.json"
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
