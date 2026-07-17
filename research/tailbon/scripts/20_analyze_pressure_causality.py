#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explain dynamic-width gains using scheduler pressure telemetry."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

BINS = ((0.0, 0.75), (0.75, 0.90), (0.90, 0.95), (0.95, 0.99), (0.99, 1.01))


def load_rows(path: Path) -> list[dict[str, float]]:
    with path.open(newline="") as handle:
        return [
            {key: float(value or 0.0) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def summarize(rows: list[dict[str, float]]) -> dict[str, Any]:
    bins = []
    for lower, upper in BINS:
        selected = [row for row in rows if lower <= row["kv_cache_usage"] < upper]
        if not selected:
            continue
        bins.append(
            {
                "kv_lower": lower,
                "kv_upper": upper,
                "steps": len(selected),
                "step_fraction": len(selected) / len(rows),
                "mean_engine_step_ms": 1000.0
                * statistics.fmean(row["engine_step_s"] for row in selected),
                "mean_running": statistics.fmean(row["running"] for row in selected),
                "mean_admitted_decode_width": statistics.fmean(
                    row["admitted_decode_width"] for row in selected
                ),
                "allocation_failures": int(
                    sum(row["hybrid_decode_allocation_failures"] for row in selected)
                ),
                "preemptions": int(
                    sum(row["hybrid_step_preemptions"] for row in selected)
                ),
            }
        )
    saturated = [row for row in rows if row["kv_cache_usage"] >= 0.99]
    return {
        "steps": len(rows),
        "bins": bins,
        "saturated_steps": len(saturated),
        "saturated_step_fraction": len(saturated) / len(rows),
        "saturated_wall_time_s": sum(row["engine_step_s"] for row in saturated),
        "total_engine_time_s": sum(row["engine_step_s"] for row in rows),
        "total_allocation_failures": int(
            sum(row["hybrid_decode_allocation_failures"] for row in rows)
        ),
        "total_preemptions": int(sum(row["hybrid_step_preemptions"] for row in rows)),
    }


def relative_reduction(baseline: float, value: float) -> float:
    return (baseline - value) / baseline if baseline else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fcfs", type=Path, required=True)
    parser.add_argument("--dynamic", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    fcfs = summarize(load_rows(args.fcfs))
    dynamic = summarize(load_rows(args.dynamic))
    analysis = {
        "fcfs": fcfs,
        "dynamic": dynamic,
        "causal_signals": {
            "saturated_step_reduction": relative_reduction(
                fcfs["saturated_steps"], dynamic["saturated_steps"]
            ),
            "saturated_wall_time_reduction": relative_reduction(
                fcfs["saturated_wall_time_s"],
                dynamic["saturated_wall_time_s"],
            ),
            "allocation_failure_reduction": relative_reduction(
                fcfs["total_allocation_failures"],
                dynamic["total_allocation_failures"],
            ),
            "preemption_reduction": relative_reduction(
                fcfs["total_preemptions"], dynamic["total_preemptions"]
            ),
        },
    }
    output = args.output
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
