#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select open-loop loads from measured steady-state FCFS KV pressure."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(path: Path, warmup_s: float, measurement_end_s: float) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("length_mismatches"):
        raise RuntimeError(f"Replay length mismatch in {path}")
    rows = []
    with path.with_suffix(".scheduler.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        for row in csv.DictReader(handle):
            elapsed = float(row["elapsed_s"])
            if warmup_s <= elapsed < measurement_end_s:
                rows.append(row)
    if not rows:
        raise RuntimeError(f"No steady-state telemetry rows in {path}")

    kv = [float(row["kv_cache_usage"]) for row in rows]
    waiting = [float(row["waiting"]) for row in rows]
    running = [float(row["running"]) for row in rows]
    elapsed = [float(row["elapsed_s"]) for row in rows]
    midpoint = len(rows) // 2
    waiting_growth = statistics.fmean(waiting[midpoint:]) - statistics.fmean(
        waiting[:midpoint]
    )
    return {
        "arrival_rate_requests_s": float(result["config"]["arrival_rate_requests_s"]),
        "arrival_parent_count": int(result["config"]["arrival_parent_count"]),
        "window_start_s": elapsed[0],
        "window_end_s": elapsed[-1],
        "samples": len(rows),
        "mean_kv": statistics.fmean(kv),
        "p95_kv": percentile(kv, 0.95),
        "max_kv": max(kv),
        "kv_ge_085_fraction": statistics.fmean(value >= 0.85 for value in kv),
        "kv_ge_090_fraction": statistics.fmean(value >= 0.90 for value in kv),
        "kv_ge_095_fraction": statistics.fmean(value >= 0.95 for value in kv),
        "mean_running": statistics.fmean(running),
        "max_running": max(running),
        "mean_waiting": statistics.fmean(waiting),
        "max_waiting": max(waiting),
        "waiting_growth_second_half": waiting_growth,
        "preemptions": int(
            result["scheduler_telemetry"].get("cumulative_preemptions", 0)
        ),
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = (
        "mean_kv",
        "p95_kv",
        "max_kv",
        "kv_ge_085_fraction",
        "kv_ge_090_fraction",
        "kv_ge_095_fraction",
        "mean_running",
        "max_running",
        "mean_waiting",
        "max_waiting",
        "waiting_growth_second_half",
        "preemptions",
    )
    return {
        field: {
            "mean": statistics.fmean(float(row[field]) for row in rows),
            "min": min(float(row[field]) for row in rows),
            "max": max(float(row[field]) for row in rows),
        }
        for field in fields
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--warmup-s", type=float, default=300.0)
    parser.add_argument("--measurement-end-s", type=float, default=1800.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0.0 <= args.warmup_s < args.measurement_end_s:
        raise ValueError("Require 0 <= warmup < measurement end")

    by_rate: dict[float, list[dict[str, Any]]] = defaultdict(list)
    missing = []
    for rate_dir in sorted(args.result_root.glob("rate_*")):
        for repeat in range(1, 4):
            path = rate_dir / f"repeat_{repeat:02d}/fcfs.json"
            if not path.is_file() or not path.with_suffix(".scheduler.csv").is_file():
                missing.append(str(path))
                continue
            row = summarize(path, args.warmup_s, args.measurement_end_s)
            by_rate[row["arrival_rate_requests_s"]].append(row)

    complete = (
        len(by_rate) >= 4
        and not missing
        and all(len(rows) == 3 for rows in by_rate.values())
    )
    rates = {
        f"{rate:.6f}": {"runs": rows, "aggregate": aggregate(rows)}
        for rate, rows in sorted(by_rate.items())
    }
    recommended = []
    if complete:
        targets = (0.60, 0.88, 0.98)
        for target in targets:
            rate = min(
                by_rate,
                key=lambda value: abs(
                    statistics.fmean(row["p95_kv"] for row in by_rate[value]) - target
                ),
            )
            if rate not in recommended:
                recommended.append(rate)

    p95_means = [
        statistics.fmean(row["p95_kv"] for row in rows)
        for _, rows in sorted(by_rate.items())
    ]
    has_low = bool(p95_means) and min(p95_means) <= 0.75
    has_saturation = bool(p95_means) and max(p95_means) >= 0.95
    has_knee = any(
        0.80 <= statistics.fmean(row["p95_kv"] for row in rows) <= 0.94
        and statistics.fmean(row["kv_ge_090_fraction"] for row in rows) >= 0.01
        for rows in by_rate.values()
    )
    gates = {
        "complete_three_seed_grid": complete,
        "low_pressure_point": has_low,
        "saturation_point": has_saturation,
        "measured_knee_point": has_knee,
        "three_distinct_recommended_rates": len(recommended) == 3,
    }
    analysis = {
        "decision": "ready_for_paired_run" if all(gates.values()) else "recalibrate",
        "gates": gates,
        "window": {
            "warmup_s": args.warmup_s,
            "measurement_end_s": args.measurement_end_s,
        },
        "recommended_arrival_rates": recommended,
        "missing": missing,
        "rates": rates,
    }
    output = args.output or args.result_root / "steady_pressure_analysis.json"
    output.write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
