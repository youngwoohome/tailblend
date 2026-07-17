#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure the system value of exact remaining lengths without reordering."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

POLICIES = (
    "fcfs",
    "epoch_reservation",
    "epoch_oracle_gross",
    "epoch_oracle_net",
)


def gain(reference: float, value: float) -> float:
    return (reference - value) / reference if reference else 0.0


def mean(values: list[float]) -> float:
    return statistics.fmean(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-base", type=Path, required=True)
    parser.add_argument("--required-repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    repeats: list[dict[str, Any]] = []
    missing: dict[str, list[str]] = {}
    for repeat_dir in sorted(args.result_base.glob("repeat_*")):
        absent = [
            policy
            for policy in POLICIES
            if not (repeat_dir / f"{policy}.json").is_file()
        ]
        if absent:
            missing[repeat_dir.name] = absent
            continue
        results = {
            policy: json.loads(
                (repeat_dir / f"{policy}.json").read_text(encoding="utf-8")
            )
            for policy in POLICIES
        }
        if any(result.get("length_mismatches") for result in results.values()):
            raise RuntimeError(f"Replay length mismatch in {repeat_dir}")
        epoch_metrics = results["epoch_reservation"]["metrics"]
        row: dict[str, Any] = {"repeat": repeat_dir.name, "policies": {}}
        for policy, result in results.items():
            metrics = result["metrics"]
            telemetry = result["scheduler_telemetry"]
            row["policies"][policy] = {
                "bct_s": metrics["bct_s"],
                "mean_parent_completion_s": metrics["mean_parent_completion_s"],
                "p99_parent_completion_s": metrics["p99_parent_completion_s"],
                "throughput_tokens_s": metrics["throughput_tokens_s"],
                "bct_gain_vs_epoch": gain(epoch_metrics["bct_s"], metrics["bct_s"]),
                "parent_gain_vs_epoch": gain(
                    epoch_metrics["mean_parent_completion_s"],
                    metrics["mean_parent_completion_s"],
                ),
                "preemptions": telemetry.get("cumulative_preemptions", 0),
                "mean_planning_ms": telemetry.get(
                    "boundary_policy_mean_planning_ms", 0.0
                ),
                "predicted_completion_releases": telemetry.get(
                    "boundary_policy_predicted_completion_releases", 0
                ),
                "deferred_requests": telemetry.get(
                    "boundary_policy_deferred_requests", 0
                ),
            }
        repeats.append(row)

    if len(repeats) < args.required_repeats:
        raise RuntimeError(
            f"Need {args.required_repeats} complete repeats, found {len(repeats)}; "
            f"missing={missing}"
        )

    aggregates: dict[str, Any] = {}
    for policy in POLICIES:
        rows = [repeat["policies"][policy] for repeat in repeats]
        aggregates[policy] = {
            key: mean([float(row[key]) for row in rows]) for key in rows[0]
        }

    gross = aggregates["epoch_oracle_gross"]
    net = aggregates["epoch_oracle_net"]
    net_improves = max(net["bct_gain_vs_epoch"], net["parent_gain_vs_epoch"]) >= 0.03
    net_safe = (
        net["preemptions"] <= max(10.0, aggregates["epoch_reservation"]["preemptions"])
        and net["p99_parent_completion_s"]
        <= 1.05 * aggregates["epoch_reservation"]["p99_parent_completion_s"]
    )
    if net_improves and net_safe:
        decision = "build_conservative_release_predictor"
    elif max(gross["bct_gain_vs_epoch"], gross["parent_gain_vs_epoch"]) >= 0.02:
        decision = "predict_crossing_survival_only"
    else:
        decision = "do_not_make_length_prediction_the_main_method"

    analysis = {
        "decision": decision,
        "complete_repeats": len(repeats),
        "missing": missing,
        "aggregates": aggregates,
        "gate": {
            "oracle_net_improves_at_least_3pct": net_improves,
            "oracle_net_preserves_pressure_and_p99": net_safe,
        },
        "interpretation": {
            "gross": "Exact completion suppresses false crossing demand only.",
            "net": (
                "Exact completion adds release events while preserving FCFS prefixes."
            ),
        },
        "repeats": repeats,
    }
    output = args.output or args.result_base / "epoch_oracle_value_analysis.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
