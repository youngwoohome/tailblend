#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Analyze paired dynamic-width validation across BoN sizes and repeats."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

POLICIES = ("fcfs", "step_090", "quadratic_075_085")


def load_result(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text())
    if result.get("length_mismatches"):
        raise RuntimeError(f"Replay length mismatch in {path}")
    return result


def improvement(baseline: float, value: float) -> float:
    return (baseline - value) / baseline


def mean_stdev(values: list[float]) -> dict[str, float]:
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
    args = parser.parse_args()

    summary: dict[str, Any] = {"by_bon_n": {}, "complete_pairs": 0}
    pooled: dict[str, dict[str, list[float]]] = {
        policy: {"bct": [], "parent": [], "throughput": []} for policy in POLICIES[1:]
    }

    for n_dir in sorted(args.result_base.glob("bon_n_*")):
        repeats = []
        for repeat_dir in sorted(n_dir.glob("repeat_*")):
            paths = {policy: repeat_dir / f"{policy}.json" for policy in POLICIES}
            if not all(path.exists() for path in paths.values()):
                continue
            results = {policy: load_result(path) for policy, path in paths.items()}
            fcfs = results["fcfs"]["metrics"]
            row: dict[str, Any] = {"repeat": repeat_dir.name, "policies": {}}
            for policy in POLICIES[1:]:
                metrics = results[policy]["metrics"]
                scheduler = results[policy]["scheduler_telemetry"]
                gains = {
                    "bct": improvement(fcfs["bct_s"], metrics["bct_s"]),
                    "parent": improvement(
                        fcfs["mean_parent_completion_s"],
                        metrics["mean_parent_completion_s"],
                    ),
                    "throughput": (
                        metrics["throughput_tokens_s"] / fcfs["throughput_tokens_s"]
                        - 1.0
                    ),
                }
                row["policies"][policy] = {
                    **gains,
                    "bct_s": metrics["bct_s"],
                    "mean_parent_completion_s": metrics["mean_parent_completion_s"],
                    "preemptions": scheduler.get("cumulative_preemptions", 0),
                    "wasted_output_tokens": scheduler.get(
                        "cumulative_preempted_output_tokens", 0
                    ),
                }
                for metric, value in gains.items():
                    pooled[policy][metric].append(value)
            repeats.append(row)
            summary["complete_pairs"] += 1

        if repeats:
            aggregates = {}
            for policy in POLICIES[1:]:
                aggregates[policy] = {
                    metric: mean_stdev(
                        [row["policies"][policy][metric] for row in repeats]
                    )
                    for metric in ("bct", "parent", "throughput")
                }
            summary["by_bon_n"][n_dir.name] = {
                "complete_repeats": len(repeats),
                "aggregates": aggregates,
                "repeats": repeats,
            }

    summary["pooled"] = {
        policy: {
            metric: mean_stdev(values)
            for metric, values in policy_metrics.items()
            if values
        }
        for policy, policy_metrics in pooled.items()
    }
    output = args.output or args.result_base / "validation_analysis.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
