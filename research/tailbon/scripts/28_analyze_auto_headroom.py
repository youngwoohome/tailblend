#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize AutoHeadroom against FCFS and tuned Step-0.90."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

POLICIES = (
    "fcfs",
    "step_090",
    "auto_headroom_h16",
    "auto_headroom_h32",
    "auto_headroom_h64",
    "step_090_post",
)


def load_result(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def gain(reference: float, value: float) -> float:
    return (reference - value) / reference if reference else 0.0


def scalar_summary(result: dict[str, Any]) -> dict[str, Any]:
    metrics = result["metrics"]
    telemetry = result.get("scheduler_telemetry", {})
    gpu = result.get("gpu_telemetry", {})
    return {
        "bct_s": metrics["bct_s"],
        "mean_parent_completion_s": metrics["mean_parent_completion_s"],
        "p99_parent_completion_s": metrics["p99_parent_completion_s"],
        "throughput_tokens_s": metrics["throughput_tokens_s"],
        "request_throughput_s": metrics["request_throughput_s"],
        "steps": metrics["steps"],
        "mean_running_width": metrics["mean_running_width_time_weighted"],
        "preemptions": telemetry.get("cumulative_preemptions", 0),
        "preempted_output_tokens": telemetry.get(
            "cumulative_preempted_output_tokens", 0
        ),
        "kv_ge_99pct_steps": telemetry.get("kv_ge_99pct_steps", 0),
        "mean_gpu_util_pct": gpu.get("mean_gpu_util_pct"),
        "p95_gpu_util_pct": gpu.get("p95_gpu_util_pct"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    args = parser.parse_args()

    results = {
        policy: load_result(args.result_root / f"{policy}.json") for policy in POLICIES
    }
    summaries = {policy: scalar_summary(result) for policy, result in results.items()}

    fcfs = summaries["fcfs"]
    step_bct_mean = (
        summaries["step_090"]["bct_s"] + summaries["step_090_post"]["bct_s"]
    ) / 2.0
    step_parent_mean = (
        summaries["step_090"]["mean_parent_completion_s"]
        + summaries["step_090_post"]["mean_parent_completion_s"]
    ) / 2.0

    comparisons: dict[str, dict[str, Any]] = {}
    for policy, summary in summaries.items():
        per_dataset: dict[str, dict[str, float]] = {}
        for dataset, dataset_metrics in results[policy]["per_dataset"].items():
            step_dataset_mean = (
                results["step_090"]["per_dataset"][dataset]["mean_parent_completion_s"]
                + results["step_090_post"]["per_dataset"][dataset][
                    "mean_parent_completion_s"
                ]
            ) / 2.0
            per_dataset[dataset] = {
                "mean_parent_completion_s": dataset_metrics["mean_parent_completion_s"],
                "parent_gain_vs_step_mean": gain(
                    step_dataset_mean,
                    dataset_metrics["mean_parent_completion_s"],
                ),
            }

        comparisons[policy] = {
            **summary,
            "bct_gain_vs_fcfs": gain(fcfs["bct_s"], summary["bct_s"]),
            "bct_gain_vs_step_mean": gain(step_bct_mean, summary["bct_s"]),
            "parent_gain_vs_fcfs": gain(
                fcfs["mean_parent_completion_s"],
                summary["mean_parent_completion_s"],
            ),
            "parent_gain_vs_step_mean": gain(
                step_parent_mean,
                summary["mean_parent_completion_s"],
            ),
            "per_dataset": per_dataset,
        }

    auto_policies = [
        "auto_headroom_h16",
        "auto_headroom_h32",
        "auto_headroom_h64",
    ]
    best_auto = min(auto_policies, key=lambda policy: summaries[policy]["bct_s"])
    best_auto_summary = comparisons[best_auto]
    step_drift = (
        abs(summaries["step_090"]["bct_s"] - summaries["step_090_post"]["bct_s"])
        / step_bct_mean
    )

    if (
        best_auto_summary["bct_gain_vs_step_mean"] >= 0.03
        and best_auto_summary["parent_gain_vs_step_mean"] >= -0.01
    ):
        decision = "auto_headroom_beats_tuned_step"
    elif (
        best_auto_summary["bct_gain_vs_step_mean"] >= -0.03
        and best_auto_summary["parent_gain_vs_step_mean"] >= -0.03
    ):
        decision = "auto_headroom_matches_tuned_step_without_threshold"
    else:
        decision = "auto_headroom_not_ready"

    analysis = {
        "best_auto": best_auto,
        "decision": decision,
        "step_baseline": {
            "bct_mean_s": step_bct_mean,
            "parent_mean_s": step_parent_mean,
            "bct_drift_fraction": step_drift,
        },
        "comparisons": comparisons,
        "note": (
            "AutoHeadroom keeps FCFS ranking and changes only decode width. "
            "Its goal is to replace fixed KV-utilization thresholds with "
            "headroom and recomputation-debt feedback."
        ),
    }

    output_path = args.result_root / "auto_headroom_analysis.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(analysis, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
