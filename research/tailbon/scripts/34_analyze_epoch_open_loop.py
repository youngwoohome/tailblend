#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Evaluate interactive BoN policies with joint TTFT/TPOT token goodput."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

POLICIES = ("fcfs", "step_090", "epoch_reservation")


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(result_path: Path, ttft_slo: float, tpot_slo: float) -> dict[str, Any]:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("length_mismatches"):
        raise RuntimeError(f"Replay length mismatch in {result_path}")
    branch_path = result_path.with_suffix(".branches.csv")
    with branch_path.open(newline="", encoding="utf-8") as handle:
        branches = list(csv.DictReader(handle))
    if not branches:
        raise RuntimeError(f"No branch timings in {branch_path}")

    qualified: list[bool] = []
    qualified_tokens = 0
    ttfts: list[float] = []
    tpots: list[float] = []
    parent_qualified: dict[str, list[bool]] = defaultdict(list)
    for row in branches:
        ttft = float(row["ttft_s"])
        tpot = float(row["tpot_s"])
        meets = ttft <= ttft_slo and tpot <= tpot_slo
        ttfts.append(ttft)
        tpots.append(tpot)
        qualified.append(meets)
        parent_qualified[row["parent_request_id"]].append(meets)
        if meets:
            qualified_tokens += int(row["target_tokens"])

    duration = float(result["metrics"]["bct_s"])
    parent_attainment = statistics.fmean(
        float(all(values)) for values in parent_qualified.values()
    )
    telemetry = result["scheduler_telemetry"]
    return {
        "arrival_rate_requests_s": result["config"]["arrival_rate_requests_s"],
        "duration_s": duration,
        "branch_slo_attainment": statistics.fmean(map(float, qualified)),
        "parent_all_branches_slo_attainment": parent_attainment,
        "user_goodput_tokens_s": qualified_tokens / duration,
        "qualified_tokens": qualified_tokens,
        "p99_branch_ttft_s": percentile(ttfts, 0.99),
        "p99_branch_tpot_s": percentile(tpots, 0.99),
        "preemptions": telemetry.get("cumulative_preemptions", 0),
        "wasted_output_tokens": telemetry.get("cumulative_preempted_output_tokens", 0),
        "max_kv_cache_usage": telemetry.get("max_kv_cache_usage", 0.0),
        "pressure_active_fraction": telemetry.get("pressure_active_fraction", 0.0),
        "parent_order_sha256": result["parent_order_sha256"],
        "arrival_schedule_sha256": result["arrival_schedule_sha256"],
    }


def ratio(candidate: float, baseline: float) -> float:
    return candidate / baseline - 1.0 if baseline else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-base", type=Path, required=True)
    parser.add_argument("--calibration-analysis", type=Path, required=True)
    parser.add_argument("--attainment-target", type=float, default=0.90)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    calibration = json.loads(args.calibration_analysis.read_text(encoding="utf-8"))
    ttft_slo = float(calibration["slo"]["ttft_slo_s"])
    tpot_slo = float(calibration["slo"]["tpot_slo_s"])
    repeats: dict[str, Any] = {}
    missing: dict[str, list[str]] = {}
    for repeat_dir in sorted(args.result_base.glob("repeat_*")):
        load_dirs = sorted(repeat_dir.glob("load_*"))
        if not load_dirs:
            continue
        repeat_runs: dict[str, Any] = {}
        absent: list[str] = []
        for load_dir in load_dirs:
            paths = {policy: load_dir / f"{policy}.json" for policy in POLICIES}
            for policy, path in paths.items():
                if (
                    not path.is_file()
                    or not path.with_suffix(".branches.csv").is_file()
                ):
                    absent.append(str(path.relative_to(repeat_dir)))
            if absent:
                continue
            rows = {
                policy: summarize(path, ttft_slo, tpot_slo)
                for policy, path in paths.items()
            }
            hashes = {
                (row["parent_order_sha256"], row["arrival_schedule_sha256"])
                for row in rows.values()
            }
            if len(hashes) != 1:
                raise RuntimeError(f"Unpaired arrival schedule in {load_dir}")
            repeat_runs[load_dir.name] = rows
        if absent:
            missing[repeat_dir.name] = absent
            continue
        sustainable = {}
        for policy in POLICIES:
            feasible = [
                rows[policy]["user_goodput_tokens_s"]
                for rows in repeat_runs.values()
                if rows[policy]["branch_slo_attainment"] >= args.attainment_target
            ]
            sustainable[policy] = max(feasible, default=0.0)
        low_load = min(
            repeat_runs,
            key=lambda name: repeat_runs[name]["fcfs"]["arrival_rate_requests_s"],
        )
        repeats[repeat_dir.name] = {
            "runs": repeat_runs,
            "sustainable_user_goodput_tokens_s": sustainable,
            "epoch_gain_vs_fcfs": ratio(
                sustainable["epoch_reservation"], sustainable["fcfs"]
            ),
            "epoch_gain_vs_step": ratio(
                sustainable["epoch_reservation"], sustainable["step_090"]
            ),
            "low_load_epoch_goodput_regression": -ratio(
                repeat_runs[low_load]["epoch_reservation"]["user_goodput_tokens_s"],
                repeat_runs[low_load]["fcfs"]["user_goodput_tokens_s"],
            ),
        }

    if len(repeats) < 3:
        raise RuntimeError(f"Need three complete paired repeats; missing={missing}")
    epoch_fcfs_gains = [row["epoch_gain_vs_fcfs"] for row in repeats.values()]
    epoch_step_gains = [row["epoch_gain_vs_step"] for row in repeats.values()]
    low_regressions = [
        row["low_load_epoch_goodput_regression"] for row in repeats.values()
    ]
    activated = any(
        policies["epoch_reservation"]["pressure_active_fraction"] > 0.0
        for repeat in repeats.values()
        for policies in repeat["runs"].values()
    )
    passes = (
        activated
        and statistics.fmean(epoch_fcfs_gains) >= 0.10
        and min(epoch_fcfs_gains) > 0.0
        and statistics.fmean(epoch_step_gains) >= -0.05
        and statistics.fmean(low_regressions) <= 0.02
    )
    analysis = {
        "decision": "open_loop_method_supported" if passes else "open_loop_gate_failed",
        "slo": {
            "ttft_slo_s": ttft_slo,
            "tpot_slo_s": tpot_slo,
            "attainment_target": args.attainment_target,
        },
        "primary_metric": "user_goodput_tokens_s for branches meeting both SLOs",
        "policy_activated": activated,
        "aggregate": {
            "mean_epoch_gain_vs_fcfs": statistics.fmean(epoch_fcfs_gains),
            "min_epoch_gain_vs_fcfs": min(epoch_fcfs_gains),
            "mean_epoch_gain_vs_step": statistics.fmean(epoch_step_gains),
            "mean_low_load_epoch_goodput_regression": statistics.fmean(low_regressions),
        },
        "missing": missing,
        "repeats": repeats,
    }
    output = args.output or args.result_base / "epoch_open_loop_analysis.json"
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
