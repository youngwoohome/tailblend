#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Analyze paired pressure control and first-token admission experiments."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

POLICIES = (
    "fcfs",
    "step_090",
    "first_token_fcfs",
    "epoch_reservation",
    "epoch_first_token",
)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def ratio(candidate: float, baseline: float) -> float:
    return candidate / baseline - 1.0 if baseline else 0.0


def summarize(path: Path, ttft_slo: float, tpot_slo: float) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("length_mismatches"):
        raise RuntimeError(f"Replay length mismatch in {path}")
    with path.with_suffix(".branches.csv").open(newline="", encoding="utf-8") as handle:
        branches = list(csv.DictReader(handle))
    if not branches:
        raise RuntimeError(f"No branch timing rows for {path}")

    by_parent: dict[str, list[dict[str, str]]] = defaultdict(list)
    branch_qualified_tokens = 0
    branch_qualified = []
    ttfts = []
    tpots = []
    for branch in branches:
        ttft = float(branch["ttft_s"])
        tpot = float(branch["tpot_s"])
        qualifies = ttft <= ttft_slo and tpot <= tpot_slo
        branch_qualified.append(qualifies)
        ttfts.append(ttft)
        tpots.append(tpot)
        if qualifies:
            branch_qualified_tokens += int(branch["target_tokens"])
        by_parent[branch["parent_request_id"]].append(branch)

    parent_qualified = []
    parent_qualified_tokens = 0
    parent_first_ttfts = []
    parent_p99_tpots = []
    for parent_branches in by_parent.values():
        first_ttft = min(float(row["ttft_s"]) for row in parent_branches)
        p99_tpot = percentile([float(row["tpot_s"]) for row in parent_branches], 0.99)
        qualifies = first_ttft <= ttft_slo and p99_tpot <= tpot_slo
        parent_qualified.append(qualifies)
        parent_first_ttfts.append(first_ttft)
        parent_p99_tpots.append(p99_tpot)
        if qualifies:
            parent_qualified_tokens += sum(
                int(row["target_tokens"]) for row in parent_branches
            )

    duration = float(result["metrics"]["bct_s"])
    telemetry = result["scheduler_telemetry"]
    return {
        "arrival_rate_requests_s": result["config"]["arrival_rate_requests_s"],
        "duration_s": duration,
        "parent_slo_attainment": statistics.fmean(map(float, parent_qualified)),
        "user_goodput_tokens_s": parent_qualified_tokens / duration,
        "parent_qualified_tokens": parent_qualified_tokens,
        "branch_slo_attainment": statistics.fmean(map(float, branch_qualified)),
        "branch_goodput_tokens_s": branch_qualified_tokens / duration,
        "p99_parent_first_ttft_s": percentile(parent_first_ttfts, 0.99),
        "p99_parent_p99_tpot_s": percentile(parent_p99_tpots, 0.99),
        "p99_branch_ttft_s": percentile(ttfts, 0.99),
        "p99_branch_tpot_s": percentile(tpots, 0.99),
        "preemptions": telemetry.get("cumulative_preemptions", 0),
        "wasted_output_tokens": telemetry.get("cumulative_preempted_output_tokens", 0),
        "max_kv_cache_usage": telemetry.get("max_kv_cache_usage", 0.0),
        "pressure_active_fraction": telemetry.get("pressure_active_fraction", 0.0),
        "planning_ms": telemetry.get("boundary_policy_mean_planning_ms", 0.0),
        "parent_order_sha256": result["parent_order_sha256"],
        "arrival_schedule_sha256": result["arrival_schedule_sha256"],
    }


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
        repeat_runs: dict[str, Any] = {}
        absent = []
        for load_dir in sorted(repeat_dir.glob("load_*")):
            paths = {policy: load_dir / f"{policy}.json" for policy in POLICIES}
            for path in paths.values():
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
                raise RuntimeError(f"Unpaired workload in {load_dir}")
            repeat_runs[load_dir.name] = rows
        if absent:
            missing[repeat_dir.name] = absent
            continue
        if len(repeat_runs) != 3:
            continue

        sustainable = {}
        for policy in POLICIES:
            feasible = [
                rows[policy]["user_goodput_tokens_s"]
                for rows in repeat_runs.values()
                if rows[policy]["parent_slo_attainment"] >= args.attainment_target
            ]
            sustainable[policy] = max(feasible, default=0.0)
        low_load = min(
            repeat_runs,
            key=lambda name: repeat_runs[name]["fcfs"]["arrival_rate_requests_s"],
        )
        repeats[repeat_dir.name] = {
            "runs": repeat_runs,
            "sustainable_user_goodput_tokens_s": sustainable,
            "epoch_first_token_gain_vs_fcfs": ratio(
                sustainable["epoch_first_token"], sustainable["fcfs"]
            ),
            "epoch_first_token_gain_vs_step": ratio(
                sustainable["epoch_first_token"], sustainable["step_090"]
            ),
            "epoch_first_token_gain_vs_epoch": ratio(
                sustainable["epoch_first_token"],
                sustainable["epoch_reservation"],
            ),
            "low_load_regression_vs_fcfs": -ratio(
                repeat_runs[low_load]["epoch_first_token"]["user_goodput_tokens_s"],
                repeat_runs[low_load]["fcfs"]["user_goodput_tokens_s"],
            ),
        }

    if len(repeats) < 3:
        raise RuntimeError(f"Need three complete repeats; missing={missing}")
    gain_fcfs = [row["epoch_first_token_gain_vs_fcfs"] for row in repeats.values()]
    gain_step = [row["epoch_first_token_gain_vs_step"] for row in repeats.values()]
    gain_epoch = [row["epoch_first_token_gain_vs_epoch"] for row in repeats.values()]
    low_regression = [row["low_load_regression_vs_fcfs"] for row in repeats.values()]
    activated = any(
        policies["epoch_first_token"]["pressure_active_fraction"] > 0.0
        for repeat in repeats.values()
        for policies in repeat["runs"].values()
    )
    passes = (
        activated
        and statistics.fmean(gain_fcfs) >= 0.10
        and min(gain_fcfs) > 0.0
        and statistics.fmean(gain_step) >= 0.0
        and statistics.fmean(gain_epoch) >= 0.05
        and statistics.fmean(low_regression) <= 0.02
    )
    analysis = {
        "decision": "open_loop_method_supported" if passes else "open_loop_gate_failed",
        "primary_metric": (
            "tokens/s from BoN parents whose first-branch TTFT and p99 branch "
            "TPOT both meet their SLOs"
        ),
        "slo": {
            "ttft_slo_s": ttft_slo,
            "tpot_slo_s": tpot_slo,
            "attainment_target": args.attainment_target,
        },
        "policy_activated": activated,
        "aggregate": {
            "mean_gain_vs_fcfs": statistics.fmean(gain_fcfs),
            "min_gain_vs_fcfs": min(gain_fcfs),
            "mean_gain_vs_step_090": statistics.fmean(gain_step),
            "mean_gain_vs_epoch_only": statistics.fmean(gain_epoch),
            "mean_low_load_regression": statistics.fmean(low_regression),
        },
        "missing": missing,
        "repeats": repeats,
    }
    output = args.output or args.result_base / "epoch_first_token_analysis.json"
    output.write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
