#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay saved BoN output shapes through vLLM's real n-way fan-out path."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tailbon.online import (  # noqa: E402
    balanced_seeded_order,
    poisson_arrival_offsets,
    poisson_arrival_offsets_for_duration,
)
from tailbon.trace import load_trace_root  # noqa: E402


@dataclass(frozen=True)
class ReplayParent:
    request_id: str
    parent_request_id: str
    dataset: str
    group_id: str
    prompt: str
    target_tokens: tuple[int, ...]
    seed: int | None
    branch_index: int | None
    branch_count: int
    branch_arrival_offset_s: float


class GpuSampler:
    fields = (
        "timestamp",
        "index",
        "name",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.total",
        "power.draw",
        "temperature.gpu",
        "clocks.sm",
    )

    def __init__(self, interval_s: float = 1.0) -> None:
        self.interval_s = interval_s
        self.samples: list[dict[str, str]] = []
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    def _run(self) -> None:
        query = ",".join(self.fields)
        while not self._stop.is_set():
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--id=0",
                        f"--query-gpu={query}",
                        "--format=csv,noheader,nounits",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                values = next(csv.reader([result.stdout.strip()]))
                if len(values) != len(self.fields):
                    raise ValueError(f"Unexpected nvidia-smi row: {result.stdout!r}")
                sample = {
                    field: value.strip() for field, value in zip(self.fields, values)
                }
                sample["elapsed_s"] = str(time.perf_counter())
                self.samples.append(sample)
            except Exception as error:
                self.error = f"{type(error).__name__}: {error}"
                return
            self._stop.wait(self.interval_s)

    def write_csv(self, path: Path, batch_start: float) -> None:
        fieldnames = ("elapsed_s",) + self.fields
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for sample in self.samples:
                row = dict(sample)
                row["elapsed_s"] = str(float(row["elapsed_s"]) - batch_start)
                writer.writerow(row)

    def summary(self) -> dict[str, Any]:
        def values(field: str) -> list[float]:
            parsed: list[float] = []
            for sample in self.samples:
                with contextlib.suppress(KeyError, ValueError):
                    parsed.append(float(sample[field]))
            return parsed

        summary: dict[str, Any] = {
            "samples": len(self.samples),
            "interval_s": self.interval_s,
            "error": self.error,
        }
        for field, label in (
            ("utilization.gpu", "gpu_util_pct"),
            ("utilization.memory", "memory_util_pct"),
            ("memory.used", "memory_used_mib"),
            ("power.draw", "power_w"),
            ("temperature.gpu", "temperature_c"),
            ("clocks.sm", "sm_clock_mhz"),
        ):
            field_values = values(field)
            if field_values:
                summary[f"mean_{label}"] = statistics.fmean(field_values)
                summary[f"p95_{label}"] = percentile(field_values, 0.95)
                summary[f"max_{label}"] = max(field_values)
        return summary


class SchedulerTelemetry:
    def __init__(self) -> None:
        self.batch_start = 0.0
        self.rows: list[dict[str, float | int]] = []
        self.prefix_requests = 0
        self.prefix_queries = 0
        self.prefix_hits = 0
        self.prefix_preempted_requests = 0
        self.eviction_events = 0

    def observe(self, stats: Any) -> None:
        if stats is None:
            return
        prefix = stats.prefix_cache_stats
        self.prefix_requests += prefix.requests
        self.prefix_queries += prefix.queries
        self.prefix_hits += prefix.hits
        self.prefix_preempted_requests += prefix.preempted_requests
        self.eviction_events += len(stats.kv_cache_eviction_events)
        self.rows.append(
            {
                "elapsed_s": time.perf_counter() - self.batch_start,
                "running": stats.num_running_reqs,
                "waiting": stats.num_waiting_reqs,
                "skipped_waiting": stats.num_skipped_waiting_reqs,
                "kv_cache_usage": stats.kv_cache_usage,
                "active_target": getattr(stats, "tail_blend_active_target", 0),
                "admitted_decode_width": getattr(
                    stats, "tail_blend_admitted_decode_width", 0
                ),
                "pressure_active": int(
                    getattr(stats, "tail_blend_pressure_active", False)
                ),
                "regime_tail_safe_admissions": getattr(
                    stats, "regime_tail_safe_admissions", 0
                ),
                "regime_tail_admissions": getattr(stats, "regime_tail_admissions", 0),
                "regime_tail_safe_fcfs_admissions": getattr(
                    stats, "regime_tail_safe_fcfs_admissions", 0
                ),
                "regime_tail_pressure_fcfs_admissions": getattr(
                    stats, "regime_tail_pressure_fcfs_admissions", 0
                ),
                "regime_tail_target_tokens": getattr(
                    stats, "regime_tail_target_tokens", 0
                ),
                "regime_tail_fcfs_target_tokens": getattr(
                    stats, "regime_tail_fcfs_target_tokens", 0
                ),
                "hybrid_cache_block_size": getattr(stats, "hybrid_cache_block_size", 0),
                "hybrid_boundary_candidates_before_admission": getattr(
                    stats, "hybrid_boundary_candidates_before_admission", 0
                ),
                "hybrid_boundary_candidate_parents_before_admission": getattr(
                    stats,
                    "hybrid_boundary_candidate_parents_before_admission",
                    0,
                ),
                "hybrid_boundary_max_parent_width_before_admission": getattr(
                    stats,
                    "hybrid_boundary_max_parent_width_before_admission",
                    0,
                ),
                "hybrid_boundary_attempted": getattr(
                    stats, "hybrid_boundary_attempted", 0
                ),
                "hybrid_boundary_scheduled": getattr(
                    stats, "hybrid_boundary_scheduled", 0
                ),
                "hybrid_boundary_parents": getattr(stats, "hybrid_boundary_parents", 0),
                "hybrid_boundary_max_parent_width": getattr(
                    stats, "hybrid_boundary_max_parent_width", 0
                ),
                "hybrid_decode_allocation_failures": getattr(
                    stats, "hybrid_decode_allocation_failures", 0
                ),
                "hybrid_boundary_allocation_failures": getattr(
                    stats, "hybrid_boundary_allocation_failures", 0
                ),
                "hybrid_boundary_new_cache_blocks": getattr(
                    stats, "hybrid_boundary_new_cache_blocks", 0
                ),
                "hybrid_boundary_new_full_attention_blocks": getattr(
                    stats, "hybrid_boundary_new_full_attention_blocks", 0
                ),
                "hybrid_boundary_new_mamba_blocks": getattr(
                    stats, "hybrid_boundary_new_mamba_blocks", 0
                ),
                "hybrid_decode_new_cache_blocks": getattr(
                    stats, "hybrid_decode_new_cache_blocks", 0
                ),
                "hybrid_decode_new_full_attention_blocks": getattr(
                    stats, "hybrid_decode_new_full_attention_blocks", 0
                ),
                "hybrid_decode_new_mamba_blocks": getattr(
                    stats, "hybrid_decode_new_mamba_blocks", 0
                ),
                "hybrid_decode_scheduled": getattr(stats, "hybrid_decode_scheduled", 0),
                "hybrid_decode_context_mean": getattr(
                    stats, "hybrid_decode_context_mean", 0.0
                ),
                "hybrid_decode_context_p50": getattr(
                    stats, "hybrid_decode_context_p50", 0.0
                ),
                "hybrid_decode_context_p90": getattr(
                    stats, "hybrid_decode_context_p90", 0.0
                ),
                "hybrid_decode_context_max": getattr(
                    stats, "hybrid_decode_context_max", 0
                ),
                "hybrid_decode_remaining_sum": getattr(
                    stats, "hybrid_decode_remaining_sum", 0
                ),
                "hybrid_decode_remaining_max": getattr(
                    stats, "hybrid_decode_remaining_max", 0
                ),
                "hybrid_step_preemptions": getattr(stats, "hybrid_step_preemptions", 0),
                "hybrid_free_blocks_before": getattr(
                    stats, "hybrid_free_blocks_before", 0
                ),
                "hybrid_free_blocks_after": getattr(
                    stats, "hybrid_free_blocks_after", 0
                ),
                "boundary_policy_candidate_crossings": getattr(
                    stats, "boundary_policy_candidate_crossings", 0
                ),
                "boundary_policy_admitted_crossings": getattr(
                    stats, "boundary_policy_admitted_crossings", 0
                ),
                "boundary_policy_deferred_crossings": getattr(
                    stats, "boundary_policy_deferred_crossings", 0
                ),
                "boundary_policy_nonboundary_candidates": getattr(
                    stats, "boundary_policy_nonboundary_candidates", 0
                ),
                "boundary_policy_predicted_demand_blocks": getattr(
                    stats, "boundary_policy_predicted_demand_blocks", 0
                ),
                "boundary_policy_available_blocks": getattr(
                    stats, "boundary_policy_available_blocks", 0
                ),
                "boundary_policy_blocks_per_crossing": getattr(
                    stats, "boundary_policy_blocks_per_crossing", 0
                ),
                "boundary_policy_forced_progress": int(
                    getattr(stats, "boundary_policy_forced_progress", False)
                ),
                "boundary_policy_horizon_tokens": getattr(
                    stats, "boundary_policy_horizon_tokens", 0
                ),
                "boundary_policy_selected_requests": getattr(
                    stats, "boundary_policy_selected_requests", 0
                ),
                "boundary_policy_deferred_requests": getattr(
                    stats, "boundary_policy_deferred_requests", 0
                ),
                "boundary_policy_predicted_peak_blocks": getattr(
                    stats, "boundary_policy_predicted_peak_blocks", 0
                ),
                "boundary_policy_predicted_completion_releases": getattr(
                    stats, "boundary_policy_predicted_completion_releases", 0
                ),
                "boundary_policy_predicted_safe_release_blocks": getattr(
                    stats, "boundary_policy_predicted_safe_release_blocks", 0
                ),
                "boundary_policy_oracle_ranking": int(
                    getattr(stats, "boundary_policy_oracle_ranking", False)
                ),
                "boundary_policy_planning_ms": getattr(
                    stats, "boundary_policy_planning_ms", 0.0
                ),
                "engine_step_s": 0.0,
                "prefix_requests": prefix.requests,
                "prefix_queries": prefix.queries,
                "prefix_hits": prefix.hits,
            }
        )

    def write_csv(self, path: Path) -> None:
        if not self.rows:
            return
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(self.rows)

    def summary(self, scheduler: Any) -> dict[str, Any]:
        running = [float(row["running"]) for row in self.rows]
        waiting = [float(row["waiting"]) for row in self.rows]
        kv_usage = [float(row["kv_cache_usage"]) for row in self.rows]
        active_targets = [float(row["active_target"]) for row in self.rows]
        admitted_widths = [float(row["admitted_decode_width"]) for row in self.rows]
        pressure_steps = [float(row["pressure_active"]) for row in self.rows]
        boundary_rows = [
            row for row in self.rows if int(row["hybrid_boundary_attempted"]) > 0
        ]
        nonboundary_rows = [
            row for row in self.rows if int(row["hybrid_boundary_attempted"]) == 0
        ]
        step_preemptions = [int(row["hybrid_step_preemptions"]) for row in self.rows]
        boundary_preemptions = sum(
            int(row["hybrid_step_preemptions"]) for row in boundary_rows
        )
        total_step_preemptions = sum(step_preemptions)
        engine_step_s = [float(row["engine_step_s"]) for row in self.rows]
        boundary_step_s = [float(row["engine_step_s"]) for row in boundary_rows]
        nonboundary_step_s = [float(row["engine_step_s"]) for row in nonboundary_rows]
        policy_defer_rows = [
            row
            for row in self.rows
            if int(row["boundary_policy_deferred_crossings"]) > 0
        ]
        no_boundary_candidate_rows = [
            row
            for row in self.rows
            if int(row["hybrid_boundary_candidates_before_admission"]) == 0
        ]
        return {
            "samples": len(self.rows),
            "active_selection_step_counts": (
                scheduler.tail_blend_controller.adaptive_choice_counts
                if scheduler is not None
                else {}
            ),
            "mean_running": statistics.fmean(running) if running else 0.0,
            "max_running": max(running, default=0.0),
            "mean_waiting": statistics.fmean(waiting) if waiting else 0.0,
            "max_waiting": max(waiting, default=0.0),
            "mean_kv_cache_usage": statistics.fmean(kv_usage) if kv_usage else 0.0,
            "max_kv_cache_usage": max(kv_usage, default=0.0),
            "mean_active_target": (
                statistics.fmean(active_targets) if active_targets else 0.0
            ),
            "mean_admitted_decode_width": (
                statistics.fmean(admitted_widths) if admitted_widths else 0.0
            ),
            "max_admitted_decode_width": max(admitted_widths, default=0.0),
            "pressure_active_fraction": (
                statistics.fmean(pressure_steps) if pressure_steps else 0.0
            ),
            "pressure_active_steps": sum(pressure_steps),
            "hybrid_cache_block_size": max(
                (int(row["hybrid_cache_block_size"]) for row in self.rows),
                default=0,
            ),
            "hybrid_boundary_steps": len(boundary_rows),
            "hybrid_boundary_candidate_steps_before_admission": sum(
                int(row["hybrid_boundary_candidates_before_admission"]) > 0
                for row in self.rows
            ),
            "hybrid_boundary_candidates_before_admission": sum(
                int(row["hybrid_boundary_candidates_before_admission"])
                for row in self.rows
            ),
            "hybrid_max_parent_boundary_width_before_admission": max(
                (
                    int(row["hybrid_boundary_max_parent_width_before_admission"])
                    for row in self.rows
                ),
                default=0,
            ),
            "hybrid_boundary_step_fraction": len(boundary_rows)
            / max(1, len(self.rows)),
            "hybrid_boundary_attempted": sum(
                int(row["hybrid_boundary_attempted"]) for row in self.rows
            ),
            "hybrid_boundary_scheduled": sum(
                int(row["hybrid_boundary_scheduled"]) for row in self.rows
            ),
            "hybrid_decode_allocation_failures": sum(
                int(row["hybrid_decode_allocation_failures"]) for row in self.rows
            ),
            "hybrid_boundary_allocation_failures": sum(
                int(row["hybrid_boundary_allocation_failures"]) for row in self.rows
            ),
            "hybrid_boundary_new_cache_blocks": sum(
                int(row["hybrid_boundary_new_cache_blocks"]) for row in self.rows
            ),
            "hybrid_boundary_new_full_attention_blocks": sum(
                int(row["hybrid_boundary_new_full_attention_blocks"])
                for row in self.rows
            ),
            "hybrid_boundary_new_mamba_blocks": sum(
                int(row["hybrid_boundary_new_mamba_blocks"]) for row in self.rows
            ),
            "hybrid_decode_new_cache_blocks": sum(
                int(row["hybrid_decode_new_cache_blocks"]) for row in self.rows
            ),
            "hybrid_decode_new_full_attention_blocks": sum(
                int(row["hybrid_decode_new_full_attention_blocks"]) for row in self.rows
            ),
            "hybrid_decode_new_mamba_blocks": sum(
                int(row["hybrid_decode_new_mamba_blocks"]) for row in self.rows
            ),
            "hybrid_mean_decode_scheduled": statistics.fmean(
                int(row["hybrid_decode_scheduled"]) for row in self.rows
            )
            if self.rows
            else 0.0,
            "hybrid_p95_decode_scheduled": percentile(
                [int(row["hybrid_decode_scheduled"]) for row in self.rows],
                0.95,
            ),
            "hybrid_max_parent_boundary_width": max(
                (int(row["hybrid_boundary_max_parent_width"]) for row in self.rows),
                default=0,
            ),
            "hybrid_max_boundary_width": max(
                (int(row["hybrid_boundary_attempted"]) for row in self.rows),
                default=0,
            ),
            "hybrid_step_preemptions": total_step_preemptions,
            "hybrid_preemptions_on_boundary_steps": boundary_preemptions,
            "hybrid_boundary_preemption_fraction": boundary_preemptions
            / max(1, total_step_preemptions),
            "hybrid_boundary_allocation_failure_fraction": sum(
                int(row["hybrid_boundary_allocation_failures"]) for row in self.rows
            )
            / max(
                1,
                sum(int(row["hybrid_decode_allocation_failures"]) for row in self.rows),
            ),
            "hybrid_pressure_on_nonboundary_steps": sum(
                int(row["pressure_active"]) for row in nonboundary_rows
            ),
            "hybrid_pressure_on_nonboundary_fraction": sum(
                int(row["pressure_active"]) for row in nonboundary_rows
            )
            / max(1, len(nonboundary_rows)),
            "hybrid_pressure_without_boundary_candidate_steps": sum(
                int(row["pressure_active"]) for row in no_boundary_candidate_rows
            ),
            "hybrid_pressure_without_boundary_candidate_fraction": sum(
                int(row["pressure_active"]) for row in no_boundary_candidate_rows
            )
            / max(1, len(no_boundary_candidate_rows)),
            "hybrid_min_free_blocks_before": min(
                (int(row["hybrid_free_blocks_before"]) for row in self.rows),
                default=0,
            ),
            "hybrid_min_free_blocks_after": min(
                (int(row["hybrid_free_blocks_after"]) for row in self.rows),
                default=0,
            ),
            "boundary_policy_defer_steps": len(policy_defer_rows),
            "boundary_policy_defer_step_fraction": len(policy_defer_rows)
            / max(1, len(self.rows)),
            "boundary_policy_candidate_crossings": sum(
                int(row["boundary_policy_candidate_crossings"]) for row in self.rows
            ),
            "boundary_policy_admitted_crossings": sum(
                int(row["boundary_policy_admitted_crossings"]) for row in self.rows
            ),
            "boundary_policy_deferred_crossings": sum(
                int(row["boundary_policy_deferred_crossings"]) for row in self.rows
            ),
            "boundary_policy_forced_progress_steps": sum(
                int(row["boundary_policy_forced_progress"]) for row in self.rows
            ),
            "boundary_policy_horizon_tokens": max(
                (int(row["boundary_policy_horizon_tokens"]) for row in self.rows),
                default=0,
            ),
            "boundary_policy_mean_selected_requests": statistics.fmean(
                int(row["boundary_policy_selected_requests"]) for row in self.rows
            )
            if self.rows
            else 0.0,
            "boundary_policy_mean_deferred_requests": statistics.fmean(
                int(row["boundary_policy_deferred_requests"]) for row in self.rows
            )
            if self.rows
            else 0.0,
            "boundary_policy_max_predicted_peak_blocks": max(
                (
                    int(row["boundary_policy_predicted_peak_blocks"])
                    for row in self.rows
                ),
                default=0,
            ),
            "boundary_policy_predicted_completion_releases": sum(
                int(row["boundary_policy_predicted_completion_releases"])
                for row in self.rows
            ),
            "boundary_policy_predicted_safe_release_blocks": sum(
                int(row["boundary_policy_predicted_safe_release_blocks"])
                for row in self.rows
            ),
            "boundary_policy_oracle_ranking": any(
                int(row["boundary_policy_oracle_ranking"]) for row in self.rows
            ),
            "boundary_policy_mean_planning_ms": statistics.fmean(
                float(row["boundary_policy_planning_ms"]) for row in self.rows
            )
            if self.rows
            else 0.0,
            "boundary_policy_p95_planning_ms": percentile(
                [float(row["boundary_policy_planning_ms"]) for row in self.rows],
                0.95,
            ),
            "boundary_policy_max_predicted_demand_blocks": max(
                (
                    int(row["boundary_policy_predicted_demand_blocks"])
                    for row in self.rows
                ),
                default=0,
            ),
            "boundary_policy_min_available_blocks": min(
                (
                    int(row["boundary_policy_available_blocks"])
                    for row in policy_defer_rows
                ),
                default=0,
            ),
            "mean_engine_step_ms": (
                statistics.fmean(engine_step_s) * 1000 if engine_step_s else 0.0
            ),
            "p95_engine_step_ms": percentile(engine_step_s, 0.95) * 1000,
            "mean_boundary_step_ms": (
                statistics.fmean(boundary_step_s) * 1000 if boundary_step_s else 0.0
            ),
            "mean_nonboundary_step_ms": (
                statistics.fmean(nonboundary_step_s) * 1000
                if nonboundary_step_s
                else 0.0
            ),
            "prefix_cache_requests": self.prefix_requests,
            "prefix_cache_query_tokens": self.prefix_queries,
            "prefix_cache_hit_tokens": self.prefix_hits,
            "prefix_cache_hit_rate": self.prefix_hits / max(1, self.prefix_queries),
            "prefix_preempted_requests": self.prefix_preempted_requests,
            "kv_cache_eviction_events": self.eviction_events,
            "cumulative_preemptions": getattr(
                scheduler, "num_cumulative_preemptions", 0
            ),
            "cumulative_preempted_computed_tokens": getattr(
                scheduler, "num_cumulative_preempted_computed_tokens", 0
            ),
            "cumulative_preempted_output_tokens": getattr(
                scheduler, "num_cumulative_preempted_output_tokens", 0
            ),
            "regime_tail_safe_admissions": max(
                (int(row["regime_tail_safe_admissions"]) for row in self.rows),
                default=0,
            ),
            "regime_tail_admissions": max(
                (int(row["regime_tail_admissions"]) for row in self.rows),
                default=0,
            ),
            "regime_tail_safe_fcfs_admissions": max(
                (int(row["regime_tail_safe_fcfs_admissions"]) for row in self.rows),
                default=0,
            ),
            "regime_tail_pressure_fcfs_admissions": max(
                (int(row["regime_tail_pressure_fcfs_admissions"]) for row in self.rows),
                default=0,
            ),
            "regime_tail_target_tokens": max(
                (int(row["regime_tail_target_tokens"]) for row in self.rows),
                default=0,
            ),
            "regime_tail_fcfs_target_tokens": max(
                (int(row["regime_tail_fcfs_target_tokens"]) for row in self.rows),
                default=0,
            ),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--prompt-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=[
            "fcfs",
            "oracle_lpt",
            "warmup_locality",
            "adaptive_width_fcfs",
            "epoch_reservation_fcfs",
            "release_aware_epoch_fcfs",
            "epoch_oracle_gross_fcfs",
            "epoch_oracle_net_fcfs",
            "auto_headroom_fcfs",
            "slack_headroom_fcfs",
            "cost_aware_oracle",
            "oracle_mpc",
            "oracle_event_mpc",
            "boundary_aware_fcfs",
            "boundary_sibling_survival",
            "predictive_fcfs",
            "predictive_oracle_release",
            "adaptive_tail",
            "adaptive_oracle_lpt",
            "step_oracle_lpt",
            "step_oracle_spt",
            "step_oracle_release",
            "step_boundary_safe",
            "regime_oracle_q125",
            "regime_oracle_q250",
            "regime_oracle_q500",
        ],
        required=True,
    )
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-groups-per-dataset", type=int)
    parser.add_argument("--group-offset-per-dataset", type=int, default=0)
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--active-target", type=int, default=256)
    parser.add_argument("--min-active-target", type=int, default=64)
    parser.add_argument("--warmup-tokens", type=int, default=512)
    parser.add_argument("--probe-fraction", type=float, default=0.25)
    parser.add_argument("--kv-high-watermark", type=float, default=0.85)
    parser.add_argument("--kv-critical-watermark", type=float, default=0.95)
    parser.add_argument(
        "--width-curve",
        choices=("linear", "quadratic", "step"),
        default="linear",
    )
    parser.add_argument(
        "--width-trigger",
        choices=("utilization", "burst", "headroom"),
        default="utilization",
    )
    parser.add_argument("--burst-horizon-tokens", type=int, default=32)
    parser.add_argument("--release-quota", type=float, default=0.25)
    parser.add_argument("--mpc-profile", type=Path)
    parser.add_argument("--mpc-horizon-tokens", type=int, default=32)
    parser.add_argument("--mpc-replan-interval", type=int, default=8)
    parser.add_argument("--mpc-uncertainty-multiplier", type=float, default=1.0)
    parser.add_argument(
        "--arrival-mode",
        choices=("batch", "serial", "poisson"),
        default="batch",
    )
    parser.add_argument("--arrival-rate", type=float)
    parser.add_argument(
        "--arrival-duration-s",
        type=float,
        help=(
            "Generate Poisson arrivals for this fixed duration. This replaces "
            "--arrival-repetitions and is intended for steady-state runs."
        ),
    )
    parser.add_argument("--arrival-seed", type=int, default=0)
    parser.add_argument("--parent-order-seed", type=int, default=0)
    parser.add_argument(
        "--arrival-repetitions",
        type=int,
        default=1,
        help="Repeat the logical parent set with unique IDs for steady-state arrivals.",
    )
    parser.add_argument(
        "--branch-layout",
        choices=("grouped", "branch_aligned", "branch_staggered", "branch_random"),
        default="grouped",
        help=(
            "Replay each BoN parent as one n-way request, or explode children into "
            "N=1 requests to ablate sibling phase alignment."
        ),
    )
    parser.add_argument(
        "--branch-stagger-step-s",
        type=float,
        default=0.05,
        help="Per-child arrival offset for --branch-layout branch_staggered.",
    )
    parser.add_argument(
        "--branch-random-stagger-window-s",
        type=float,
        default=1.6,
        help="Uniform stagger window for --branch-layout branch_random.",
    )
    parser.add_argument("--branch-stagger-seed", type=int, default=0)
    parser.add_argument(
        "--collect-token-timings",
        action="store_true",
        help="Use cumulative outputs to record branch TTFT/TPOT/ITL summaries.",
    )
    parser.add_argument(
        "--first-token-fair-admission",
        action="store_true",
        help=(
            "Admit one zero-output branch per BoN parent before expanding "
            "already-covered parents. This composes with an active-set policy."
        ),
    )
    return parser.parse_args()


def load_prompts(path: Path) -> list[str]:
    prompts: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                prompts.append(str(json.loads(line)["prompt"]))
    return prompts


def build_parents(args: argparse.Namespace) -> list[ReplayParent]:
    parents: list[ReplayParent] = []
    expected_n: int | None = None
    for trace in load_trace_root(args.trace_root):
        if expected_n is None:
            expected_n = trace.bon_n
        elif trace.bon_n != expected_n:
            raise ValueError(f"Mixed BoN sizes: {expected_n} and {trace.bon_n}")

        prompt_path = args.prompt_root / f"{trace.name}_80.jsonl"
        prompts = load_prompts(prompt_path)
        groups = trace.groups
        groups = groups[args.group_offset_per_dataset :]
        if args.max_groups_per_dataset is not None:
            groups = groups[: args.max_groups_per_dataset]
        for group in groups:
            prompt = prompts[group.request_index]
            prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            if group.prompt_sha256 and prompt_hash != group.prompt_sha256:
                raise ValueError(
                    f"Prompt hash mismatch for {group.group_id}: {prompt_path}"
                )

            samples = tuple(sorted(group.samples, key=lambda sample: sample.sample_id))
            sample_ids = [sample.sample_id for sample in samples]
            if sample_ids != list(range(trace.bon_n)):
                raise ValueError(f"Unexpected branch indices for {group.group_id}")
            seeds = [sample.seed for sample in samples]
            if seeds[0] is not None and seeds != list(
                range(seeds[0], seeds[0] + trace.bon_n)
            ):
                raise ValueError(f"Non-contiguous branch seeds for {group.group_id}")

            parents.append(
                ReplayParent(
                    request_id=f"{trace.name}-g{group.request_index}",
                    parent_request_id=f"{trace.name}-g{group.request_index}",
                    dataset=trace.name,
                    group_id=group.group_id,
                    prompt=prompt,
                    target_tokens=tuple(sample.final_length for sample in samples),
                    seed=seeds[0],
                    branch_index=None,
                    branch_count=trace.bon_n,
                    branch_arrival_offset_s=0.0,
                )
            )
    if not parents:
        raise ValueError("No replay parent requests were loaded")
    return parents


def expand_branch_layout(
    parents: list[ReplayParent],
    *,
    layout: str,
    stagger_step_s: float,
    random_window_s: float,
    seed: int,
) -> list[ReplayParent]:
    if layout == "grouped":
        return parents
    if stagger_step_s < 0.0 or random_window_s < 0.0:
        raise ValueError("Branch stagger values must be non-negative")

    rng = random.Random(seed)
    requests: list[ReplayParent] = []
    for parent in parents:
        offsets: list[float]
        if layout == "branch_aligned":
            offsets = [0.0 for _ in parent.target_tokens]
        elif layout == "branch_staggered":
            offsets = [
                index * stagger_step_s for index in range(len(parent.target_tokens))
            ]
        elif layout == "branch_random":
            offsets = [rng.uniform(0.0, random_window_s) for _ in parent.target_tokens]
        else:
            raise ValueError(f"Unknown branch layout: {layout}")

        for index, (target_tokens, offset_s) in enumerate(
            zip(parent.target_tokens, offsets)
        ):
            requests.append(
                ReplayParent(
                    request_id=f"{parent.request_id}-b{index:02d}",
                    parent_request_id=parent.parent_request_id,
                    dataset=parent.dataset,
                    group_id=parent.group_id,
                    prompt=parent.prompt,
                    target_tokens=(target_tokens,),
                    seed=(parent.seed + index if parent.seed is not None else None),
                    branch_index=index,
                    branch_count=parent.branch_count,
                    branch_arrival_offset_s=offset_s,
                )
            )
    return requests


def repeat_logical_parents(
    parents: list[ReplayParent], repetitions: int
) -> list[ReplayParent]:
    if repetitions <= 0:
        raise ValueError("--arrival-repetitions must be positive")
    if repetitions == 1:
        return parents
    repeated: list[ReplayParent] = []
    for repetition in range(repetitions):
        suffix = f"-r{repetition:02d}"
        for parent in parents:
            repeated.append(
                replace(
                    parent,
                    request_id=f"{parent.request_id}{suffix}",
                    parent_request_id=f"{parent.parent_request_id}{suffix}",
                    group_id=f"{parent.group_id}{suffix}",
                    seed=(
                        parent.seed + repetition * parent.branch_count
                        if parent.seed is not None
                        else None
                    ),
                )
            )
    return repeated


def get_scheduler(engine: Any) -> Any | None:
    try:
        core_client = engine.engine_core
        core = getattr(core_client, "engine_core", None)
        return getattr(core, "scheduler", None)
    except Exception:
        return None


def scheduler_counts(engine: Any) -> tuple[int, int]:
    try:
        scheduler = get_scheduler(engine)
        return len(scheduler.running), len(scheduler.waiting)
    except Exception:
        return 0, 0


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def main() -> None:
    args = parse_args()
    if not (0.0 <= args.kv_high_watermark < args.kv_critical_watermark <= 1.0):
        raise ValueError(
            "KV watermarks must satisfy 0 <= high < critical <= 1, got "
            f"high={args.kv_high_watermark}, critical={args.kv_critical_watermark}"
        )
    if args.arrival_mode == "poisson" and (
        args.arrival_rate is None or args.arrival_rate <= 0.0
    ):
        raise ValueError("--arrival-rate must be positive in poisson mode")
    if args.arrival_mode != "poisson" and args.arrival_rate is not None:
        raise ValueError("--arrival-rate is only valid in poisson mode")
    if args.arrival_duration_s is not None:
        if args.arrival_mode != "poisson":
            raise ValueError("--arrival-duration-s requires --arrival-mode poisson")
        if args.arrival_duration_s <= 0.0:
            raise ValueError("--arrival-duration-s must be positive")
        if args.arrival_repetitions != 1:
            raise ValueError(
                "--arrival-duration-s and --arrival-repetitions are mutually exclusive"
            )
    if args.arrival_mode == "serial" and args.branch_layout != "grouped":
        raise ValueError(
            "Exploded branch layouts only support batch or poisson arrivals"
        )
    if args.burst_horizon_tokens <= 0:
        raise ValueError("--burst-horizon-tokens must be positive")
    if not 0.0 <= args.release_quota <= 1.0:
        raise ValueError("--release-quota must be in [0, 1]")
    if args.mpc_horizon_tokens <= 0 or args.mpc_replan_interval <= 0:
        raise ValueError("MPC horizon and replan interval must be positive")
    if args.mpc_uncertainty_multiplier < 0.0:
        raise ValueError("MPC uncertainty multiplier must be non-negative")
    if args.arrival_repetitions <= 0:
        raise ValueError("--arrival-repetitions must be positive")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    adaptive_modes = {
        "adaptive_width_fcfs": "fcfs",
        "epoch_reservation_fcfs": "epoch_reservation",
        "release_aware_epoch_fcfs": "release_aware_epoch",
        "epoch_oracle_gross_fcfs": "epoch_oracle_gross",
        "epoch_oracle_net_fcfs": "epoch_oracle_net",
        "auto_headroom_fcfs": "fcfs",
        "slack_headroom_fcfs": "slack_headroom",
        "cost_aware_oracle": "cost_aware_oracle",
        "oracle_mpc": "oracle_mpc",
        "oracle_event_mpc": "oracle_event_mpc",
        "boundary_aware_fcfs": "boundary_aware",
        "boundary_sibling_survival": "boundary_sibling_survival",
        "predictive_fcfs": "predictive_fcfs",
        "predictive_oracle_release": "predictive_oracle_release",
        "adaptive_tail": "reactive_tail",
        "adaptive_oracle_lpt": "oracle_total_length",
        "step_oracle_lpt": "oracle_remaining_lpt",
        "step_oracle_spt": "oracle_remaining_spt",
        "step_oracle_release": "oracle_release_efficiency",
        "step_boundary_safe": "boundary_safe_rank",
        "regime_oracle_q125": "fcfs",
        "regime_oracle_q250": "fcfs",
        "regime_oracle_q500": "fcfs",
    }
    regime_tail_quotas = {
        "regime_oracle_q125": 0.125,
        "regime_oracle_q250": 0.25,
        "regime_oracle_q500": 0.50,
    }
    controller_enabled = (
        args.mode == "warmup_locality"
        or args.mode in adaptive_modes
        or args.first_token_fair_admission
    )
    if controller_enabled:
        os.environ["VLLM_ENABLE_TAPER_PLUS"] = "1"
        os.environ["VLLM_TAPER_PLUS_POLICY"] = "tail_blend"
        os.environ["VLLM_TAIL_BLEND_ACTIVE_TARGET"] = (
            str(args.active_target) if args.mode == "warmup_locality" else "0"
        )
        os.environ["VLLM_TAIL_BLEND_AUTO_ACTIVE_SET"] = (
            "1" if args.mode in adaptive_modes else "0"
        )
        os.environ["VLLM_TAIL_BLEND_ACTIVE_SELECTION"] = adaptive_modes.get(
            args.mode, "reactive_tail"
        )
        os.environ["VLLM_TAIL_BLEND_MIN_ACTIVE_TARGET"] = str(args.min_active_target)
        os.environ["VLLM_TAIL_BLEND_WARMUP_TOKENS"] = str(args.warmup_tokens)
        os.environ["VLLM_TAIL_BLEND_PROBE_FRACTION"] = str(args.probe_fraction)
        os.environ["VLLM_TAIL_BLEND_PARENT_LOCALITY"] = "1"
        os.environ["VLLM_TAIL_BLEND_KV_HIGH_WATERMARK"] = str(args.kv_high_watermark)
        os.environ["VLLM_TAIL_BLEND_KV_CRITICAL_WATERMARK"] = str(
            args.kv_critical_watermark
        )
        os.environ["VLLM_TAIL_BLEND_WIDTH_CURVE"] = args.width_curve
        os.environ["VLLM_TAIL_BLEND_WIDTH_TRIGGER"] = args.width_trigger
        os.environ["VLLM_TAIL_BLEND_BURST_HORIZON_TOKENS"] = str(
            args.burst_horizon_tokens
        )
        os.environ["VLLM_TAIL_BLEND_RELEASE_QUOTA"] = str(args.release_quota)
        os.environ["VLLM_TAIL_BLEND_MPC_PROFILE_PATH"] = (
            str(args.mpc_profile) if args.mpc_profile is not None else ""
        )
        os.environ["VLLM_TAIL_BLEND_MPC_HORIZON_TOKENS"] = str(args.mpc_horizon_tokens)
        os.environ["VLLM_TAIL_BLEND_MPC_REPLAN_INTERVAL"] = str(
            args.mpc_replan_interval
        )
        os.environ["VLLM_TAIL_BLEND_MPC_UNCERTAINTY_MULTIPLIER"] = str(
            args.mpc_uncertainty_multiplier
        )
        os.environ["VLLM_TAIL_BLEND_PREEMPTION"] = "0"
        os.environ["VLLM_TAIL_BLEND_ORACLE_TAIL_QUOTA"] = str(
            regime_tail_quotas.get(args.mode, 0.0)
        )
        os.environ["VLLM_TAIL_BLEND_ADMISSION_MODE"] = (
            "ttft_fair_guarded" if args.first_token_fair_admission else "off"
        )
        os.environ["VLLM_TAIL_BLEND_PILOT_K"] = (
            "1" if args.first_token_fair_admission else "0"
        )
    else:
        os.environ["VLLM_ENABLE_TAPER_PLUS"] = "0"

    from vllm import LLMEngine, SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.sampling_params import RequestOutputKind

    base_parents = build_parents(args)
    if args.arrival_duration_s is not None:
        parent_arrival_offsets = poisson_arrival_offsets_for_duration(
            args.arrival_duration_s,
            rate=args.arrival_rate,
            seed=args.arrival_seed,
        )
        repetition_count = max(
            1,
            (len(parent_arrival_offsets) + len(base_parents) - 1) // len(base_parents),
        )
        logical_parents = repeat_logical_parents(base_parents, repetition_count)
    else:
        parent_arrival_offsets = []
        logical_parents = repeat_logical_parents(base_parents, args.arrival_repetitions)
    if args.arrival_mode != "batch":
        logical_parents = balanced_seeded_order(
            logical_parents,
            key=lambda parent: parent.dataset,
            seed=args.parent_order_seed,
        )
    if parent_arrival_offsets:
        logical_parents = logical_parents[: len(parent_arrival_offsets)]
    engine_requests = expand_branch_layout(
        logical_parents,
        layout=args.branch_layout,
        stagger_step_s=args.branch_stagger_step_s,
        random_window_s=args.branch_random_stagger_window_s,
        seed=args.branch_stagger_seed,
    )
    expected_by_id = {
        request.request_id: request.target_tokens for request in engine_requests
    }
    request_by_id = {request.request_id: request for request in engine_requests}
    logical_parent_by_id = {
        parent.parent_request_id: parent for parent in logical_parents
    }
    parent_expected_by_id = {
        parent.parent_request_id: parent.target_tokens for parent in logical_parents
    }
    total_target_tokens = sum(
        sum(lengths) for lengths in parent_expected_by_id.values()
    )
    scheduling_policy = "priority" if args.mode == "oracle_lpt" else "fcfs"
    engine_args = EngineArgs(
        model=args.model,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=args.enable_prefix_caching,
        enforce_eager=args.enforce_eager,
        scheduling_policy=scheduling_policy,
        disable_log_stats=False,
    )
    engine = LLMEngine.from_engine_args(engine_args, enable_multiprocessing=False)

    batch_start = time.perf_counter()
    scheduler_telemetry = SchedulerTelemetry()
    scheduler_telemetry.batch_start = batch_start
    original_update_scheduler_stats = engine.output_processor.update_scheduler_stats

    def capture_scheduler_stats(stats: Any) -> None:
        scheduler_telemetry.observe(stats)
        original_update_scheduler_stats(stats)

    engine.output_processor.update_scheduler_stats = capture_scheduler_stats
    gpu_sampler = GpuSampler()
    gpu_sampler.start()
    base_arrival = time.time() - (time.perf_counter() - batch_start)
    if args.arrival_mode == "poisson" and not parent_arrival_offsets:
        parent_arrival_offsets = poisson_arrival_offsets(
            len(logical_parents),
            rate=args.arrival_rate,
            seed=args.arrival_seed,
        )
    parent_base_arrival_by_id: dict[str, float] = {}
    arrival_offset_by_id: dict[str, float] = {}
    submitted_requests = 0
    submit_duration = 0.0

    def submit_request(request: ReplayParent, arrival_offset: float) -> None:
        nonlocal submit_duration
        submit_start = time.perf_counter()
        extra_args: dict[str, Any] = {
            "tailbon_replay_lengths": list(request.target_tokens),
        }
        if args.mode == "oracle_lpt":
            extra_args["tailbon_oracle_mode"] = "longest_first"
        params = SamplingParams(
            n=len(request.target_tokens),
            temperature=args.temperature,
            max_tokens=max(request.target_tokens),
            ignore_eos=True,
            seed=request.seed,
            detokenize=False,
            output_kind=(
                RequestOutputKind.CUMULATIVE
                if args.collect_token_timings
                else RequestOutputKind.FINAL_ONLY
            ),
            extra_args=extra_args,
        )
        engine.add_request(
            request.request_id,
            request.prompt,
            params,
            arrival_time=base_arrival + arrival_offset,
        )
        arrival_offset_by_id[request.request_id] = arrival_offset
        submit_duration += time.perf_counter() - submit_start

    scheduled_requests: list[tuple[float, int, ReplayParent]] = []
    if args.arrival_mode in ("batch", "poisson"):
        for parent_rank, parent in enumerate(logical_parents):
            parent_offset = (
                parent_arrival_offsets[parent_rank]
                if args.arrival_mode == "poisson"
                else parent_rank * 1e-6
            )
            parent_base_arrival_by_id[parent.parent_request_id] = parent_offset
        for request_rank, request in enumerate(engine_requests):
            parent_offset = parent_base_arrival_by_id[request.parent_request_id]
            scheduled_requests.append(
                (
                    parent_offset + request.branch_arrival_offset_s,
                    request_rank,
                    request,
                )
            )
        scheduled_requests.sort(key=lambda item: (item[0], item[1]))

    actual_by_id: dict[str, tuple[int, ...]] = {}
    finish_time_by_id: dict[str, float] = {}
    request_e2e_by_id: dict[str, float] = {}
    token_count_by_key: dict[tuple[str, int], int] = {}
    first_token_time_by_key: dict[tuple[str, int], float] = {}
    last_token_time_by_key: dict[tuple[str, int], float] = {}
    branch_finish_time_by_key: dict[tuple[str, int], float] = {}
    branch_itl_s: list[float] = []
    step_durations: list[float] = []
    observed_running_widths: list[int] = []
    if args.arrival_mode == "batch" and all(
        request.branch_arrival_offset_s == 0.0 for request in engine_requests
    ):
        for offset_s, _, request in scheduled_requests:
            submit_request(request, offset_s)
        submitted_requests = len(engine_requests)

    while submitted_requests < len(engine_requests) or engine.has_unfinished_requests():
        elapsed = time.perf_counter() - batch_start
        if args.arrival_mode == "serial" and not engine.has_unfinished_requests():
            request = engine_requests[submitted_requests]
            parent_base_arrival_by_id[request.parent_request_id] = elapsed
            submit_request(request, elapsed)
            submitted_requests += 1
        elif args.arrival_mode in ("batch", "poisson"):
            while (
                submitted_requests < len(scheduled_requests)
                and scheduled_requests[submitted_requests][0] <= elapsed
            ):
                offset_s, _, request = scheduled_requests[submitted_requests]
                submit_request(request, offset_s)
                submitted_requests += 1
            if not engine.has_unfinished_requests():
                if submitted_requests >= len(scheduled_requests):
                    break
                wait_s = scheduled_requests[submitted_requests][0] - (
                    time.perf_counter() - batch_start
                )
                if wait_s > 0.0:
                    time.sleep(wait_s)
                continue

        if not engine.has_unfinished_requests():
            continue
        running, _ = scheduler_counts(engine)
        telemetry_rows_before = len(scheduler_telemetry.rows)
        step_start = time.perf_counter()
        outputs = engine.step()
        step_duration = time.perf_counter() - step_start
        step_durations.append(step_duration)
        for row in scheduler_telemetry.rows[telemetry_rows_before:]:
            row["engine_step_s"] = step_duration
        observed_running_widths.append(running)
        for output in outputs:
            output_elapsed = time.perf_counter() - batch_start
            if args.collect_token_timings:
                for completion in output.outputs:
                    key = (output.request_id, completion.index)
                    length = len(completion.token_ids)
                    previous = token_count_by_key.get(key, 0)
                    if length <= previous:
                        continue
                    if previous == 0:
                        first_token_time_by_key[key] = output_elapsed
                    if key in last_token_time_by_key:
                        branch_itl_s.append(
                            output_elapsed - last_token_time_by_key[key]
                        )
                    last_token_time_by_key[key] = output_elapsed
                    token_count_by_key[key] = length
                    expected_length = expected_by_id[output.request_id][
                        completion.index
                    ]
                    if (
                        length >= expected_length
                        and key not in branch_finish_time_by_key
                    ):
                        branch_finish_time_by_key[key] = output_elapsed
            if not output.finished:
                continue
            if args.collect_token_timings:
                indexed_lengths = [
                    (index, token_count_by_key.get((output.request_id, index), 0))
                    for index in range(len(expected_by_id[output.request_id]))
                ]
            else:
                indexed_lengths = sorted(
                    (completion.index, len(completion.token_ids))
                    for completion in output.outputs
                )
            actual_by_id[output.request_id] = tuple(
                length for _, length in indexed_lengths
            )
            finish_elapsed = time.perf_counter() - batch_start
            finish_time_by_id[output.request_id] = finish_elapsed
            request_e2e_by_id[output.request_id] = (
                finish_elapsed - arrival_offset_by_id[output.request_id]
            )
    bct = time.perf_counter() - batch_start
    gpu_sampler.stop()

    if not args.collect_token_timings:
        for request_id, lengths in actual_by_id.items():
            finish_s = finish_time_by_id[request_id]
            for index, _ in enumerate(lengths):
                branch_finish_time_by_key.setdefault((request_id, index), finish_s)

    parent_actual_by_id: dict[str, tuple[int | None, ...]] = {}
    parent_finish_time_by_id: dict[str, float] = {}
    requests_by_parent: dict[str, list[ReplayParent]] = {}
    for request in engine_requests:
        requests_by_parent.setdefault(request.parent_request_id, []).append(request)
    for parent_id, expected in parent_expected_by_id.items():
        actual: list[int | None] = [None for _ in expected]
        finish_times: list[float] = []
        for request in requests_by_parent[parent_id]:
            if request.request_id not in actual_by_id:
                continue
            if request.branch_index is None:
                actual = list(actual_by_id[request.request_id])
            else:
                actual[request.branch_index] = actual_by_id[request.request_id][0]
            finish_times.append(finish_time_by_id[request.request_id])
        parent_actual_by_id[parent_id] = tuple(actual)
        if len(finish_times) == len(requests_by_parent[parent_id]):
            parent_finish_time_by_id[parent_id] = max(finish_times)

    parent_e2e_by_id = {
        parent_id: finish_s - parent_base_arrival_by_id[parent_id]
        for parent_id, finish_s in parent_finish_time_by_id.items()
    }
    mismatches = {
        parent_id: {
            "expected": expected,
            "actual": parent_actual_by_id.get(parent_id),
        }
        for parent_id, expected in parent_expected_by_id.items()
        if parent_actual_by_id.get(parent_id) != expected
    }
    actual_tokens = sum(sum(lengths) for lengths in actual_by_id.values())
    per_dataset: dict[str, dict[str, Any]] = {}
    for dataset in sorted({parent.dataset for parent in logical_parents}):
        dataset_parents = [
            parent for parent in logical_parents if parent.dataset == dataset
        ]
        completion_times = [
            parent_e2e_by_id[parent.parent_request_id]
            for parent in dataset_parents
            if parent.parent_request_id in parent_e2e_by_id
        ]
        per_dataset[dataset] = {
            "parents": len(dataset_parents),
            "branches": sum(len(parent.target_tokens) for parent in dataset_parents),
            "target_tokens": sum(
                sum(parent.target_tokens) for parent in dataset_parents
            ),
            "mean_parent_completion_s": (
                statistics.fmean(completion_times) if completion_times else 0.0
            ),
            "p99_parent_completion_s": percentile(completion_times, 0.99),
        }
    weighted_width = sum(
        duration * width
        for duration, width in zip(step_durations, observed_running_widths)
    )
    branch_timing_rows: list[dict[str, float | int | str]] = []
    if args.collect_token_timings:
        for request_id, expected_lengths in sorted(expected_by_id.items()):
            request = request_by_id[request_id]
            for index, expected_length in enumerate(expected_lengths):
                key = (request_id, index)
                first_s = first_token_time_by_key.get(key)
                finish_s = branch_finish_time_by_key.get(key)
                arrival_s = arrival_offset_by_id.get(request_id, 0.0)
                ttft_s = first_s - arrival_s if first_s is not None else 0.0
                branch_duration_s = (
                    finish_s - first_s
                    if first_s is not None and finish_s is not None
                    else 0.0
                )
                tpot_s = (
                    branch_duration_s / max(1, expected_length - 1)
                    if expected_length > 1
                    else 0.0
                )
                branch_timing_rows.append(
                    {
                        "request_id": request_id,
                        "parent_request_id": request.parent_request_id,
                        "dataset": request.dataset,
                        "branch_index": (
                            request.branch_index
                            if request.branch_index is not None
                            else index
                        ),
                        "arrival_s": arrival_s,
                        "first_token_s": first_s or 0.0,
                        "finish_s": finish_s or 0.0,
                        "ttft_s": ttft_s,
                        "tpot_s": tpot_s,
                        "target_tokens": expected_length,
                    }
                )
    ttft_values = [float(row["ttft_s"]) for row in branch_timing_rows]
    tpot_values = [float(row["tpot_s"]) for row in branch_timing_rows]
    first_branch_ttft_by_parent: dict[str, float] = {}
    max_branch_ttft_by_parent: dict[str, float] = {}
    for parent_id in parent_expected_by_id:
        parent_ttfts = [
            float(row["ttft_s"])
            for row in branch_timing_rows
            if row["parent_request_id"] == parent_id
        ]
        if parent_ttfts:
            first_branch_ttft_by_parent[parent_id] = min(parent_ttfts)
            max_branch_ttft_by_parent[parent_id] = max(parent_ttfts)
    token_timing_metrics = {
        "collected": args.collect_token_timings,
        "branches_with_timing": len(branch_timing_rows),
        "p50_branch_ttft_s": percentile(ttft_values, 0.50),
        "p90_branch_ttft_s": percentile(ttft_values, 0.90),
        "p99_branch_ttft_s": percentile(ttft_values, 0.99),
        "p50_branch_tpot_s": percentile(tpot_values, 0.50),
        "p90_branch_tpot_s": percentile(tpot_values, 0.90),
        "p99_branch_tpot_s": percentile(tpot_values, 0.99),
        "p99_branch_itl_s": percentile(branch_itl_s, 0.99),
        "p90_first_branch_ttft_s": percentile(
            list(first_branch_ttft_by_parent.values()), 0.90
        ),
        "p99_first_branch_ttft_s": percentile(
            list(first_branch_ttft_by_parent.values()), 0.99
        ),
        "p90_max_branch_ttft_s": percentile(
            list(max_branch_ttft_by_parent.values()), 0.90
        ),
        "p99_max_branch_ttft_s": percentile(
            list(max_branch_ttft_by_parent.values()), 0.99
        ),
    }
    result = {
        "format": "tailbon_vllm_bon_replay_v4",
        "mode": args.mode,
        "config": {
            "model": args.model,
            "dtype": args.dtype,
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "prefix_caching": args.enable_prefix_caching,
            "enforce_eager": args.enforce_eager,
            "scheduling_policy": scheduling_policy,
            "trace_root": str(args.trace_root),
            "prompt_root": str(args.prompt_root),
            "max_groups_per_dataset": args.max_groups_per_dataset,
            "bon_n": logical_parents[0].branch_count,
            "branch_layout": args.branch_layout,
            "branch_stagger_step_s": args.branch_stagger_step_s,
            "branch_random_stagger_window_s": args.branch_random_stagger_window_s,
            "branch_stagger_seed": args.branch_stagger_seed,
            "collect_token_timings": args.collect_token_timings,
            "first_token_fair_admission": args.first_token_fair_admission,
            "first_token_protected_width": (
                1 if args.first_token_fair_admission else None
            ),
            "active_target": (
                args.active_target if args.mode == "warmup_locality" else None
            ),
            "auto_active_set": args.mode in adaptive_modes,
            "active_selection": adaptive_modes.get(args.mode),
            "oracle_tail_quota": regime_tail_quotas.get(args.mode, 0.0),
            "arrival_mode": args.arrival_mode,
            "arrival_rate_requests_s": args.arrival_rate,
            "arrival_duration_s": args.arrival_duration_s,
            "arrival_parent_count": len(logical_parents),
            "arrival_seed": args.arrival_seed,
            "parent_order_seed": args.parent_order_seed,
            "arrival_repetitions": args.arrival_repetitions,
            "min_active_target": (
                args.min_active_target if args.mode == "warmup_locality" else None
            ),
            "warmup_tokens": (
                args.warmup_tokens
                if args.mode == "warmup_locality" or args.mode in adaptive_modes
                else None
            ),
            "probe_fraction": (
                args.probe_fraction
                if args.mode == "warmup_locality" or args.mode in adaptive_modes
                else None
            ),
            "kv_high_watermark": (
                args.kv_high_watermark
                if args.mode == "warmup_locality" or args.mode in adaptive_modes
                else None
            ),
            "kv_critical_watermark": (
                args.kv_critical_watermark
                if args.mode == "warmup_locality" or args.mode in adaptive_modes
                else None
            ),
            "width_curve": (
                args.width_curve
                if args.mode == "warmup_locality" or args.mode in adaptive_modes
                else None
            ),
            "width_trigger": (
                args.width_trigger
                if args.mode == "warmup_locality" or args.mode in adaptive_modes
                else None
            ),
            "burst_horizon_tokens": (
                args.burst_horizon_tokens
                if args.mode == "warmup_locality" or args.mode in adaptive_modes
                else None
            ),
            "release_quota": (
                args.release_quota if args.mode == "cost_aware_oracle" else None
            ),
            "mpc_profile": (
                str(args.mpc_profile)
                if args.mode in ("oracle_mpc", "oracle_event_mpc")
                else None
            ),
            "mpc_horizon_tokens": (
                args.mpc_horizon_tokens
                if args.mode in ("oracle_mpc", "oracle_event_mpc")
                else None
            ),
            "mpc_replan_interval": (
                args.mpc_replan_interval
                if args.mode in ("oracle_mpc", "oracle_event_mpc")
                else None
            ),
            "mpc_uncertainty_multiplier": (
                args.mpc_uncertainty_multiplier
                if args.mode == "oracle_event_mpc"
                else None
            ),
        },
        "metrics": {
            "bct_s": bct,
            "submit_duration_s": submit_duration,
            "parent_requests": len(logical_parents),
            "engine_requests": len(engine_requests),
            "branch_requests": sum(
                len(parent.target_tokens) for parent in logical_parents
            ),
            "completed_parents": len(parent_e2e_by_id),
            "completed_engine_requests": len(actual_by_id),
            "target_tokens": total_target_tokens,
            "actual_tokens": actual_tokens,
            "throughput_tokens_s": actual_tokens / max(1e-9, bct),
            "mean_parent_completion_s": (
                statistics.fmean(parent_e2e_by_id.values()) if parent_e2e_by_id else 0.0
            ),
            "p99_parent_completion_s": percentile(
                list(parent_e2e_by_id.values()), 0.99
            ),
            "mean_running_width_time_weighted": weighted_width / max(1e-9, bct),
            "steps": len(step_durations),
            "length_mismatches": len(mismatches),
            "mean_request_e2e_s": statistics.fmean(request_e2e_by_id.values()),
            "p90_request_e2e_s": percentile(list(request_e2e_by_id.values()), 0.90),
            "p99_request_e2e_s": percentile(list(request_e2e_by_id.values()), 0.99),
            "request_throughput_s": len(actual_by_id) / max(1e-9, bct),
            "arrival_span_s": max(arrival_offset_by_id.values(), default=0.0),
        },
        "token_timing_metrics": token_timing_metrics,
        "per_dataset": per_dataset,
        "gpu_telemetry": gpu_sampler.summary(),
        "scheduler_telemetry": scheduler_telemetry.summary(get_scheduler(engine)),
        "length_mismatches": mismatches,
        "parent_order_sha256": hashlib.sha256(
            "\n".join(parent.parent_request_id for parent in logical_parents).encode(
                "utf-8"
            )
        ).hexdigest(),
        "engine_request_order_sha256": hashlib.sha256(
            "\n".join(request.request_id for request in engine_requests).encode("utf-8")
        ).hexdigest(),
        "arrival_schedule_sha256": hashlib.sha256(
            "\n".join(
                f"{request.request_id}:{arrival_offset_by_id[request.request_id]:.9f}"
                for request in engine_requests
                if request.request_id in arrival_offset_by_id
            ).encode("utf-8")
        ).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    gpu_sampler.write_csv(args.output.with_suffix(".gpu.csv"), batch_start)
    scheduler_telemetry.write_csv(args.output.with_suffix(".scheduler.csv"))
    with args.output.with_suffix(".parents.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "request_id",
                "dataset",
                "completion_s",
                "arrival_s",
                "e2e_s",
                "branches",
                "target_tokens",
                "min_branch_tokens",
                "max_branch_tokens",
            ),
        )
        writer.writeheader()
        for parent_id, completion_s in sorted(parent_finish_time_by_id.items()):
            parent = logical_parent_by_id[parent_id]
            writer.writerow(
                {
                    "request_id": parent_id,
                    "dataset": parent.dataset,
                    "completion_s": completion_s,
                    "arrival_s": parent_base_arrival_by_id[parent_id],
                    "e2e_s": parent_e2e_by_id[parent_id],
                    "branches": len(parent.target_tokens),
                    "target_tokens": sum(parent.target_tokens),
                    "min_branch_tokens": min(parent.target_tokens),
                    "max_branch_tokens": max(parent.target_tokens),
                }
            )
    if args.collect_token_timings:
        with args.output.with_suffix(".branches.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=(
                    "request_id",
                    "parent_request_id",
                    "dataset",
                    "branch_index",
                    "arrival_s",
                    "first_token_s",
                    "finish_s",
                    "ttft_s",
                    "tpot_s",
                    "target_tokens",
                ),
            )
            writer.writeheader()
            writer.writerows(branch_timing_rows)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["metrics"], indent=2, sort_keys=True))
    if mismatches:
        raise RuntimeError(f"Replay length mismatches: {len(mismatches)} parents")


if __name__ == "__main__":
    main()
