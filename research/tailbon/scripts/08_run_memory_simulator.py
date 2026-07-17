#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from tailbon.memory_scheduler import (
    MemoryFCFSPolicy,
    MemoryOracleLPTPolicy,
    MemoryTailQuotaPolicy,
)
from tailbon.memory_simulator import (
    MemorySimulationConfig,
    run_memory_simulation,
)
from tailbon.metrics import percentile
from tailbon.predictor import (
    HeuristicTailPredictor,
    LinearTailPredictor,
    RandomTailPredictor,
)
from tailbon.trace import load_trace_root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--target-batch-size", type=int, default=256)
    parser.add_argument("--max-resident-samples", type=int, default=320)
    parser.add_argument("--kv-budget-tokens", type=int, default=2_411_104)
    parser.add_argument("--decision-quantum", type=int, default=16)
    parser.add_argument("--warmup-tokens", type=int, default=128)
    parser.add_argument("--tail-fraction", type=float, default=0.25)
    parser.add_argument("--probe-fraction", type=float, default=0.25)
    parser.add_argument("--min-batch-size", type=int, default=64)
    parser.add_argument("--kv-high-watermark", type=float, default=0.85)
    parser.add_argument("--kv-critical-watermark", type=float, default=0.95)
    parser.add_argument("--max-groups-per-dataset", type=int)
    parser.add_argument(
        "--dynamic-width",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--preserve-parent-locality",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["fcfs", "oracle_lpt", "oracle_tail_quota", "heuristic"],
    )
    args = parser.parse_args()

    traces = load_trace_root(args.trace_root)
    lengths = [sample.final_length for trace in traces for sample in trace.samples]
    heuristic = HeuristicTailPredictor(
        global_median_length=statistics.median(lengths),
        global_p90_length=percentile(lengths, 0.90),
    )
    common = {
        "warmup_tokens": args.warmup_tokens,
        "tail_fraction": args.tail_fraction,
        "probe_fraction": args.probe_fraction,
        "preserve_parent_locality": args.preserve_parent_locality,
    }
    policies = {
        "fcfs": MemoryFCFSPolicy(),
        "oracle_lpt": MemoryOracleLPTPolicy(),
        "oracle_tail_quota": MemoryTailQuotaPolicy(
            oracle_scores=True,
            name="memory_oracle_tail_quota",
            **common,
        ),
        "heuristic": MemoryTailQuotaPolicy(
            predictor=heuristic,
            name="memory_heuristic_tail_quota",
            **common,
        ),
        "random_tail": MemoryTailQuotaPolicy(
            predictor=RandomTailPredictor(seed=0),
            name="memory_random_tail_quota",
            **common,
        ),
        "warmup_locality": MemoryTailQuotaPolicy(
            predictor=None,
            tail_fraction=0.0,
            warmup_tokens=args.warmup_tokens,
            probe_fraction=args.probe_fraction,
            preserve_parent_locality=args.preserve_parent_locality,
            name="memory_warmup_locality",
        ),
    }
    if args.model:
        policies["learned"] = MemoryTailQuotaPolicy(
            predictor=LinearTailPredictor.load(args.model),
            name="memory_learned_tail_quota",
            **common,
        )

    config = MemorySimulationConfig(
        target_batch_size=args.target_batch_size,
        max_resident_samples=args.max_resident_samples,
        kv_budget_tokens=args.kv_budget_tokens,
        decision_quantum=args.decision_quantum,
        dynamic_width=args.dynamic_width,
        min_batch_size=args.min_batch_size,
        kv_high_watermark=args.kv_high_watermark,
        kv_critical_watermark=args.kv_critical_watermark,
        max_groups_per_dataset=args.max_groups_per_dataset,
    )
    results = []
    for policy_name in args.policies:
        if policy_name not in policies:
            raise ValueError(f"Unknown or unavailable policy: {policy_name}")
        result = run_memory_simulation(
            traces,
            policies[policy_name],
            config,
        ).to_dict()
        results.append(result)
        print(
            f"{result['policy']}: BCT={result['bct_steps']} "
            f"preemptions={result['preemptions']} "
            f"max_kv={result['max_kv_usage']:.3f} "
            f"active={result['average_active_sequences']:.1f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    with args.output.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
