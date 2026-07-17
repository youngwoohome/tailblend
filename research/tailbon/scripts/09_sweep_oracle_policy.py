#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from tailbon.memory_scheduler import MemoryTailQuotaPolicy
from tailbon.memory_simulator import MemorySimulationConfig, run_memory_simulation
from tailbon.trace import load_trace_root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-batch-size", type=int, default=256)
    parser.add_argument("--max-resident-samples", type=int, default=512)
    parser.add_argument("--kv-budget-tokens", type=int, default=2_411_104)
    parser.add_argument("--decision-quantum", type=int, default=16)
    parser.add_argument("--warmup-tokens", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument(
        "--tail-fractions",
        type=float,
        nargs="+",
        default=[0.0, 0.05, 0.10, 0.25, 0.50],
    )
    parser.add_argument("--probe-fraction", type=float, default=0.25)
    parser.add_argument("--max-groups-per-dataset", type=int)
    parser.add_argument(
        "--dynamic-width",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    traces = load_trace_root(args.trace_root)
    config = MemorySimulationConfig(
        target_batch_size=args.target_batch_size,
        max_resident_samples=args.max_resident_samples,
        kv_budget_tokens=args.kv_budget_tokens,
        decision_quantum=args.decision_quantum,
        dynamic_width=args.dynamic_width,
        max_groups_per_dataset=args.max_groups_per_dataset,
    )
    results = []
    for warmup_tokens in args.warmup_tokens:
        for preserve_locality in (True, False):
            for tail_fraction in args.tail_fractions:
                policy = MemoryTailQuotaPolicy(
                    predictor=None,
                    oracle_scores=tail_fraction > 0.0,
                    warmup_tokens=warmup_tokens,
                    tail_fraction=tail_fraction,
                    probe_fraction=args.probe_fraction,
                    preserve_parent_locality=preserve_locality,
                    name=(
                        f"oracle_w{warmup_tokens}_q{tail_fraction:g}_"
                        f"locality{int(preserve_locality)}"
                    ),
                )
                result = run_memory_simulation(traces, policy, config).to_dict()
                results.append(result)
                print(
                    f"{policy.name}: BCT={result['bct_steps']} "
                    f"preemptions={result['preemptions']} ",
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
