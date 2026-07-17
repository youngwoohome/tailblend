#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from tailbon.metrics import percentile
from tailbon.predictor import HeuristicTailPredictor, LinearTailPredictor
from tailbon.scheduler import (
    FCFSScheduler,
    OracleLongestFirstScheduler,
    OracleLongestRemainingScheduler,
    RandomStaticScheduler,
    TailAwareScheduler,
)
from tailbon.simulator import SimulationConfig, run_simulation
from tailbon.trace import load_trace_root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--decision-quantum", type=int, default=16)
    parser.add_argument("--warmup-tokens", type=int, default=128)
    parser.add_argument("--max-groups-per-dataset", type=int)
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["fcfs", "random", "oracle_lpt", "oracle_lrtf", "heuristic"],
    )
    args = parser.parse_args()

    traces = load_trace_root(args.trace_root)
    lengths = [sample.final_length for trace in traces for sample in trace.samples]
    heuristic = HeuristicTailPredictor(
        global_median_length=statistics.median(lengths),
        global_p90_length=percentile(lengths, 0.90),
    )
    schedulers = {
        "fcfs": FCFSScheduler(),
        "random": RandomStaticScheduler(),
        "oracle_lpt": OracleLongestFirstScheduler(),
        "oracle_lrtf": OracleLongestRemainingScheduler(),
        "heuristic": TailAwareScheduler(
            predictor=heuristic,
            warmup_tokens=args.warmup_tokens,
            name="heuristic_tail_aware",
        ),
    }
    if args.model:
        schedulers["learned"] = TailAwareScheduler(
            predictor=LinearTailPredictor.load(args.model),
            warmup_tokens=args.warmup_tokens,
            name="learned_tail_aware",
            cache_by_checkpoint=True,
        )

    config = SimulationConfig(
        batch_size=args.batch_size,
        decision_quantum=args.decision_quantum,
        max_groups_per_dataset=args.max_groups_per_dataset,
    )
    results = []
    for name in args.policies:
        if name not in schedulers:
            raise ValueError(f"Unknown or unavailable policy: {name}")
        result = run_simulation(traces, schedulers[name], config).to_dict()
        results.append(result)
        print(
            f"{result['policy']}: BCT={result['bct_steps']} "
            f"gap={result['tail_gap_steps']} util={result['utilization_proxy']:.4f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
