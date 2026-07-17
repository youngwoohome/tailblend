#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tailbon.scout_gate import FEATURE_SETS, run_scout_gate
from tailbon.trace import load_trace_root


def _ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


def _strings(value: str) -> list[str]:
    return [item for item in value.split(",") if item]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate progressive BoN scout features on held-out siblings."
    )
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scout-counts", type=_ints, default=[2, 4, 8])
    parser.add_argument("--warmup-tokens", type=_ints, default=[128, 256, 512])
    parser.add_argument(
        "--feature-sets",
        type=_strings,
        default=["prompt", "outcome", "confidence", "all"],
        help=f"Comma-separated subset of: {','.join(FEATURE_SETS)}",
    )
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    summary = run_scout_gate(
        load_trace_root(args.trace_root),
        output_dir=args.output_dir,
        scout_counts=args.scout_counts,
        warmup_tokens=args.warmup_tokens,
        feature_sets=args.feature_sets,
        repeats=args.repeats,
        ridge=args.ridge,
        seed=args.seed,
    )
    compact = {}
    for config, feature_results in summary["results"].items():
        compact[config] = {}
        for feature_set, payload in feature_results.items():
            compact[config][feature_set] = {
                target: {
                    "mae_improvement": metrics["mae_improvement"],
                    "dataset_baseline_mae_improvement": metrics[
                        "dataset_baseline_mae_improvement"
                    ],
                    "spearman": metrics["spearman"],
                    "macro_dataset_spearman": metrics["macro_dataset_spearman"],
                    "top_quartile_precision": metrics["top_quartile_precision"],
                }
                for target, metrics in payload["metrics"].items()
            }
    print(json.dumps(compact, indent=2, sort_keys=True))
    print(f"Full results: {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
