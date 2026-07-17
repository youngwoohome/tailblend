#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tailbon.predictor_gate import FEATURE_SETS, run_predictor_gate
from tailbon.trace import load_trace_root


def _comma_separated_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


def _comma_separated_strings(value: str) -> list[str]:
    return [item for item in value.split(",") if item]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run censor-aware finish-within-H predictor ablations."
    )
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--horizons",
        type=_comma_separated_ints,
        default=[128, 256, 544, 1024, 2048, 4096],
    )
    parser.add_argument(
        "--feature-sets",
        type=_comma_separated_strings,
        default=["position", "branch", "bon", "bon_relative", "branch_bon"],
        help=f"Comma-separated subset of: {','.join(FEATURE_SETS)}",
    )
    parser.add_argument("--include-last-sibling", action="store_true")
    parser.add_argument("--min-checkpoint-tokens", type=int, default=128)
    parser.add_argument("--checkpoint-stride", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    summary = run_predictor_gate(
        load_trace_root(args.trace_root),
        output_dir=args.output_dir,
        horizons=args.horizons,
        feature_sets=args.feature_sets,
        min_checkpoint_tokens=args.min_checkpoint_tokens,
        checkpoint_stride=args.checkpoint_stride,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
        include_last_sibling=args.include_last_sibling,
    )
    compact = {
        horizon: {
            feature_set: {
                "test_examples": payload["test"]["examples"],
                "positive_fraction": payload["test"]["positive_fraction"],
                "roc_auc": payload["test"]["roc_auc"],
                "pr_auc": payload["test"]["pr_auc"],
                "baseline_pr_auc": payload["test_baseline"]["pr_auc"],
                "brier_score": payload["test"]["brier_score"],
                "group_hit_at_1": payload["test"]["group_hit_at_1"],
            }
            for feature_set, payload in feature_results.items()
        }
        for horizon, feature_results in summary["results"].items()
    }
    print(json.dumps(compact, indent=2, sort_keys=True))
    if args.include_last_sibling:
        last_compact = {
            feature_set: {
                "test_examples": payload["test"]["examples"],
                "positive_fraction": payload["test"]["positive_fraction"],
                "roc_auc": payload["test"]["roc_auc"],
                "pr_auc": payload["test"]["pr_auc"],
                "baseline_pr_auc": payload["test_baseline"]["pr_auc"],
                "group_hit_at_1": payload["test"]["group_hit_at_1"],
            }
            for feature_set, payload in summary["last_sibling"].items()
        }
        print("Last-sibling target:")
        print(json.dumps(last_compact, indent=2, sort_keys=True))
    print(f"Full results: {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
