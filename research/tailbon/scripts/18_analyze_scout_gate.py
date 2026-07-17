#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

TARGETS = [
    "heldout_mean_length_fraction",
    "heldout_p90_length_fraction",
    "heldout_cap_fraction",
    "heldout_survive_1024_fraction",
    "heldout_survive_2048_fraction",
    "heldout_survive_4096_fraction",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--feature-set", default="all_dataset")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    raw = json.loads(args.summary.read_text())
    rows = []
    for config, feature_results in raw["results"].items():
        if args.feature_set not in feature_results:
            raise ValueError(f"Missing feature set {args.feature_set} in {config}")
        payload = feature_results[args.feature_set]
        metrics = payload["metrics"]
        scout_count, warmup = _parse_config(config)
        strict_improvements = [
            metrics[target]["dataset_baseline_mae_improvement"] for target in TARGETS
        ]
        macro_spearman = [
            metrics[target]["macro_dataset_spearman"] for target in TARGETS
        ]
        rows.append(
            {
                "config": config,
                "scout_count": scout_count,
                "warmup_tokens": warmup,
                "probe_tokens_per_parent": scout_count * warmup,
                "mean_strict_mae_improvement": statistics.mean(strict_improvements),
                "mean_macro_dataset_spearman": statistics.mean(macro_spearman),
                "targets": {
                    target: {
                        "strict_mae_improvement": metrics[target][
                            "dataset_baseline_mae_improvement"
                        ],
                        "macro_dataset_spearman": metrics[target][
                            "macro_dataset_spearman"
                        ],
                    }
                    for target in TARGETS
                },
            }
        )
    ranked = sorted(
        rows,
        key=lambda row: (
            -row["mean_strict_mae_improvement"],
            row["probe_tokens_per_parent"],
        ),
    )
    best = ranked[0]
    if (
        best["mean_strict_mae_improvement"] >= 0.10
        and best["mean_macro_dataset_spearman"] >= 0.30
    ):
        decision = "proceed_as_primary_progressive_admission_signal"
    elif best["mean_strict_mae_improvement"] >= 0.03:
        decision = "test_only_as_auxiliary_admission_signal"
    else:
        decision = "reject_scout_prediction_for_runtime_scheduling"
    analysis = {
        "format": "tailbon_scout_gate_analysis_v1",
        "source": str(args.summary),
        "feature_set": args.feature_set,
        "decision": decision,
        "best": best,
        "ranked": ranked,
        "criteria": {
            "primary_min_mean_strict_mae_improvement": 0.10,
            "primary_min_mean_macro_dataset_spearman": 0.30,
            "auxiliary_min_mean_strict_mae_improvement": 0.03,
        },
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


def _parse_config(config: str) -> tuple[int, int]:
    left, right = config.split("_")
    return int(left.removeprefix("k")), int(right.removeprefix("w"))


if __name__ == "__main__":
    main()
