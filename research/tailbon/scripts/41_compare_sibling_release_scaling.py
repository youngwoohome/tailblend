#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def mean_normalized_mae(result: dict[str, object], key: str) -> float:
    live_count = result["live_count_at_gate"]
    return statistics.fmean(run[key] / live_count for run in result["runs"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare proportional sibling-release prediction at N=32 and N=64."
    )
    parser.add_argument("--n32", type=Path, required=True)
    parser.add_argument("--n64", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    n32 = load(args.n32)
    n64 = load(args.n64)
    if n32["bon_n"] != 32 or n64["bon_n"] != 64:
        raise ValueError("Expected N=32 and N=64 gate results")
    fraction32 = n32["gate_observed_count"] / n32["bon_n"]
    fraction64 = n64["gate_observed_count"] / n64["bon_n"]
    if not abs(fraction32 - fraction64) < 1e-12:
        raise ValueError("Observed sibling fractions must match")

    n32_normalized = mean_normalized_mae(n32, "learned_mae")
    n64_normalized = mean_normalized_mae(n64, "learned_mae")
    normalized_improvement = (n32_normalized - n64_normalized) / n32_normalized
    capture_delta = (
        n64["aggregate"]["mean_safe_release_capture"]
        - n32["aggregate"]["mean_safe_release_capture"]
    )
    scaling_gate = {
        "n64_multisplit_gate_passed": n64["gate"]["passed"],
        "normalized_mae_improves_by_at_least_10pct": normalized_improvement >= 0.10,
        "safe_release_capture_does_not_drop_more_than_5pct": capture_delta >= -0.05,
    }
    scaling_gate["passed"] = all(scaling_gate.values())
    result = {
        "format": "tailbon_sibling_release_scaling_comparison_v1",
        "observed_fraction": fraction32,
        "n32": {
            "observed_count": n32["gate_observed_count"],
            "live_count": n32["live_count_at_gate"],
            "mean_normalized_global_mae": mean_normalized_mae(n32, "global_mae"),
            "mean_normalized_learned_mae": n32_normalized,
            "mean_mae_reduction_vs_global": n32["aggregate"][
                "mean_mae_reduction_vs_global"
            ],
            "mean_safe_release_capture": n32["aggregate"]["mean_safe_release_capture"],
        },
        "n64": {
            "observed_count": n64["gate_observed_count"],
            "live_count": n64["live_count_at_gate"],
            "mean_normalized_global_mae": mean_normalized_mae(n64, "global_mae"),
            "mean_normalized_learned_mae": n64_normalized,
            "mean_mae_reduction_vs_global": n64["aggregate"][
                "mean_mae_reduction_vs_global"
            ],
            "mean_safe_release_capture": n64["aggregate"]["mean_safe_release_capture"],
        },
        "n32_to_n64": {
            "normalized_learned_mae_improvement": normalized_improvement,
            "safe_release_capture_delta": capture_delta,
        },
        "scaling_gate": scaling_gate,
        "decision": (
            "supports_more_siblings_improve_release_prediction"
            if scaling_gate["passed"]
            else "does_not_support_n64_scaling_claim"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
