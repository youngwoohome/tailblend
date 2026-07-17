#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare scheduler-visible and logit-assisted remaining-lifetime models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODELS = ("position", "bon", "branch", "branch_bon")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    paths = {
        "position": args.result_root
        / "remaining_predictor_boundary_n16_position_v1/summary.json",
        "bon": args.result_root
        / "remaining_predictor_boundary_n16_bon_v1/summary.json",
        "branch": args.result_root
        / "remaining_predictor_boundary_n16_branch_v1/summary.json",
        "branch_bon": args.result_root
        / "remaining_predictor_boundary_n16_v1/summary.json",
    }
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise RuntimeError(f"Missing predictor results: {', '.join(missing)}")

    results = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in paths.items()
    }
    comparison = {}
    for name in MODELS:
        payload = results[name]
        ranking = payload["test_ranking"]
        safe = payload["safe_operating_points"]
        comparison[name] = {
            "roc_auc": ranking["roc_auc"],
            "pr_auc": ranking["pr_auc"],
            "positive_fraction": ranking["positive_fraction"],
            "safe_90_test_coverage": safe["0.9"]["test"]["coverage"],
            "safe_90_test_precision": safe["0.9"]["test"]["precision"],
            "safe_95_test_coverage": safe["0.95"]["test"]["coverage"],
            "safe_95_test_precision": safe["0.95"]["test"]["precision"],
            "pr_auc_after_4_finished_siblings": payload[
                "test_by_min_finished_siblings"
            ]["4"]["pr_auc"],
        }

    sibling_incremental_pr_auc = (
        comparison["branch_bon"]["pr_auc"] - comparison["branch"]["pr_auc"]
    )
    sibling_incremental_pr_auc_after_4 = (
        comparison["branch_bon"]["pr_auc_after_4_finished_siblings"]
        - comparison["branch"]["pr_auc_after_4_finished_siblings"]
    )
    deployable_pr_lift = comparison["bon"]["pr_auc"] - comparison["position"]["pr_auc"]
    if comparison["branch_bon"]["safe_95_test_coverage"] > 0.0:
        decision = "eligible_for_hard_release_credit"
    elif (
        comparison["branch_bon"]["pr_auc"]
        >= 5.0 * comparison["branch_bon"]["positive_fraction"]
    ):
        decision = "ranking_or_probabilistic_credit_only"
    else:
        decision = "do_not_integrate_predictor"

    analysis = {
        "decision": decision,
        "comparison": comparison,
        "sibling_incremental_pr_auc_over_branch": sibling_incremental_pr_auc,
        "sibling_incremental_pr_auc_over_branch_after_4_finished": (
            sibling_incremental_pr_auc_after_4
        ),
        "deployable_bon_pr_auc_lift_over_position": deployable_pr_lift,
        "hard_release_gate": (
            "Validation threshold must have a 95% Wilson lower precision bound; "
            "test coverage must remain nonzero."
        ),
    }
    output = args.output or args.result_root / "remaining_predictor_analysis.json"
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
