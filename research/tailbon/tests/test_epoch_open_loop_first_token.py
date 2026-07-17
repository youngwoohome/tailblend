# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYZER = ROOT / "scripts" / "45_analyze_epoch_open_loop_first_token.py"
SPEC = importlib.util.spec_from_file_location("epoch_first_token_analysis", ANALYZER)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class EpochFirstTokenAnalysisTest(unittest.TestCase):
    def test_parent_slo_uses_first_branch_ttft_and_parent_p99_tpot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            path.write_text(
                json.dumps(
                    {
                        "length_mismatches": {},
                        "config": {"arrival_rate_requests_s": 0.01},
                        "metrics": {"bct_s": 100.0},
                        "scheduler_telemetry": {},
                        "parent_order_sha256": "parents",
                        "arrival_schedule_sha256": "arrivals",
                    }
                ),
                encoding="utf-8",
            )
            with path.with_suffix(".branches.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "parent_request_id",
                        "ttft_s",
                        "tpot_s",
                        "target_tokens",
                    ),
                )
                writer.writeheader()
                writer.writerows(
                    (
                        {
                            "parent_request_id": "p0",
                            "ttft_s": 1.0,
                            "tpot_s": 0.02,
                            "target_tokens": 100,
                        },
                        {
                            "parent_request_id": "p0",
                            "ttft_s": 4.0,
                            "tpot_s": 0.03,
                            "target_tokens": 200,
                        },
                        {
                            "parent_request_id": "p1",
                            "ttft_s": 5.0,
                            "tpot_s": 0.02,
                            "target_tokens": 300,
                        },
                        {
                            "parent_request_id": "p1",
                            "ttft_s": 6.0,
                            "tpot_s": 0.02,
                            "target_tokens": 400,
                        },
                    )
                )

            summary = MODULE.summarize(path, ttft_slo=3.0, tpot_slo=0.05)

        self.assertEqual(summary["parent_slo_attainment"], 0.5)
        self.assertEqual(summary["user_goodput_tokens_s"], 3.0)
        self.assertEqual(summary["branch_slo_attainment"], 0.25)
        self.assertEqual(summary["branch_goodput_tokens_s"], 1.0)


if __name__ == "__main__":
    unittest.main()
