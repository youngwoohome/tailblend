# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYZER = ROOT / "scripts" / "14_analyze_online_slo.py"


class OnlineAnalysisTest(unittest.TestCase):
    def test_analyzes_complete_paired_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            result_base = Path(directory)
            repeat = result_base / "repeat_01"
            repeat.mkdir()
            (repeat / "calibration_serial_fcfs.json").write_text(
                json.dumps({"metrics": {"p90_request_e2e_s": 10.0}})
            )
            (repeat / "calibration_serial_fcfs.parents.csv").write_text(
                "request_id,e2e_s\nr0,10.0\n"
            )
            (repeat / "calibration_saturation_fcfs.json").write_text("{}")

            for load in ("070", "090", "110"):
                for mode in ("fcfs", "adaptive_width_fcfs"):
                    path = repeat / f"load_{load}_{mode}.json"
                    path.write_text(
                        json.dumps(
                            {
                                "config": {"arrival_rate_requests_s": 0.01},
                                "metrics": {
                                    "bct_s": 100.0,
                                    "arrival_span_s": 80.0,
                                    "length_mismatches": 0,
                                },
                                "scheduler_telemetry": {
                                    "cumulative_preemptions": 0,
                                    "cumulative_preempted_computed_tokens": 0,
                                    "cumulative_preempted_output_tokens": 0,
                                    "max_kv_cache_usage": 0.9,
                                    "pressure_active_steps": 1,
                                    "pressure_active_fraction": 0.1,
                                },
                                "gpu_telemetry": {"mean_gpu_util_pct": 50.0},
                                "parent_order_sha256": "same-parent-order",
                                "arrival_schedule_sha256": f"same-arrivals-{load}",
                            }
                        )
                    )
                    with path.with_suffix(".parents.csv").open(
                        "w", newline="", encoding="utf-8"
                    ) as handle:
                        writer = csv.DictWriter(
                            handle,
                            fieldnames=("request_id", "e2e_s"),
                        )
                        writer.writeheader()
                        writer.writerows(
                            (
                                {"request_id": "r0", "e2e_s": 8.0},
                                {"request_id": "r1", "e2e_s": 12.0},
                            )
                        )

            completed = subprocess.run(
                [sys.executable, str(ANALYZER), "--result-base", str(result_base)],
                check=True,
                capture_output=True,
                text=True,
            )
            analysis = json.loads(completed.stdout)

        self.assertEqual(analysis["complete_repeats"], 1)
        self.assertTrue(analysis["all_lengths_match"])
        self.assertEqual(analysis["decision"], "increase_offered_load_range")


if __name__ == "__main__":
    unittest.main()
