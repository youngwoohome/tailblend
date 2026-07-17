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
ANALYZER = ROOT / "scripts" / "46_analyze_steady_pressure_calibration.py"
SPEC = importlib.util.spec_from_file_location("steady_pressure_analysis", ANALYZER)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class SteadyPressureAnalysisTest(unittest.TestCase):
    def test_summarize_uses_only_measurement_window(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fcfs.json"
            path.write_text(
                json.dumps(
                    {
                        "length_mismatches": {},
                        "config": {
                            "arrival_rate_requests_s": 0.04,
                            "arrival_parent_count": 72,
                        },
                        "scheduler_telemetry": {"cumulative_preemptions": 3},
                    }
                ),
                encoding="utf-8",
            )
            with path.with_suffix(".scheduler.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=("elapsed_s", "kv_cache_usage", "waiting", "running"),
                )
                writer.writeheader()
                writer.writerows(
                    (
                        {
                            "elapsed_s": 100,
                            "kv_cache_usage": 0.1,
                            "waiting": 0,
                            "running": 10,
                        },
                        {
                            "elapsed_s": 400,
                            "kv_cache_usage": 0.8,
                            "waiting": 2,
                            "running": 300,
                        },
                        {
                            "elapsed_s": 800,
                            "kv_cache_usage": 0.9,
                            "waiting": 6,
                            "running": 400,
                        },
                        {
                            "elapsed_s": 1900,
                            "kv_cache_usage": 1.0,
                            "waiting": 10,
                            "running": 512,
                        },
                    )
                )

            summary = MODULE.summarize(path, warmup_s=300, measurement_end_s=1800)

        self.assertEqual(summary["samples"], 2)
        self.assertAlmostEqual(summary["mean_kv"], 0.85)
        self.assertEqual(summary["max_kv"], 0.9)
        self.assertEqual(summary["waiting_growth_second_half"], 4.0)
        self.assertEqual(summary["preemptions"], 3)


if __name__ == "__main__":
    unittest.main()
