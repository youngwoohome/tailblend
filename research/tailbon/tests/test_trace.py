# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tailbon.trace import load_trace_file


class TraceLoaderTest(unittest.TestCase):
    def test_loads_checkpoint_and_censoring(self):
        raw = {
            "complete": True,
            "completed_branches": 1,
            "metadata": {
                "dataset": "tiny",
                "max_tokens": 128,
                "generated_bon": 1,
                "feature_collection": {"checkpoint_interval": 64},
            },
            "requests": [
                {
                    "request_index": 0,
                    "branches": [
                        {
                            "index": 0,
                            "seed": 123,
                            "target_tokens": 128,
                            "finish_reason": "length",
                            "prompt": {"token_count": 7},
                            "checkpoints": [
                                {
                                    "generated_tokens": 64,
                                    "sample_logprob": -0.5,
                                    "parent_state": {"live_branch_count": 1},
                                }
                            ],
                        }
                    ],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny_seed0_bon1.json"
            path.write_text(json.dumps(raw))
            trace = load_trace_file(path)

        sample = trace.samples[0]
        self.assertTrue(sample.censored)
        self.assertEqual(sample.seed, 123)
        self.assertEqual(sample.prompt_length, 7)
        checkpoint = sample.checkpoint_at_or_before(100)
        self.assertIsNotNone(checkpoint)
        self.assertEqual(checkpoint.features["live_branch_count"], 1)


if __name__ == "__main__":
    unittest.main()
