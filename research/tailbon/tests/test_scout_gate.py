# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import unittest
from pathlib import Path

from tailbon.scout_gate import (
    ALL_FEATURES,
    TARGET_NAMES,
    build_scout_examples,
    evaluate_regression,
    fit_multi_output_ridge,
)
from tailbon.trace import TraceCheckpoint, TraceDataset, TraceGroup, TraceSample


def make_trace() -> TraceDataset:
    samples = []
    for index, length in enumerate((64, 192, 512, 1024)):
        checkpoints = ()
        if length > 128:
            checkpoints = (
                TraceCheckpoint(
                    generated_tokens=128,
                    features={
                        "sample_logprob": -0.1 * index,
                        "top_logprob_entropy": 0.2 * index,
                    },
                ),
            )
        samples.append(
            TraceSample(
                dataset="tiny",
                group_id="tiny:0",
                request_index=0,
                sample_id=index,
                order=index,
                seed=index,
                final_length=length,
                prompt_length=32,
                finish_reason="stop",
                checkpoints=checkpoints,
            )
        )
    return TraceDataset(
        path=Path("tiny.json"),
        name="tiny",
        max_tokens=1024,
        bon_n=4,
        checkpoint_interval=128,
        groups=(
            TraceGroup(
                group_id="tiny:0",
                dataset="tiny",
                request_index=0,
                prompt_sha256="prompt",
                samples=tuple(samples),
            ),
        ),
    )


class ScoutGateTest(unittest.TestCase):
    def test_builds_scout_features_and_heldout_targets(self):
        rows = build_scout_examples(
            [make_trace()],
            scout_count=2,
            warmup_tokens=128,
            repeats=2,
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(rows[0].features), len(ALL_FEATURES))
        self.assertEqual(len(rows[0].targets), len(TARGET_NAMES))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in rows[0].targets))

    def test_multi_output_ridge_fits_correlated_toy_data(self):
        rows = build_scout_examples(
            [make_trace()],
            scout_count=2,
            warmup_tokens=128,
            repeats=20,
            feature_names=["scout_completed_fraction"],
        )
        model = fit_multi_output_ridge(
            rows,
            feature_names=["scout_completed_fraction"],
            ridge=0.1,
        )
        predictions = model.predict(rows)
        metrics = evaluate_regression(
            rows,
            predictions,
            target_index=0,
            baseline=model.target_means[0],
        )
        self.assertEqual(metrics.examples, len(rows))
        self.assertTrue(math_is_finite(metrics.mae))


def math_is_finite(value: float) -> bool:
    return value == value and abs(value) != float("inf")


if __name__ == "__main__":
    unittest.main()
