# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import unittest
from pathlib import Path

from tailbon.predictor_gate import (
    build_horizon_examples,
    build_last_sibling_examples,
    choose_f1_threshold,
    expected_remaining_from_curve,
    monotonic_finish_probabilities,
    split_name,
)
from tailbon.trace import (
    TraceCheckpoint,
    TraceDataset,
    TraceGroup,
    TraceSample,
)


def make_trace(*, censored: bool) -> TraceDataset:
    sample = TraceSample(
        dataset="tiny",
        group_id="tiny:0",
        request_index=0,
        sample_id=0,
        order=0,
        seed=0,
        final_length=256,
        prompt_length=16,
        finish_reason="length" if censored else "stop",
        checkpoints=(
            TraceCheckpoint(
                generated_tokens=128,
                features={"sample_logprob": -0.5},
            ),
        ),
    )
    return TraceDataset(
        path=Path("tiny.json"),
        name="tiny",
        max_tokens=256,
        bon_n=1,
        checkpoint_interval=128,
        groups=(
            TraceGroup(
                group_id="tiny:0",
                dataset="tiny",
                request_index=0,
                prompt_sha256="same-prompt",
                samples=(sample,),
            ),
        ),
    )


class PredictorGateTest(unittest.TestCase):
    def test_censored_label_is_kept_only_when_outcome_is_observed(self):
        trace = make_trace(censored=True)
        rows, stats = build_horizon_examples(
            [trace], horizon=64, feature_names=["generated_tokens"]
        )
        self.assertEqual([row.label for row in rows], [0])
        self.assertEqual(stats["ambiguous_censored_rows"], 0)

        rows, stats = build_horizon_examples(
            [trace], horizon=128, feature_names=["generated_tokens"]
        )
        self.assertEqual(rows, [])
        self.assertEqual(stats["ambiguous_censored_rows"], 1)

    def test_natural_completion_produces_positive_label(self):
        rows, _ = build_horizon_examples(
            [make_trace(censored=False)],
            horizon=128,
            feature_names=["generated_tokens", "prompt_token_count"],
        )
        self.assertEqual(rows[0].label, 1)
        self.assertEqual(rows[0].features, (128.0, 16.0))

    def test_same_prompt_always_uses_same_split(self):
        self.assertEqual(split_name("prompt", seed=3), split_name("prompt", seed=3))
        self.assertIn(split_name("prompt", seed=3), {"train", "validation", "test"})

    def test_f1_threshold_uses_validation_scores(self):
        threshold = choose_f1_threshold([0, 0, 1, 1], [0.1, 0.2, 0.7, 0.8])
        self.assertGreater(threshold, 0.2)
        self.assertLessEqual(threshold, 0.7)

    def test_bon_relative_rank_and_last_sibling_label(self):
        base = make_trace(censored=False)
        first = base.groups[0].samples[0]
        second = TraceSample(
            dataset="tiny",
            group_id="tiny:0",
            request_index=0,
            sample_id=1,
            order=1,
            seed=1,
            final_length=192,
            prompt_length=16,
            finish_reason="stop",
            checkpoints=(
                TraceCheckpoint(
                    generated_tokens=128,
                    features={"sample_logprob": -0.1},
                ),
            ),
        )
        first = TraceSample(
            **{
                **first.__dict__,
                "checkpoints": (
                    TraceCheckpoint(
                        generated_tokens=128,
                        features={"sample_logprob": -0.9},
                    ),
                ),
            }
        )
        trace = TraceDataset(
            path=base.path,
            name=base.name,
            max_tokens=base.max_tokens,
            bon_n=2,
            checkpoint_interval=128,
            groups=(
                TraceGroup(
                    group_id="tiny:0",
                    dataset="tiny",
                    request_index=0,
                    prompt_sha256="same-prompt",
                    samples=(first, second),
                ),
            ),
        )
        feature = "bon_sample_logprob_rank_fraction"
        rows, _ = build_horizon_examples([trace], horizon=32, feature_names=[feature])
        self.assertEqual([row.features[0] for row in rows], [0.0, 1.0])

        rows, _ = build_last_sibling_examples([trace], feature_names=[feature])
        self.assertEqual([row.label for row in rows], [1, 0])

    def test_survival_curve_projection_is_monotonic(self):
        projected = monotonic_finish_probabilities([0.2, 0.8, 0.6, 0.9])
        self.assertEqual(projected, [0.2, 0.7, 0.7, 0.9])
        self.assertTrue(
            all(left <= right for left, right in zip(projected, projected[1:]))
        )
        expected = expected_remaining_from_curve([10, 20], [0.2, 0.8])
        self.assertAlmostEqual(expected, 14.0)


if __name__ == "__main__":
    unittest.main()
