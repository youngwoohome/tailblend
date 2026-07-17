# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tailbon.trace import (
    TraceCheckpoint,
    TraceDataset,
    TraceGroup,
    TraceSample,
)
from tailbon.training import train_pairwise_ranker


def make_ranking_trace() -> TraceDataset:
    groups = []
    order = 0
    for group_index in range(20):
        samples = []
        for sample_id, length in enumerate((2, 4, 8)):
            samples.append(
                TraceSample(
                    dataset="ranking",
                    group_id=f"ranking:{group_index}",
                    request_index=group_index,
                    sample_id=sample_id,
                    order=order,
                    seed=order,
                    final_length=length,
                    prompt_length=1,
                    finish_reason="stop",
                    checkpoints=(
                        TraceCheckpoint(
                            generated_tokens=1,
                            features={"sample_logprob": float(length)},
                        ),
                    ),
                )
            )
            order += 1
        groups.append(
            TraceGroup(
                group_id=f"ranking:{group_index}",
                dataset="ranking",
                request_index=group_index,
                prompt_sha256=None,
                samples=tuple(samples),
            )
        )
    return TraceDataset(
        path=Path("ranking.json"),
        name="ranking",
        max_tokens=8,
        bon_n=3,
        checkpoint_interval=1,
        groups=tuple(groups),
    )


class PairwiseRankingTest(unittest.TestCase):
    def test_pairwise_ranker_learns_sibling_order(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "ranker.json"
            result = train_pairwise_ranker(
                [make_ranking_trace()],
                output_path=output,
                warmup_tokens=1,
                feature_set="full",
                test_fraction=0.50,
                epochs=10,
                learning_rate=0.05,
            )
            artifact = json.loads(output.read_text())

        self.assertEqual(artifact["format"], "tailbon_linear_pairwise_ranker_v1")
        self.assertGreater(result.test_pairwise_accuracy, 0.99)
        self.assertGreater(result.test_group_hit_at_1, 0.99)
        self.assertGreater(result.test_group_ndcg, 0.99)


if __name__ == "__main__":
    unittest.main()
