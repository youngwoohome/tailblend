# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import unittest
from dataclasses import dataclass

from tailbon.online import (
    balanced_seeded_order,
    poisson_arrival_offsets,
    poisson_arrival_offsets_for_duration,
    slo_attainment_and_goodput,
)


@dataclass(frozen=True)
class Item:
    dataset: str
    index: int


class OnlineWorkloadTest(unittest.TestCase):
    def test_poisson_offsets_are_deterministic_and_monotonic(self):
        first = poisson_arrival_offsets(8, rate=0.25, seed=7)
        second = poisson_arrival_offsets(8, rate=0.25, seed=7)

        self.assertEqual(first, second)
        self.assertEqual(first[0], 0.0)
        self.assertTrue(all(left < right for left, right in zip(first, first[1:])))

    def test_poisson_offsets_reject_nonpositive_rate(self):
        with self.assertRaises(ValueError):
            poisson_arrival_offsets(2, rate=0.0, seed=0)

    def test_duration_poisson_offsets_are_bounded_and_deterministic(self):
        first = poisson_arrival_offsets_for_duration(10.0, rate=2.0, seed=7)
        second = poisson_arrival_offsets_for_duration(10.0, rate=2.0, seed=7)

        self.assertEqual(first, second)
        self.assertEqual(first[0], 0.0)
        self.assertTrue(all(offset < 10.0 for offset in first))
        self.assertTrue(all(left < right for left, right in zip(first, first[1:])))

    def test_duration_poisson_offsets_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            poisson_arrival_offsets_for_duration(0.0, rate=1.0, seed=0)
        with self.assertRaises(ValueError):
            poisson_arrival_offsets_for_duration(1.0, rate=0.0, seed=0)

    def test_balanced_order_interleaves_datasets(self):
        items = [
            Item(dataset=dataset, index=index)
            for dataset in ("a", "b", "c", "d")
            for index in range(3)
        ]
        ordered = balanced_seeded_order(
            items,
            key=lambda item: item.dataset,
            seed=11,
        )

        self.assertEqual(set(ordered), set(items))
        for start in range(0, len(ordered), 4):
            self.assertEqual(
                len({item.dataset for item in ordered[start : start + 4]}),
                4,
            )
        self.assertEqual(
            ordered,
            balanced_seeded_order(
                items,
                key=lambda item: item.dataset,
                seed=11,
            ),
        )

    def test_slo_attainment_and_goodput(self):
        completed, attainment, goodput = slo_attainment_and_goodput(
            [1.0, 2.0, 4.0, 8.0],
            duration_seconds=10.0,
            deadline_seconds=4.0,
        )

        self.assertEqual(completed, 3)
        self.assertEqual(attainment, 0.75)
        self.assertEqual(goodput, 0.3)


if __name__ == "__main__":
    unittest.main()
