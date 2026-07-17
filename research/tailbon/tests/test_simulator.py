# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import unittest
from pathlib import Path

from tailbon.memory_scheduler import MemoryFCFSPolicy, MemoryOracleLPTPolicy
from tailbon.memory_simulator import MemorySimulationConfig, run_memory_simulation
from tailbon.scheduler import FCFSScheduler, OracleLongestRemainingScheduler
from tailbon.simulator import SimulationConfig, run_simulation
from tailbon.trace import TraceDataset, TraceGroup, TraceSample


def make_trace(lengths: list[int]) -> TraceDataset:
    samples = tuple(
        TraceSample(
            dataset="synthetic",
            group_id="synthetic:0",
            request_index=0,
            sample_id=index,
            order=index,
            seed=index,
            final_length=length,
            prompt_length=1,
            finish_reason="stop",
            checkpoints=(),
        )
        for index, length in enumerate(lengths)
    )
    return TraceDataset(
        path=Path("synthetic.json"),
        name="synthetic",
        max_tokens=max(lengths),
        bon_n=len(lengths),
        checkpoint_interval=0,
        groups=(
            TraceGroup(
                group_id="synthetic:0",
                dataset="synthetic",
                request_index=0,
                prompt_sha256=None,
                samples=samples,
            ),
        ),
    )


class SimulatorTest(unittest.TestCase):
    def test_oracle_closes_fcfs_tail_gap(self):
        trace = make_trace([1, 1, 1, 10])
        config = SimulationConfig(
            batch_size=2,
            decision_quantum=1,
            low_occupancy_threshold=2,
        )
        fcfs = run_simulation([trace], FCFSScheduler(), config)
        oracle = run_simulation([trace], OracleLongestRemainingScheduler(), config)

        self.assertEqual(fcfs.bct_steps, 11)
        self.assertEqual(oracle.bct_steps, 10)
        self.assertEqual(oracle.ideal_bct_lower_bound, 10)
        self.assertLess(oracle.low_occupancy_fraction, fcfs.low_occupancy_fraction)

    def test_total_work_is_preserved(self):
        trace = make_trace([3, 5, 7])
        result = run_simulation(
            [trace],
            OracleLongestRemainingScheduler(),
            SimulationConfig(batch_size=2, decision_quantum=2),
        )
        self.assertEqual(result.total_generated_tokens, 15)
        self.assertAlmostEqual(
            result.average_active_sequences * result.bct_steps,
            15,
        )

    def test_memory_oracle_starts_straggler_early(self):
        trace = make_trace([1, 1, 1, 10])
        config = MemorySimulationConfig(
            target_batch_size=2,
            max_resident_samples=4,
            kv_budget_tokens=100,
            decision_quantum=1,
            dynamic_width=False,
            min_batch_size=1,
        )
        fcfs = run_memory_simulation([trace], MemoryFCFSPolicy(), config)
        oracle = run_memory_simulation([trace], MemoryOracleLPTPolicy(), config)

        self.assertEqual(fcfs.output_tokens, oracle.output_tokens)
        self.assertEqual(fcfs.preemptions, 0)
        self.assertEqual(oracle.preemptions, 0)
        self.assertLess(oracle.bct_steps, fcfs.bct_steps)

    def test_dynamic_width_can_avoid_recompute(self):
        trace = make_trace([4, 5, 8, 10])
        common = dict(
            target_batch_size=2,
            max_resident_samples=4,
            kv_budget_tokens=12,
            decision_quantum=1,
            min_batch_size=1,
            kv_high_watermark=0.60,
            kv_critical_watermark=0.80,
        )
        static = run_memory_simulation(
            [trace],
            MemoryFCFSPolicy(),
            MemorySimulationConfig(dynamic_width=False, **common),
        )
        dynamic = run_memory_simulation(
            [trace],
            MemoryFCFSPolicy(),
            MemorySimulationConfig(dynamic_width=True, **common),
        )

        self.assertGreater(static.preemptions, 0)
        self.assertEqual(dynamic.preemptions, 0)
        self.assertEqual(dynamic.recompute_tokens, 0)
        self.assertLessEqual(dynamic.max_kv_usage, 1.0)


if __name__ == "__main__":
    unittest.main()
