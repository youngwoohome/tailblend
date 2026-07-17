# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from benchmarks.tail_blend_scheduler_replay import (
    BatchReplay,
    ReplayBranch,
    ReplayConfig,
    ReplayParent,
    fresh_parents,
    select_best_width_rows,
)


def make_parents(lengths: list[list[int]]) -> list[ReplayParent]:
    parents: list[ReplayParent] = []
    trace_order = 0
    for request_index, parent_lengths in enumerate(lengths):
        request_id = f"parent-{request_index}"
        parent = ReplayParent(request_id=request_id, request_index=request_index)
        for branch_index, target_tokens in enumerate(parent_lengths):
            parent.branches.append(
                ReplayBranch(
                    request_id=request_id,
                    request_index=request_index,
                    branch_index=branch_index,
                    target_tokens=target_tokens,
                    prompt_tokens=1,
                    trace_order=trace_order,
                )
            )
            trace_order += 1
        parents.append(parent)
    return parents


def config(policy: str, capacity: int, width: int = 2) -> ReplayConfig:
    return ReplayConfig(
        policy=policy,
        kv_capacity_tokens=capacity,
        max_active_width=width,
        max_output_tokens=16,
        step_base_ms=1.0,
        step_per_seq_ms=0.0,
        step_context_ms_per_1k=0.0,
        prompt_chars_per_token=4.0,
        max_steps=10_000,
    )


def test_oracle_lpt_reduces_batch_completion_for_two_lanes() -> None:
    parents = make_parents([[8], [7], [5], [4], [6]])
    static = BatchReplay(fresh_parents(parents), config("static", 34)).run()
    oracle = BatchReplay(fresh_parents(parents), config("oracle_lpt", 34)).run()

    assert oracle["bct_s"] < static["bct_s"]
    assert oracle["preemption_count"] == 0


def test_oracle_joint_finishes_short_parent_earlier() -> None:
    parents = make_parents([[8, 8], [2, 2]])
    lpt = BatchReplay(fresh_parents(parents), config("oracle_lpt", 20)).run()
    joint = BatchReplay(fresh_parents(parents), config("oracle_joint", 20)).run()

    assert joint["mean_parent_completion_s"] < lpt["mean_parent_completion_s"]


def test_eager_records_eviction_and_recompute() -> None:
    parents = make_parents([[8, 8, 8]])
    metrics = BatchReplay(
        fresh_parents(parents), config("eager", capacity=12, width=3)
    ).run()

    assert metrics["preemption_count"] > 0
    assert metrics["recomputed_tokens"] > 0


def test_predicted_lpt_matches_oracle_with_perfect_scores() -> None:
    parents = make_parents([[8], [7], [5], [4], [6]])
    for parent in parents:
        for branch in parent.branches:
            branch.predicted_tail_score = float(branch.target_tokens)
    oracle = BatchReplay(fresh_parents(parents), config("oracle_lpt", 34)).run()
    predicted = BatchReplay(fresh_parents(parents), config("predicted_lpt", 34)).run()

    assert predicted["bct_s"] == oracle["bct_s"]


def test_select_best_width_rows_uses_lowest_bct() -> None:
    rows = [
        {
            "dataset": "d",
            "kv_capacity_tokens": 100,
            "policy": "static",
            "max_active_width": 4,
            "bct_s": 10.0,
            "mean_parent_completion_s": 8.0,
        },
        {
            "dataset": "d",
            "kv_capacity_tokens": 100,
            "policy": "static",
            "max_active_width": 8,
            "bct_s": 9.0,
            "mean_parent_completion_s": 8.5,
        },
        {
            "dataset": "d",
            "kv_capacity_tokens": 100,
            "policy": "oracle_lpt",
            "max_active_width": 8,
            "bct_s": 7.0,
            "mean_parent_completion_s": 9.0,
        },
    ]

    best = select_best_width_rows(rows)
    static = next(row for row in best if row["policy"] == "static")
    oracle = next(row for row in best if row["policy"] == "oracle_lpt")
    assert static["max_active_width"] == 8
    assert oracle["bct_vs_best_static_pct"] < 0.0
