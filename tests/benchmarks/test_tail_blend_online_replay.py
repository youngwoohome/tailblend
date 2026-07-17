# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from benchmarks.tail_blend_online_replay import (
    OnlineBranch,
    OnlineConfig,
    OnlineParent,
    OnlineTailBlendReplay,
    fresh_parents,
)


def make_parent(
    request_index: int,
    lengths: list[int],
    survival_scores: list[dict[int, float]],
) -> OnlineParent:
    request_id = f"parent-{request_index}"
    return OnlineParent(
        request_id=request_id,
        request_index=request_index,
        branches=[
            OnlineBranch(
                dataset="synthetic",
                request_id=request_id,
                request_index=request_index,
                branch_index=branch_index,
                prompt_tokens=1,
                target_tokens=target_tokens,
                trace_order=request_index * 10 + branch_index,
                survival=survival_scores[branch_index],
            )
            for branch_index, target_tokens in enumerate(lengths)
        ],
    )


def test_online_replay_includes_pilot_and_finishes_all_parents() -> None:
    parents = [
        make_parent(0, [3, 8], [{2: 0.1, 4: 0.0}, {2: 0.9, 4: 0.8}]),
        make_parent(1, [2, 5], [{2: 0.0, 4: 0.0}, {2: 0.7, 4: 0.2}]),
    ]
    config = OnlineConfig(
        kv_capacity_tokens=32,
        max_active_width=4,
        pilot_tokens=2,
        max_output_tokens=8,
        forecast_safety_fraction=1.0,
        survival_quantile=0.9,
        control_interval_tokens=2,
        step_base_ms=1.0,
        step_per_seq_ms=0.1,
        step_context_ms_per_1k=0.0,
        max_steps=1_000,
    )

    metrics = OnlineTailBlendReplay(fresh_parents(parents), [2, 4], config).run()

    assert metrics["num_parents"] == 2
    assert metrics["pilot_decode_tokens"] == 8
    assert metrics["preemption_count"] == 0
    assert metrics["recomputed_tokens"] == 0
    assert metrics["peak_actual_kv_tokens"] <= 32
    assert metrics["bct_s"] > 0.0


def test_survival_quantile_orders_predicted_tail_first_within_parent() -> None:
    parent = make_parent(
        0,
        [6, 6],
        [{2: 0.1, 4: 0.0}, {2: 0.9, 4: 0.8}],
    )
    for branch in parent.branches:
        branch.generated_tokens = 2
        branch.resident = True
    parent.admitted = True
    config = OnlineConfig(
        kv_capacity_tokens=32,
        max_active_width=1,
        pilot_tokens=2,
        max_output_tokens=8,
        forecast_safety_fraction=1.0,
        survival_quantile=0.9,
        control_interval_tokens=2,
        step_base_ms=1.0,
        step_per_seq_ms=0.1,
        step_context_ms_per_1k=0.0,
        max_steps=1_000,
    )
    replay = OnlineTailBlendReplay([parent], [2, 4], config)

    ready = replay._profiled_uncommitted()
    assert ready[0].branch_index == 1


def test_width_is_chosen_from_all_integers_not_a_fixed_grid() -> None:
    scores = [{2: 0.5, 4: 0.1} for _ in range(7)]
    parent = make_parent(0, [8] * 7, scores)
    for branch in parent.branches:
        branch.generated_tokens = 2
        branch.resident = True
    parent.admitted = True
    for branch in parent.branches:
        branch.committed = True
    config = OnlineConfig(
        kv_capacity_tokens=1_000,
        max_active_width=7,
        pilot_tokens=2,
        max_output_tokens=8,
        forecast_safety_fraction=1.0,
        survival_quantile=0.9,
        control_interval_tokens=2,
        step_base_ms=1.0,
        step_per_seq_ms=0.1,
        step_context_ms_per_1k=0.0,
        max_steps=1_000,
    )

    selected = OnlineTailBlendReplay([parent], [2, 4], config)._choose_action()
    assert len(selected) == 7


def test_tight_capacity_uses_waves_without_recomputation() -> None:
    parent = make_parent(
        0,
        [8, 8, 8, 8],
        [{2: 0.5, 4: 0.1} for _ in range(4)],
    )
    config = OnlineConfig(
        kv_capacity_tokens=14,
        max_active_width=4,
        pilot_tokens=2,
        max_output_tokens=8,
        forecast_safety_fraction=1.0,
        survival_quantile=0.9,
        control_interval_tokens=2,
        step_base_ms=1.0,
        step_per_seq_ms=0.1,
        step_context_ms_per_1k=0.0,
        max_steps=1_000,
    )

    metrics = OnlineTailBlendReplay([parent], [2, 4], config).run()
    assert metrics["preemption_count"] == 0
    assert metrics["recomputed_tokens"] == 0
    assert metrics["peak_actual_kv_tokens"] <= 14
