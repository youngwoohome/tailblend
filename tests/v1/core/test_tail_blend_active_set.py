# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

from vllm.v1.core.sched.hybrid_memory_controller import PredictedGroupRelease
from vllm.v1.core.sched.regime_tail_admission import (
    RegimeTailAdmissionController,
)
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.sched.tail_blend_controller import TailBlendController


def make_request(group: str, branch: int, output_tokens: int):
    return SimpleNamespace(
        request_id=f"{group}-{branch}",
        external_req_id=group,
        arrival_time=float(ord(group[-1]) - ord("a")),
        num_output_tokens=output_tokens,
        max_tokens=8192,
        is_decode=True,
        is_finished=lambda: False,
        crosses_boundary=False,
        num_computed_tokens=544,
        num_tokens_with_spec=545,
        num_output_placeholders=0,
    )


def make_scheduler(
    *,
    active_target: int,
    kv_usage: float = 0.0,
    auto_active_set: bool = False,
    active_selection: str = "reactive_tail",
    free_blocks: int = 100,
    width_curve: str = "linear",
    width_trigger: str = "utilization",
    burst_horizon_tokens: int = 32,
    release_quota: float = 0.25,
):
    running = [
        make_request(group, branch, output_tokens=branch)
        for group in ("group-a", "group-b")
        for branch in range(4)
    ]
    return SimpleNamespace(
        running=running,
        requests={request.request_id: request for request in running},
        tail_blend_active_target=active_target,
        tail_blend_auto_active_set=auto_active_set,
        tail_blend_active_selection=active_selection,
        tail_blend_min_active_target=2,
        tail_blend_warmup_tokens=4,
        tail_blend_probe_fraction=0.25,
        tail_blend_parent_locality=True,
        tail_blend_kv_high_watermark=0.85,
        tail_blend_kv_critical_watermark=0.95,
        tail_blend_width_curve=width_curve,
        tail_blend_width_trigger=width_trigger,
        tail_blend_burst_horizon_tokens=burst_horizon_tokens,
        tail_blend_release_quota=release_quota,
        kv_cache_manager=SimpleNamespace(
            usage=kv_usage,
            num_kv_cache_groups=4,
            get_remaining_free_blocks=lambda: free_blocks,
            get_blocks=lambda request_id: SimpleNamespace(blocks=((), (), (), ())),
        ),
        cache_config=SimpleNamespace(block_size=544),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=tuple(
                SimpleNamespace(kv_cache_spec=object()) for _ in range(4)
            )
        ),
        need_mamba_block_aligned_split=True,
        _is_taper_plus_decode_candidate=lambda request: request.is_decode,
        _taper_plus_group_id=lambda request: request.external_req_id,
        _crosses_hybrid_cache_boundary=lambda request: request.crosses_boundary,
    )


def test_active_target_zero_preserves_stock_scheduling():
    controller = TailBlendController(make_scheduler(active_target=0))
    assert controller.plan_admitted_running_req_ids(token_budget=8) is None


def test_probe_expands_selected_parent_for_locality():
    controller = TailBlendController(make_scheduler(active_target=4))
    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {f"group-a-{branch}" for branch in range(4)}
    assert controller.last_active_target == 4
    assert controller.last_admitted_decode_width == 4


def test_critical_kv_pressure_reduces_active_target():
    controller = TailBlendController(make_scheduler(active_target=8, kv_usage=0.96))
    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted is not None
    assert len(admitted) == 4
    assert controller.last_active_target == 4


def test_auto_active_set_preserves_stock_scheduling_without_pressure():
    controller = TailBlendController(
        make_scheduler(active_target=0, auto_active_set=True, kv_usage=0.84)
    )

    assert controller.plan_admitted_running_req_ids(token_budget=8) is None
    assert controller.last_active_target == 0
    assert not controller.last_pressure_active


def test_auto_active_set_scales_with_kv_pressure():
    controller = TailBlendController(
        make_scheduler(active_target=0, auto_active_set=True, kv_usage=0.90)
    )
    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted is not None
    assert len(admitted) == 6
    assert controller.last_active_target == 6
    assert controller.last_pressure_active


def test_auto_active_set_quadratic_curve_throttles_later():
    controller = TailBlendController(
        make_scheduler(
            active_target=0,
            auto_active_set=True,
            kv_usage=0.90,
            width_curve="quadratic",
        )
    )
    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted is not None
    assert len(admitted) == 7


def test_auto_active_set_step_curve_throttles_at_high_watermark():
    controller = TailBlendController(
        make_scheduler(
            active_target=0,
            auto_active_set=True,
            kv_usage=0.90,
            width_curve="step",
        )
    )
    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted is not None
    assert len(admitted) == 4


def test_auto_active_set_keeps_one_parent_at_critical_pressure():
    controller = TailBlendController(
        make_scheduler(active_target=0, auto_active_set=True, kv_usage=0.95)
    )
    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted is not None
    assert len(admitted) == 4
    assert controller.last_active_target == 4


def test_burst_trigger_preserves_full_width_when_demand_fits():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        kv_usage=0.99,
        width_trigger="burst",
        free_blocks=32,
    )
    controller = TailBlendController(scheduler)

    assert controller.plan_admitted_running_req_ids(token_budget=8) is None
    assert not controller.last_pressure_active


def test_burst_trigger_scales_width_to_available_blocks():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        kv_usage=0.50,
        width_trigger="burst",
        free_blocks=16,
    )
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted is not None
    assert len(admitted) == 4
    assert controller.last_active_target == 4


def test_auto_active_set_prioritizes_reactive_tail_after_warmup():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        kv_usage=0.95,
    )
    for request in scheduler.running:
        request.num_output_tokens = 512
        if request.external_req_id == "group-b":
            request.num_output_tokens = 1024
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {f"group-b-{branch}" for branch in range(4)}


def test_auto_active_set_fcfs_ablation_preserves_running_order():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="fcfs",
        kv_usage=0.95,
    )
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {f"group-a-{branch}" for branch in range(4)}


def test_auto_active_set_oracle_prioritizes_longest_total_length():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="oracle_total_length",
        kv_usage=0.95,
    )
    for request in scheduler.running:
        request.num_output_tokens = 512
        request.max_tokens = 1024
        if request.external_req_id == "group-b":
            request.max_tokens = 4096
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {f"group-b-{branch}" for branch in range(4)}


def test_fixed_width_oracle_lpt_only_changes_ranking():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="oracle_remaining_lpt",
        kv_usage=0.95,
        width_curve="step",
    )
    for request in scheduler.running:
        request.max_tokens = 1024
        if request.external_req_id == "group-b":
            request.max_tokens = 4096
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {f"group-b-{branch}" for branch in range(4)}
    assert controller.last_active_target == 4


def test_fixed_width_oracle_spt_only_changes_ranking():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="oracle_remaining_spt",
        kv_usage=0.95,
        width_curve="step",
    )
    for request in scheduler.running:
        request.max_tokens = 1024
        if request.external_req_id == "group-b":
            request.max_tokens = 4096
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {f"group-a-{branch}" for branch in range(4)}
    assert controller.last_active_target == 4


def test_cost_aware_oracle_reserves_quota_for_near_release():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="cost_aware_oracle",
        kv_usage=0.95,
        width_curve="step",
        release_quota=0.25,
    )
    scheduler.running[-1].max_tokens = scheduler.running[-1].num_output_tokens + 1
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted is not None
    assert len(admitted) == 4
    assert "group-b-3" in admitted


def test_cost_aware_oracle_counts_only_exclusive_blocks():
    scheduler = make_scheduler(active_target=0)
    exclusive = SimpleNamespace(ref_cnt=1, is_null=False)
    shared = SimpleNamespace(ref_cnt=2, is_null=False)
    null = SimpleNamespace(ref_cnt=1, is_null=True)
    scheduler.kv_cache_manager.get_blocks = lambda request_id: SimpleNamespace(
        blocks=((exclusive, shared, null), ())
    )
    controller = TailBlendController(scheduler)

    assert controller._releasable_block_count(scheduler.running[0]) == 1


def test_boundary_aware_preserves_stock_when_crossings_fit():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="boundary_aware",
        free_blocks=32,
    )
    for request in scheduler.running[:4]:
        request.crosses_boundary = True
    controller = TailBlendController(scheduler)

    assert controller.plan_admitted_running_req_ids(token_budget=8) is None
    stats = controller.last_boundary_admission_stats
    assert stats.candidate_crossings == 4
    assert stats.admitted_crossings == 4
    assert stats.deferred_crossings == 0
    assert not controller.last_pressure_active


def test_epoch_reservation_preserves_stock_when_one_epoch_fits():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="epoch_reservation",
        free_blocks=32,
    )
    controller = TailBlendController(scheduler)

    assert controller.plan_admitted_running_req_ids(token_budget=8) is None
    stats = controller.last_boundary_admission_stats
    assert stats.predicted_demand_blocks == 32
    assert stats.available_blocks == 32
    assert stats.horizon_tokens == 272
    assert not controller.last_pressure_active


def test_epoch_reservation_derives_width_from_free_blocks():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="epoch_reservation",
        free_blocks=16,
    )
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {f"group-a-{branch}" for branch in range(4)}
    stats = controller.last_boundary_admission_stats
    assert stats.blocks_per_crossing == 4
    assert stats.selected_requests == 4
    assert stats.deferred_requests == 4
    assert stats.predicted_peak_blocks == 16
    assert controller.last_pressure_active


def test_epoch_reservation_counts_only_crossings_in_mean_residual_horizon():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="epoch_reservation",
        free_blocks=8,
    )
    for request in scheduler.running[4:]:
        request.num_computed_tokens = 272
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {f"group-a-{branch}" for branch in range(4)}
    stats = controller.last_boundary_admission_stats
    assert stats.horizon_tokens == 272
    assert stats.predicted_demand_blocks == 16
    assert stats.predicted_peak_blocks == 8


def test_epoch_reservation_caps_crossings_below_parent_reserve():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="epoch_reservation",
        free_blocks=4,
    )
    for request in scheduler.running[:4]:
        request.crosses_boundary = True
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {"group-a-0"}
    stats = controller.last_boundary_admission_stats
    assert stats.admitted_crossings == 1
    assert stats.deferred_crossings == 3
    assert stats.selected_requests == 1


def test_epoch_oracle_gross_ignores_crossing_after_completion():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="epoch_oracle_gross",
        free_blocks=16,
    )
    for request in scheduler.running:
        request.num_computed_tokens = 500
    for request in scheduler.running[4:]:
        request.num_output_tokens = 8191
    controller = TailBlendController(scheduler)

    assert controller.plan_admitted_running_req_ids(token_budget=8) is None
    stats = controller.last_boundary_admission_stats
    assert stats.predicted_demand_blocks == 16
    assert stats.selected_requests == 8


def test_epoch_oracle_net_credits_completion_releases_in_fcfs_prefix():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="epoch_oracle_net",
        free_blocks=0,
    )
    scheduler.running[0].num_output_tokens = 8191
    scheduler.running[0].num_computed_tokens = 500
    for request in scheduler.running[1:]:
        request.num_computed_tokens = 273
    exclusive = SimpleNamespace(ref_cnt=1, is_null=False)
    scheduler.kv_cache_manager.get_blocks = lambda request_id: SimpleNamespace(
        blocks=((exclusive,), (), (), ())
        if request_id == "group-a-0"
        else ((), (), (), ())
    )
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {f"group-a-{branch}" for branch in range(4)}
    stats = controller.last_boundary_admission_stats
    assert stats.predicted_completion_releases == 1
    assert stats.selected_requests == 4


def test_release_aware_epoch_credits_only_complete_parent_prefixes():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="release_aware_epoch",
        free_blocks=0,
    )
    for request in scheduler.running:
        request.num_computed_tokens = 300
    exclusive = SimpleNamespace(ref_cnt=1, is_null=False)
    scheduler.kv_cache_manager.get_blocks = lambda request_id: SimpleNamespace(
        blocks=((exclusive,), (exclusive,), (exclusive,), (exclusive,))
    )
    controller = TailBlendController(scheduler)
    controller.hybrid_memory_controller.sibling_release_forecast = (
        lambda group_id, requests, horizon: PredictedGroupRelease(
            deadline_step=200,
            safe_completions=4,
        )
    )

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted is None
    stats = controller.last_boundary_admission_stats
    assert stats.predicted_safe_release_blocks == 32
    assert stats.predicted_completion_releases >= stats.predicted_safe_release_blocks
    assert stats.selected_requests == 8


def test_release_aware_epoch_skips_forecast_when_uncredited_prefix_fits():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="release_aware_epoch",
        free_blocks=100,
    )
    controller = TailBlendController(scheduler)
    forecast_calls = 0

    def forecast(group_id, requests, horizon):
        nonlocal forecast_calls
        forecast_calls += 1
        return PredictedGroupRelease(deadline_step=200, safe_completions=4)

    controller.hybrid_memory_controller.sibling_release_forecast = forecast

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted is None
    assert forecast_calls == 0


def test_boundary_aware_defers_only_crossings_that_do_not_fit():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="boundary_aware",
        free_blocks=8,
    )
    for request in scheduler.running[:4]:
        request.crosses_boundary = True
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {
        "group-a-0",
        "group-a-1",
        "group-b-0",
        "group-b-1",
        "group-b-2",
        "group-b-3",
    }
    stats = controller.last_boundary_admission_stats
    assert stats.admitted_crossings == 2
    assert stats.deferred_crossings == 2
    assert stats.predicted_demand_blocks == 16
    assert controller.last_pressure_active


def test_boundary_aware_forces_progress_when_every_request_is_blocked():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="boundary_aware",
        free_blocks=0,
    )
    for request in scheduler.running:
        request.crosses_boundary = True
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {"group-a-0"}
    stats = controller.last_boundary_admission_stats
    assert stats.forced_progress
    assert stats.deferred_crossings == 7


def test_boundary_sibling_survival_prioritizes_near_completion_group():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="boundary_sibling_survival",
        free_blocks=4,
    )
    for request in scheduler.running:
        request.crosses_boundary = True
        request.num_output_tokens = 100
    controller = TailBlendController(scheduler)
    controller._groups["group-b"].finished_lengths = [150, 200, 900]

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {"group-b-0"}


def test_predictive_fcfs_selects_memory_feasible_prefix():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="predictive_fcfs",
        free_blocks=8,
    )
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {"group-a-0", "group-a-1"}
    stats = controller.last_boundary_admission_stats
    assert stats.horizon_tokens == 544
    assert stats.selected_requests == 2
    assert stats.deferred_requests == 6
    assert not stats.oracle_ranking


def test_predictive_oracle_prioritizes_near_completion_release():
    scheduler = make_scheduler(
        active_target=0,
        auto_active_set=True,
        active_selection="predictive_oracle_release",
        free_blocks=4,
    )
    scheduler.running[-1].max_tokens = scheduler.running[-1].num_output_tokens + 1
    controller = TailBlendController(scheduler)

    admitted = controller.plan_admitted_running_req_ids(token_budget=8)

    assert admitted == {"group-b-3"}
    assert controller.last_boundary_admission_stats.oracle_ranking


def test_regime_tail_quota_interleaves_longest_with_fcfs():
    scheduler = SimpleNamespace(
        tail_blend_oracle_tail_quota=0.25,
        tail_blend_kv_high_watermark=0.85,
        kv_cache_manager=SimpleNamespace(usage=0.2),
    )
    controller = RegimeTailAdmissionController(scheduler)
    queue = FCFSRequestQueue()
    requests = [
        SimpleNamespace(
            request_id=f"request-{index}",
            max_tokens=length,
            arrival_time=float(index),
        )
        for index, length in enumerate((10, 20, 100, 30, 40))
    ]
    for request in requests:
        queue.add_request(request)

    admitted = []
    for _ in range(4):
        request = controller.select_request(queue)
        controller.remove_selected_request(queue, request)
        controller.observe_admitted(request)
        admitted.append(request.request_id)

    assert admitted == ["request-2", "request-0", "request-1", "request-3"]
    assert controller.stats.tail_admissions == 1
    assert controller.stats.safe_fcfs_admissions == 3
    assert queue.peek_request().request_id == "request-4"


def test_regime_tail_quota_reverts_to_fcfs_under_pressure():
    scheduler = SimpleNamespace(
        tail_blend_oracle_tail_quota=0.5,
        tail_blend_kv_high_watermark=0.85,
        kv_cache_manager=SimpleNamespace(usage=0.9),
    )
    controller = RegimeTailAdmissionController(scheduler)
    queue = FCFSRequestQueue()
    short = SimpleNamespace(request_id="short", max_tokens=10, arrival_time=0.0)
    long = SimpleNamespace(request_id="long", max_tokens=100, arrival_time=1.0)
    queue.add_request(short)
    queue.add_request(long)

    selected = controller.select_request(queue)
    controller.remove_selected_request(queue, selected)
    controller.observe_admitted(selected)

    assert selected is short
    assert controller.stats.tail_admissions == 0
    assert controller.stats.pressure_fcfs_admissions == 1
