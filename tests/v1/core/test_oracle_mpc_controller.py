# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

from vllm.v1.core.sched.oracle_mpc_controller import OracleMPCController


def test_candidate_widths_are_unique_and_bounded():
    widths = OracleMPCController._candidate_widths(512, 32)

    assert widths == [512, 384, 256, 192, 128]


def test_candidate_widths_respect_parent_minimum():
    widths = OracleMPCController._candidate_widths(48, 32)

    assert widths == [48, 36, 32]


def test_event_candidate_widths_never_drop_below_step_baseline():
    widths = OracleMPCController._event_candidate_widths(512, 256)

    assert widths == [512, 384, 256]


def test_next_event_is_nearest_completion_or_boundary():
    scheduler = SimpleNamespace(cache_config=SimpleNamespace(block_size=544))
    controller = OracleMPCController(scheduler)
    requests = [
        SimpleNamespace(
            max_tokens=8192, num_output_tokens=100, num_computed_tokens=1080
        ),
        SimpleNamespace(max_tokens=130, num_output_tokens=100, num_computed_tokens=900),
    ]

    assert controller._next_event_distance(requests) == 9


def test_minimum_parent_width_uses_largest_live_group():
    scheduler = SimpleNamespace(
        _taper_plus_group_id=lambda request: request.external_req_id
    )
    controller = OracleMPCController(scheduler)
    requests = [SimpleNamespace(external_req_id="a") for _ in range(3)] + [
        SimpleNamespace(external_req_id="b") for _ in range(5)
    ]

    assert controller._minimum_parent_width(requests) == 5
