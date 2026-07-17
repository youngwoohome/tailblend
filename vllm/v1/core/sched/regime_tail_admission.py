# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle tail admission for memory-regime experiments.

This module is deliberately independent from the active-set controller. It
changes waiting admission only while KV usage is below the dynamic-width high
watermark. Once pressure starts, admission reverts to FCFS and the existing
dynamic-width controller remains responsible for resident decode requests.
"""

from dataclasses import dataclass
from math import ceil
from typing import TYPE_CHECKING

from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.sched.request_queue import RequestQueue
    from vllm.v1.core.sched.scheduler import Scheduler


@dataclass(frozen=True)
class RegimeTailAdmissionStats:
    safe_admissions: int = 0
    tail_admissions: int = 0
    safe_fcfs_admissions: int = 0
    pressure_fcfs_admissions: int = 0
    tail_target_tokens: int = 0
    fcfs_target_tokens: int = 0


class RegimeTailAdmissionController:
    """Interleave oracle-longest and FCFS admissions in memory-safe phases."""

    def __init__(self, scheduler: "Scheduler") -> None:
        self.scheduler = scheduler
        self._safe_admissions = 0
        self._tail_admissions = 0
        self._safe_fcfs_admissions = 0
        self._pressure_fcfs_admissions = 0
        self._tail_target_tokens = 0
        self._fcfs_target_tokens = 0
        self._pending_kind: dict[str, str] = {}

    @property
    def enabled(self) -> bool:
        return self.scheduler.tail_blend_oracle_tail_quota > 0.0

    @property
    def stats(self) -> RegimeTailAdmissionStats:
        return RegimeTailAdmissionStats(
            safe_admissions=self._safe_admissions,
            tail_admissions=self._tail_admissions,
            safe_fcfs_admissions=self._safe_fcfs_admissions,
            pressure_fcfs_admissions=self._pressure_fcfs_admissions,
            tail_target_tokens=self._tail_target_tokens,
            fcfs_target_tokens=self._fcfs_target_tokens,
        )

    def select_request(self, request_queue: "RequestQueue") -> Request:
        """Return the next request without mutating the queue.

        The quota is enforced over successful memory-safe admissions. Choosing
        the longest request uses ``max_tokens`` and is therefore an oracle-only
        replay experiment, not a deployable predictor.
        """
        fcfs_request = request_queue.peek_request()
        if not self.enabled:
            return fcfs_request

        memory_safe = (
            self.scheduler.kv_cache_manager.usage
            <= self.scheduler.tail_blend_kv_high_watermark
        )
        if not memory_safe:
            self._pending_kind[fcfs_request.request_id] = "pressure_fcfs"
            return fcfs_request

        quota = self.scheduler.tail_blend_oracle_tail_quota
        desired_tail_admissions = ceil((self._safe_admissions + 1) * quota)
        if self._tail_admissions >= desired_tail_admissions:
            self._pending_kind[fcfs_request.request_id] = "safe_fcfs"
            return fcfs_request

        tail_request = min(
            request_queue,
            key=lambda request: (
                -request.max_tokens,
                request.arrival_time,
                request.request_id,
            ),
        )
        self._pending_kind[tail_request.request_id] = "tail"
        return tail_request

    @staticmethod
    def remove_selected_request(
        request_queue: "RequestQueue", request: Request
    ) -> Request:
        """Remove exactly the request for which allocation was performed."""
        if request_queue.peek_request() is request:
            popped = request_queue.pop_request()
            assert popped is request
        else:
            request_queue.remove_request(request)
        return request

    def observe_admitted(self, request: Request) -> None:
        kind = self._pending_kind.pop(request.request_id, None)
        if kind is None:
            return
        if kind == "tail":
            self._safe_admissions += 1
            self._tail_admissions += 1
            self._tail_target_tokens += request.max_tokens
        elif kind == "safe_fcfs":
            self._safe_admissions += 1
            self._safe_fcfs_admissions += 1
            self._fcfs_target_tokens += request.max_tokens
        else:
            assert kind == "pressure_fcfs"
            self._pressure_fcfs_admissions += 1
            self._fcfs_target_tokens += request.max_tokens
