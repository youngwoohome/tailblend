# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pluggable admission policies for hybrid attention/recurrent KV state."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler

HybridMemoryPolicy = Literal[
    "epoch_reservation",
    "release_aware_epoch",
    "epoch_oracle_gross",
    "epoch_oracle_net",
    "boundary_aware",
    "boundary_sibling_survival",
    "predictive_fcfs",
    "predictive_oracle_release",
]


@dataclass(frozen=True)
class HybridAdmissionStats:
    candidate_crossings: int = 0
    admitted_crossings: int = 0
    deferred_crossings: int = 0
    nonboundary_candidates: int = 0
    predicted_demand_blocks: int = 0
    available_blocks: int = 0
    blocks_per_crossing: int = 0
    forced_progress: bool = False
    horizon_tokens: int = 0
    selected_requests: int = 0
    deferred_requests: int = 0
    predicted_peak_blocks: int = 0
    predicted_completion_releases: int = 0
    predicted_safe_release_blocks: int = 0
    oracle_ranking: bool = False


@dataclass(frozen=True)
class HybridAdmissionDecision:
    admitted_request_ids: set[str] | None
    stats: HybridAdmissionStats


@dataclass(frozen=True)
class PredictedGroupRelease:
    deadline_step: int
    safe_completions: int


@dataclass(frozen=True)
class _CandidateForecast:
    request: Request
    demand_events: tuple[tuple[int, int], ...]
    release_events: tuple[tuple[int, int], ...]
    crosses_in_horizon: bool
    completes_in_horizon: bool
    remaining_tokens: int
    releasable_blocks: int
    predicted_safe_release_blocks: int = 0


class _SuffixMinTracker:
    """Range-add/global-min tree over demand/release phases."""

    def __init__(self, length: int, initial: int) -> None:
        size = 1
        while size < length:
            size *= 2
        self.length = length
        self.size = size
        self.minimum = [initial] * (2 * size)
        self.lazy = [0] * (2 * size)

    @property
    def min_value(self) -> int:
        return self.minimum[1]

    def add_suffix(self, start: int, delta: int) -> None:
        if start >= self.length or delta == 0:
            return
        self._range_add(1, 0, self.size, start, self.length, delta)

    def _range_add(
        self,
        node: int,
        left: int,
        right: int,
        query_left: int,
        query_right: int,
        delta: int,
    ) -> None:
        if query_right <= left or right <= query_left:
            return
        if query_left <= left and right <= query_right:
            self.minimum[node] += delta
            self.lazy[node] += delta
            return
        middle = (left + right) // 2
        self._range_add(node * 2, left, middle, query_left, query_right, delta)
        self._range_add(node * 2 + 1, middle, right, query_left, query_right, delta)
        self.minimum[node] = self.lazy[node] + min(
            self.minimum[node * 2], self.minimum[node * 2 + 1]
        )


class HybridMemoryAdmissionController:
    """Select decode work using replaceable hybrid-memory policies."""

    POLICIES = {
        "epoch_reservation",
        "release_aware_epoch",
        "epoch_oracle_gross",
        "epoch_oracle_net",
        "boundary_aware",
        "boundary_sibling_survival",
        "predictive_fcfs",
        "predictive_oracle_release",
    }

    def __init__(
        self,
        scheduler: Scheduler,
        sibling_survival_key: Callable[[Request, int], tuple[object, ...]]
        | None = None,
        sibling_release_forecast: Callable[
            [str, list[Request], int], PredictedGroupRelease | None
        ]
        | None = None,
    ) -> None:
        self.scheduler = scheduler
        self.sibling_survival_key = sibling_survival_key
        self.sibling_release_forecast = sibling_release_forecast
        self.mamba_group_ids = {
            index
            for index, group in enumerate(scheduler.kv_cache_config.kv_cache_groups)
            if isinstance(group.kv_cache_spec, MambaSpec)
        }
        self.last_stats = HybridAdmissionStats()

    def plan(
        self,
        policy: HybridMemoryPolicy,
        candidates: list[Request],
        always_admitted: set[str],
        token_budget: int,
    ) -> HybridAdmissionDecision:
        if not self.scheduler.need_mamba_block_aligned_split:
            return self._record(None, HybridAdmissionStats())
        if policy in {
            "epoch_reservation",
            "release_aware_epoch",
            "epoch_oracle_gross",
            "epoch_oracle_net",
        }:
            return self._plan_epoch_reservation(
                candidates,
                always_admitted,
                token_budget,
                oracle_completion=policy in {"epoch_oracle_gross", "epoch_oracle_net"},
                credit_releases=policy == "epoch_oracle_net",
                predicted_releases=policy == "release_aware_epoch",
            )
        if policy in {"boundary_aware", "boundary_sibling_survival"}:
            return self._plan_boundary(
                candidates,
                always_admitted,
                token_budget,
                sibling_survival=policy == "boundary_sibling_survival",
            )
        return self._plan_predictive(
            candidates,
            always_admitted,
            token_budget,
            oracle_ranking=policy == "predictive_oracle_release",
        )

    def _plan_epoch_reservation(
        self,
        candidates: list[Request],
        always_admitted: set[str],
        token_budget: int,
        *,
        oracle_completion: bool = False,
        credit_releases: bool = False,
        predicted_releases: bool = False,
    ) -> HybridAdmissionDecision:
        """Fit mean-residual cache growth into current physical headroom.

        For block size L, a branch at an arbitrary phase is on average L / 2
        tokens from its next allocation boundary. The controller counts each
        crossing in that mean-residual horizon exactly once, then scales the
        FCFS width by ``free_blocks / predicted_demand_blocks`` when the full
        demand does not fit. Both the horizon and intervention point therefore
        come from cache geometry and live request phases, not a utilization
        threshold or a swept token horizon.

        The active set remains an FCFS prefix so reducing width concentrates
        progress and eventually releases resident cache. At extremely low
        headroom, one parent cohort remains eligible for progress; exact
        next-step crossings inside that cohort are capped by current headroom.
        """
        eligible = candidates[:token_budget]
        if not eligible:
            return self._record(
                always_admitted,
                HybridAdmissionStats(deferred_requests=len(candidates)),
            )

        blocks_per_crossing = self.scheduler.kv_cache_manager.num_kv_cache_groups
        available = self.scheduler.kv_cache_manager.get_remaining_free_blocks()
        block_size = self.scheduler.cache_config.block_size
        horizon = max(1, (block_size + 1) // 2)
        forecasts: list[_CandidateForecast] = []
        imminent_crossings = 0
        for request in eligible:
            computed = request.num_computed_tokens
            distance = (
                1 if computed <= 0 else block_size - ((computed - 1) % block_size)
            )
            remaining = max(1, request.max_tokens - request.num_output_tokens)
            if distance <= horizon and (not oracle_completion or distance <= remaining):
                imminent_crossings += 1
            if credit_releases or predicted_releases:
                forecasts.append(self._forecast(request, horizon))
        uncredited_forecasts = forecasts
        uncredited_target_by_headroom = 0
        if predicted_releases:
            uncredited_target_by_headroom = self._largest_feasible_fcfs_prefix(
                available,
                uncredited_forecasts,
                horizon,
            )[0]
            if uncredited_target_by_headroom < len(eligible):
                forecasts = self._add_predicted_group_releases(
                    eligible,
                    forecasts,
                    horizon,
                )
        predicted_demand = imminent_crossings * blocks_per_crossing

        group_sizes: dict[str, int] = {}
        for request in eligible:
            group_id = self.scheduler._taper_plus_group_id(request)
            group_sizes[group_id] = group_sizes.get(group_id, 0) + 1
        minimum_progress_width = max(group_sizes.values(), default=1)
        predicted_release_blocks = 0
        predicted_safe_release_blocks = 0
        if credit_releases or predicted_releases:
            (
                target_by_headroom,
                predicted_peak,
                predicted_release_blocks,
                predicted_safe_release_blocks,
            ) = self._largest_feasible_fcfs_prefix(
                available,
                forecasts,
                horizon,
            )
        elif predicted_demand <= available or predicted_demand == 0:
            target_by_headroom = len(eligible)
            predicted_peak = predicted_demand
        else:
            target_by_headroom = int(len(eligible) * available / predicted_demand)
            predicted_peak = int(
                predicted_demand * target_by_headroom / max(1, len(eligible))
            )
        target = min(
            len(eligible),
            max(minimum_progress_width, target_by_headroom),
        )
        if predicted_releases:
            uncredited_target = min(
                len(eligible),
                max(minimum_progress_width, uncredited_target_by_headroom),
            )
            if target <= uncredited_target:
                predicted_safe_release_blocks = 0
        prefix = eligible[:target]

        candidate_crossings = [
            request
            for request in candidates
            if self.scheduler._crosses_hybrid_cache_boundary(request)
        ]
        crossing_quota = available // max(1, blocks_per_crossing)
        admitted_crossings = 0
        selected: list[Request] = []
        for request in prefix:
            crosses = self.scheduler._crosses_hybrid_cache_boundary(request)
            if crosses and admitted_crossings >= crossing_quota:
                continue
            selected.append(request)
            if crosses:
                admitted_crossings += 1

        forced = False
        if not selected and candidates and token_budget > 0:
            selected = [candidates[0]]
            forced = True
            if self.scheduler._crosses_hybrid_cache_boundary(candidates[0]):
                admitted_crossings = 1

        selected_ids = {request.request_id for request in selected}
        deferred_crossings = sum(
            request.request_id not in selected_ids for request in candidate_crossings
        )
        stats = HybridAdmissionStats(
            candidate_crossings=len(candidate_crossings),
            admitted_crossings=admitted_crossings,
            deferred_crossings=deferred_crossings,
            nonboundary_candidates=len(candidates) - len(candidate_crossings),
            predicted_demand_blocks=predicted_demand,
            available_blocks=available,
            blocks_per_crossing=blocks_per_crossing,
            forced_progress=forced,
            horizon_tokens=horizon,
            selected_requests=len(selected),
            deferred_requests=len(candidates) - len(selected),
            predicted_peak_blocks=(
                predicted_peak
                if (credit_releases or predicted_releases)
                and len(selected) == target_by_headroom
                else int(predicted_demand * len(selected) / max(1, len(eligible)))
            ),
            predicted_completion_releases=predicted_release_blocks,
            predicted_safe_release_blocks=predicted_safe_release_blocks,
        )
        if len(selected) == len(candidates):
            return self._record(None, stats)
        return self._record(always_admitted | selected_ids, stats)

    def _add_predicted_group_releases(
        self,
        eligible: list[Request],
        forecasts: list[_CandidateForecast],
        horizon: int,
    ) -> list[_CandidateForecast]:
        if self.sibling_release_forecast is None:
            return forecasts
        group_indices: dict[str, list[int]] = defaultdict(list)
        for index, request in enumerate(eligible):
            group_id = self.scheduler._taper_plus_group_id(request)
            group_indices[group_id].append(index)

        augmented = list(forecasts)
        for group_id, indices in group_indices.items():
            requests = [eligible[index] for index in indices]
            prediction = self.sibling_release_forecast(
                group_id,
                requests,
                horizon,
            )
            if prediction is None or prediction.safe_completions <= 0:
                continue
            releasable = sorted(
                self._releasable_blocks(request) for request in requests
            )
            completion_count = min(
                prediction.safe_completions,
                len(releasable),
            )
            release_blocks = sum(releasable[:completion_count])
            release_step = prediction.deadline_step - 1
            if release_blocks <= 0 or not 1 <= release_step <= horizon:
                continue
            final_index = indices[-1]
            forecast = augmented[final_index]
            augmented[final_index] = replace(
                forecast,
                release_events=forecast.release_events
                + ((release_step, release_blocks),),
                predicted_safe_release_blocks=release_blocks,
            )
        return augmented

    def _releasable_blocks(self, request: Request) -> int:
        blocks = self.scheduler.kv_cache_manager.get_blocks(request.request_id)
        return sum(
            block.ref_cnt == 1 and not block.is_null
            for group_blocks in blocks.blocks
            for block in group_blocks
        )

    def _largest_feasible_fcfs_prefix(
        self,
        available: int,
        forecasts: list[_CandidateForecast],
        horizon: int,
    ) -> tuple[int, int, int, int]:
        """Return the widest FCFS prefix whose net block timeline fits."""
        best_width = 0
        best_peak = 0
        best_releases = 0
        best_safe_releases = 0
        safe_releases = 0
        prefix: list[_CandidateForecast] = []
        for forecast in forecasts:
            prefix.append(forecast)
            safe_releases += forecast.predicted_safe_release_blocks
            fits, peak, releases = self._all_fit(available, prefix, horizon)
            if fits:
                best_width = len(prefix)
                best_peak = peak
                best_releases = releases
                best_safe_releases = safe_releases
        return best_width, best_peak, best_releases, best_safe_releases

    def _plan_boundary(
        self,
        candidates: list[Request],
        always_admitted: set[str],
        token_budget: int,
        *,
        sibling_survival: bool = False,
    ) -> HybridAdmissionDecision:
        crossing = [
            request
            for request in candidates
            if self.scheduler._crosses_hybrid_cache_boundary(request)
        ]
        crossing_ids = {request.request_id for request in crossing}
        if sibling_survival:
            sibling_survival_key = self.sibling_survival_key
            assert sibling_survival_key is not None
            horizon = self.scheduler.cache_config.block_size
            crossing.sort(
                key=lambda request: sibling_survival_key(request, horizon)
            )
        nonboundary = [
            request for request in candidates if request.request_id not in crossing_ids
        ]
        blocks_per_crossing = self.scheduler.kv_cache_manager.num_kv_cache_groups
        available = self.scheduler.kv_cache_manager.get_remaining_free_blocks()
        admitted_count = min(len(crossing), available // max(1, blocks_per_crossing))
        forced = False
        if crossing and admitted_count == 0 and not nonboundary:
            admitted_count = 1
            forced = True
        admitted_count = min(
            admitted_count,
            max(0, token_budget - len(nonboundary)),
        )
        selected_crossing = crossing[:admitted_count]
        deferred = len(crossing) - len(selected_crossing)
        stats = HybridAdmissionStats(
            candidate_crossings=len(crossing),
            admitted_crossings=len(selected_crossing),
            deferred_crossings=deferred,
            nonboundary_candidates=len(nonboundary),
            predicted_demand_blocks=len(crossing) * blocks_per_crossing,
            available_blocks=available,
            blocks_per_crossing=blocks_per_crossing,
            forced_progress=forced,
            selected_requests=len(nonboundary) + len(selected_crossing),
            deferred_requests=deferred,
        )
        if deferred == 0:
            return self._record(None, stats)
        admitted = always_admitted | {
            request.request_id for request in nonboundary + selected_crossing
        }
        return self._record(admitted, stats)

    def _plan_predictive(
        self,
        candidates: list[Request],
        always_admitted: set[str],
        token_budget: int,
        *,
        oracle_ranking: bool,
    ) -> HybridAdmissionDecision:
        horizon = self.scheduler.cache_config.block_size
        forecasts = [self._forecast(request, horizon) for request in candidates]
        if oracle_ranking:
            forecasts.sort(key=self._oracle_release_key)

        available = self.scheduler.kv_cache_manager.get_remaining_free_blocks()
        all_fit, all_peak, all_releases = self._all_fit(available, forecasts, horizon)
        if all_fit and len(forecasts) <= token_budget:
            crossing_count = sum(item.crosses_in_horizon for item in forecasts)
            return self._record(
                None,
                HybridAdmissionStats(
                    candidate_crossings=crossing_count,
                    admitted_crossings=crossing_count,
                    nonboundary_candidates=len(forecasts) - crossing_count,
                    predicted_demand_blocks=sum(
                        sum(count for _, count in item.demand_events)
                        for item in forecasts
                    ),
                    available_blocks=available,
                    blocks_per_crossing=(
                        self.scheduler.kv_cache_manager.num_kv_cache_groups
                    ),
                    horizon_tokens=horizon,
                    selected_requests=len(forecasts),
                    predicted_peak_blocks=all_peak,
                    predicted_completion_releases=all_releases,
                    oracle_ranking=oracle_ranking,
                ),
            )

        tracker = _SuffixMinTracker(2 * horizon + 2, available)
        selected: list[_CandidateForecast] = []
        for forecast in forecasts:
            if len(selected) >= token_budget:
                break
            self._apply_forecast(tracker, forecast, direction=1)
            if tracker.min_value >= 0:
                selected.append(forecast)
            else:
                self._apply_forecast(tracker, forecast, direction=-1)

        forced = False
        if not selected and forecasts:
            selected.append(forecasts[0])
            forced = True
            self._apply_forecast(tracker, forecasts[0], direction=1)

        selected_ids = {forecast.request.request_id for forecast in selected}
        deferred = len(candidates) - len(selected)
        crossing = [forecast for forecast in forecasts if forecast.crosses_in_horizon]
        admitted_crossing = sum(forecast.crosses_in_horizon for forecast in selected)
        stats = HybridAdmissionStats(
            candidate_crossings=len(crossing),
            admitted_crossings=admitted_crossing,
            deferred_crossings=len(crossing) - admitted_crossing,
            nonboundary_candidates=len(forecasts) - len(crossing),
            predicted_demand_blocks=sum(
                sum(count for _, count in item.demand_events) for item in forecasts
            ),
            available_blocks=available,
            blocks_per_crossing=self.scheduler.kv_cache_manager.num_kv_cache_groups,
            forced_progress=forced,
            horizon_tokens=horizon,
            selected_requests=len(selected),
            deferred_requests=deferred,
            predicted_peak_blocks=max(0, available - tracker.min_value),
            predicted_completion_releases=sum(
                sum(count for _, count in item.release_events) for item in selected
            ),
            oracle_ranking=oracle_ranking,
        )
        if deferred == 0:
            return self._record(None, stats)
        return self._record(always_admitted | selected_ids, stats)

    def _forecast(self, request: Request, horizon: int) -> _CandidateForecast:
        demand_events: list[tuple[int, int]] = []
        release_events: list[tuple[int, int]] = []
        block_size = self.scheduler.cache_config.block_size
        computed = request.num_computed_tokens
        distance = 1 if computed <= 0 else block_size - ((computed - 1) % block_size)
        remaining = max(1, request.max_tokens - request.num_output_tokens)
        crossing_step = distance if distance <= min(horizon, remaining) else None
        completion_step = remaining if remaining <= horizon else None

        blocks = self.scheduler.kv_cache_manager.get_blocks(request.request_id)
        releasable = 0
        releasable_mamba = 0
        for group_index, group_blocks in enumerate(blocks.blocks):
            count = sum(
                block.ref_cnt == 1 and not block.is_null for block in group_blocks
            )
            releasable += count
            if group_index in self.mamba_group_ids:
                releasable_mamba += count

        group_count = self.scheduler.kv_cache_manager.num_kv_cache_groups
        old_mamba_release = 0
        if crossing_step is not None:
            demand_events.append((crossing_step, group_count))
            old_mamba_release = min(
                releasable_mamba,
                len(self.mamba_group_ids),
            )

        released_old_mamba = 0
        if (
            crossing_step is not None
            and crossing_step + 1 <= horizon
            and (completion_step is None or completion_step > crossing_step)
        ):
            released_old_mamba = old_mamba_release
            release_events.append((crossing_step + 1, released_old_mamba))
        if completion_step is not None:
            new_blocks = group_count if crossing_step is not None else 0
            completion_release = releasable + new_blocks - released_old_mamba
            release_events.append((completion_step, completion_release))

        return _CandidateForecast(
            request=request,
            demand_events=tuple(demand_events),
            release_events=tuple(release_events),
            crosses_in_horizon=crossing_step is not None,
            completes_in_horizon=completion_step is not None,
            remaining_tokens=remaining,
            releasable_blocks=releasable,
        )

    @staticmethod
    def _oracle_release_key(forecast: _CandidateForecast) -> tuple[object, ...]:
        release_efficiency = forecast.releasable_blocks / max(
            1, forecast.remaining_tokens
        )
        request = forecast.request
        return (
            not forecast.completes_in_horizon,
            -release_efficiency,
            forecast.remaining_tokens,
            request.arrival_time,
            request.request_id,
        )

    @staticmethod
    def _apply_forecast(
        tracker: _SuffixMinTracker,
        forecast: _CandidateForecast,
        *,
        direction: int,
    ) -> None:
        for step, count in forecast.demand_events:
            tracker.add_suffix(2 * step, -direction * count)
        for step, count in forecast.release_events:
            tracker.add_suffix(2 * step + 1, direction * count)

    @staticmethod
    def _all_fit(
        available: int,
        forecasts: list[_CandidateForecast],
        horizon: int,
    ) -> tuple[bool, int, int]:
        demand = [0] * (horizon + 1)
        release = [0] * (horizon + 1)
        for forecast in forecasts:
            for step, count in forecast.demand_events:
                demand[step] += count
            for step, count in forecast.release_events:
                release[step] += count
        free = available
        minimum = free
        for step in range(1, horizon + 1):
            free -= demand[step]
            minimum = min(minimum, free)
            if free < 0:
                return False, available - minimum, sum(release)
            free += release[step]
        return True, available - minimum, sum(release)

    def _record(
        self,
        admitted_request_ids: set[str] | None,
        stats: HybridAdmissionStats,
    ) -> HybridAdmissionDecision:
        self.last_stats = stats
        return HybridAdmissionDecision(admitted_request_ids, stats)
