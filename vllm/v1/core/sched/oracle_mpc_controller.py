# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Clairvoyant short-horizon rollout controller for replay experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING

from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler


@dataclass(frozen=True)
class OracleMPCDecision:
    admitted_request_ids: set[str]
    width: int
    action: str
    predicted_bct_s: float
    event_tokens: int = 0
    uncertainty_margin_s: float = 0.0


class _StepCostModel:
    FEATURE_NAMES = (
        "bias",
        "width",
        "width_sq",
        "kv_usage",
        "kv_usage_sq",
        "context_mean",
        "context_p90",
        "context_max",
        "boundary_per_request",
        "new_blocks_per_request",
        "running",
        "waiting",
        "width_x_context",
        "width_x_kv",
        "context_x_kv",
    )

    def __init__(self, path: str) -> None:
        payload = json.loads(Path(path).read_text())
        if payload.get("format") != "tailbon_step_cost_model_v1":
            raise ValueError(f"Unsupported MPC cost-model format: {path}")
        if tuple(payload["feature_names"]) != self.FEATURE_NAMES:
            raise ValueError(f"MPC cost-model features do not match runtime: {path}")
        if not payload.get("gate", {}).get("passed"):
            raise ValueError(f"MPC cost model did not pass its validation gate: {path}")
        self.coefficients = tuple(float(value) for value in payload["coefficients"])
        self.mean_error_s = (
            float(payload.get("gate", {}).get("worst_policy_mean_error_ms", 0.0))
            / 1000.0
        )

    def predict(
        self,
        *,
        width: float,
        kv_usage: float,
        context_mean: float,
        context_p90: float,
        context_max: float,
        boundary_per_request: float,
        new_blocks_per_request: float,
        running: int,
        waiting: int,
    ) -> float:
        normalized_width = width / 512.0
        normalized_mean = context_mean / 16384.0
        values = (
            1.0,
            normalized_width,
            normalized_width * normalized_width,
            kv_usage,
            kv_usage * kv_usage,
            normalized_mean,
            context_p90 / 16384.0,
            context_max / 16384.0,
            boundary_per_request,
            new_blocks_per_request,
            running / 512.0,
            waiting / 1024.0,
            normalized_width * normalized_mean,
            normalized_width * kv_usage,
            normalized_mean * kv_usage,
        )
        prediction = sum(
            coefficient * value for coefficient, value in zip(self.coefficients, values)
        )
        return max(1e-4, prediction)


class OracleMPCController:
    """Evaluate a finite family of exact-length rollout actions under pressure."""

    def __init__(self, scheduler: Scheduler) -> None:
        self.scheduler = scheduler
        self._model: _StepCostModel | None = None
        self._cached_ids: set[str] = set()
        self._cached_candidate_ids: set[str] = set()
        self._cached_width = 0
        self._cache_steps = 0
        self._releasable_cache: dict[str, int] = {}
        self.last_decision: OracleMPCDecision | None = None

    def plan(
        self,
        candidates: list[Request],
        token_budget: int,
    ) -> OracleMPCDecision:
        candidate_ids = {request.request_id for request in candidates}
        if (
            self._cache_steps > 0
            and self._cached_ids <= candidate_ids
            and len(self._cached_ids) >= max(1, self._cached_width * 3 // 4)
        ):
            self._cache_steps -= 1
            assert self.last_decision is not None
            return self.last_decision

        model = self._get_model()
        self._releasable_cache = {
            request.request_id: self._read_releasable_blocks(request)
            for request in candidates
        }
        maximum_width = min(len(candidates), token_budget)
        minimum_width = self._minimum_parent_width(candidates)
        widths = self._candidate_widths(maximum_width, minimum_width)
        rankings = self._candidate_rankings(candidates)
        peak_tps, minimum_step_s = self._throughput_bounds(model, candidates, widths)

        best: tuple[float, int, str, list[Request]] | None = None
        for width in widths:
            for action, ranked in rankings.items():
                selected = ranked[:width]
                objective = self._rollout_objective(
                    model,
                    candidates,
                    selected,
                    peak_tps=peak_tps,
                    minimum_step_s=minimum_step_s,
                )
                candidate = (objective, -width, action, selected)
                if best is None or candidate[:3] < best[:3]:
                    best = candidate
        assert best is not None
        objective, negative_width, action, selected = best
        selected_ids = {request.request_id for request in selected}
        decision = OracleMPCDecision(
            admitted_request_ids=selected_ids,
            width=-negative_width,
            action=action,
            predicted_bct_s=objective,
        )
        self.last_decision = decision
        self._cached_ids = selected_ids
        self._cached_width = decision.width
        self._cache_steps = max(0, self.scheduler.tail_blend_mpc_replan_interval - 1)
        return decision

    def plan_event(
        self,
        candidates: list[Request],
        token_budget: int,
        baseline_width: int,
        uncertainty_multiplier: float,
    ) -> OracleMPCDecision:
        """Plan until the next completion or cache-allocation boundary.

        Step-0.90 FCFS is always a candidate and establishes a width floor.
        An alternative is used only when its modeled gain exceeds calibrated
        model uncertainty.
        """
        candidate_ids = {request.request_id for request in candidates}
        if (
            self._cache_steps > 0
            and self._cached_ids <= candidate_ids
            and self._cached_candidate_ids == candidate_ids
        ):
            self._cache_steps -= 1
            assert self.last_decision is not None
            return self.last_decision

        model = self._get_model()
        self._releasable_cache = {
            request.request_id: self._read_releasable_blocks(request)
            for request in candidates
        }
        maximum_width = min(len(candidates), token_budget)
        baseline_width = min(maximum_width, max(1, baseline_width))
        widths = self._event_candidate_widths(maximum_width, baseline_width)
        rankings = self._candidate_rankings(candidates)
        peak_tps, minimum_step_s = self._throughput_bounds(model, candidates, widths)

        baseline_selected = candidates[:baseline_width]
        baseline_horizon = self._next_event_distance(baseline_selected)
        baseline_objective = self._rollout_objective(
            model,
            candidates,
            baseline_selected,
            peak_tps=peak_tps,
            minimum_step_s=minimum_step_s,
            horizon=baseline_horizon,
        )
        best: tuple[float, int, str, int, list[Request]] = (
            baseline_objective,
            -baseline_width,
            "step_fcfs",
            baseline_horizon,
            baseline_selected,
        )
        for width in widths:
            for action, ranked in rankings.items():
                selected = ranked[:width]
                event_horizon = self._next_event_distance(selected)
                objective = self._rollout_objective(
                    model,
                    candidates,
                    selected,
                    peak_tps=peak_tps,
                    minimum_step_s=minimum_step_s,
                    horizon=event_horizon,
                )
                candidate = (objective, -width, action, event_horizon, selected)
                if candidate[:3] < best[:3]:
                    best = candidate

        objective, negative_width, action, event_horizon, selected = best
        uncertainty_margin_s = (
            uncertainty_multiplier
            * model.mean_error_s
            * max(baseline_horizon, event_horizon)
        )
        if baseline_objective - objective <= uncertainty_margin_s:
            objective = baseline_objective
            negative_width = -baseline_width
            action = "step_fcfs"
            event_horizon = baseline_horizon
            selected = baseline_selected

        selected_ids = {request.request_id for request in selected}
        decision = OracleMPCDecision(
            admitted_request_ids=selected_ids,
            width=-negative_width,
            action=f"event_{action}",
            predicted_bct_s=objective,
            event_tokens=event_horizon,
            uncertainty_margin_s=uncertainty_margin_s,
        )
        self.last_decision = decision
        self._cached_ids = selected_ids
        self._cached_candidate_ids = candidate_ids
        self._cached_width = decision.width
        self._cache_steps = max(0, event_horizon - 1)
        return decision

    def reset_event_cache(self) -> None:
        self._cache_steps = 0
        self._cached_candidate_ids.clear()

    def _get_model(self) -> _StepCostModel:
        if self._model is None:
            path = self.scheduler.tail_blend_mpc_profile_path
            if not path:
                raise ValueError(
                    "VLLM_TAIL_BLEND_MPC_PROFILE_PATH is required for oracle_mpc"
                )
            self._model = _StepCostModel(path)
        return self._model

    def _rollout_objective(
        self,
        model: _StepCostModel,
        candidates: list[Request],
        selected: list[Request],
        *,
        peak_tps: float,
        minimum_step_s: float,
        horizon: int | None = None,
    ) -> float:
        scheduler = self.scheduler
        if horizon is None:
            horizon = scheduler.tail_blend_mpc_horizon_tokens
        block_size = scheduler.cache_config.block_size
        group_count = scheduler.kv_cache_manager.num_kv_cache_groups
        progresses = {
            request.request_id: min(
                horizon, max(0, request.max_tokens - request.num_output_tokens)
            )
            for request in selected
        }
        contexts = [
            request.num_computed_tokens + progresses[request.request_id] / 2.0
            for request in selected
        ]
        contexts.sort()
        effective_width = sum(progresses.values()) / max(1, horizon)
        crossings = 0
        release_blocks = 0
        for request in selected:
            progress = progresses[request.request_id]
            before = ceil(request.num_computed_tokens / block_size)
            after = ceil((request.num_computed_tokens + progress) / block_size)
            crossings += max(0, after - before)
            if progress >= max(1, request.max_tokens - request.num_output_tokens):
                release_blocks += self._releasable_blocks(request)

        free_blocks = scheduler.kv_cache_manager.get_remaining_free_blocks()
        demand_blocks = crossings * group_count
        shortage = max(0, demand_blocks - free_blocks - release_blocks)
        recompute_tokens = self._cheapest_recompute_tokens(
            candidates, selected, shortage
        )
        recompute_s = recompute_tokens / max(1e-6, peak_tps)
        boundary_rate = crossings / max(1.0, effective_width * horizon)
        new_block_rate = demand_blocks / max(1.0, effective_width * horizon)
        step_s = model.predict(
            width=effective_width,
            kv_usage=scheduler.kv_cache_manager.usage,
            context_mean=sum(contexts) / max(1, len(contexts)),
            context_p90=self._percentile(contexts, 0.90),
            context_max=max(contexts, default=0.0),
            boundary_per_request=boundary_rate,
            new_blocks_per_request=new_block_rate,
            running=len(candidates),
            waiting=len(scheduler.waiting) + len(scheduler.skipped_waiting),
        )
        chunk_s = horizon * step_s

        selected_ids = {request.request_id for request in selected}
        remaining_after = []
        for request in candidates:
            remaining = max(0, request.max_tokens - request.num_output_tokens)
            if request.request_id in selected_ids:
                remaining -= progresses[request.request_id]
            remaining_after.append(max(0, remaining))
        work_lb = sum(remaining_after) / max(1e-6, peak_tps)
        critical_lb = max(remaining_after, default=0) * minimum_step_s
        return chunk_s + recompute_s + max(work_lb, critical_lb)

    def _throughput_bounds(
        self,
        model: _StepCostModel,
        candidates: list[Request],
        widths: list[int],
    ) -> tuple[float, float]:
        contexts = sorted(float(request.num_computed_tokens) for request in candidates)
        scheduler = self.scheduler
        predictions = []
        for width in widths:
            step_s = model.predict(
                width=width,
                kv_usage=scheduler.kv_cache_manager.usage,
                context_mean=sum(contexts) / max(1, len(contexts)),
                context_p90=self._percentile(contexts, 0.90),
                context_max=max(contexts, default=0.0),
                boundary_per_request=0.0,
                new_blocks_per_request=0.0,
                running=len(candidates),
                waiting=len(scheduler.waiting) + len(scheduler.skipped_waiting),
            )
            predictions.append((width, step_s))
        return (
            max(width / step_s for width, step_s in predictions),
            min(step_s for _, step_s in predictions),
        )

    def _candidate_rankings(
        self, candidates: list[Request]
    ) -> dict[str, list[Request]]:
        def remaining(request: Request) -> int:
            return max(1, request.max_tokens - request.num_output_tokens)

        return {
            "fcfs": list(candidates),
            "lpt": sorted(
                candidates,
                key=lambda request: (
                    -remaining(request),
                    request.arrival_time,
                    request.request_id,
                ),
            ),
            "spt": sorted(
                candidates,
                key=lambda request: (
                    remaining(request),
                    request.arrival_time,
                    request.request_id,
                ),
            ),
            "release": sorted(
                candidates,
                key=lambda request: (
                    remaining(request) / max(1, self._releasable_blocks(request)),
                    request.arrival_time,
                    request.request_id,
                ),
            ),
            "short_context": sorted(
                candidates,
                key=lambda request: (
                    request.num_computed_tokens,
                    -remaining(request),
                    request.request_id,
                ),
            ),
            "boundary_safe": sorted(
                candidates,
                key=lambda request: (
                    self.scheduler._crosses_hybrid_cache_boundary(request),
                    -remaining(request),
                    request.request_id,
                ),
            ),
        }

    def _cheapest_recompute_tokens(
        self,
        candidates: list[Request],
        selected: list[Request],
        shortage_blocks: int,
    ) -> int:
        if shortage_blocks <= 0:
            return 0
        selected_ids = {request.request_id for request in selected}
        victims = sorted(
            (
                request
                for request in candidates
                if request.request_id not in selected_ids
            ),
            key=lambda request: (
                request.num_computed_tokens / max(1, self._releasable_blocks(request)),
                request.request_id,
            ),
        )
        freed = 0
        debt = 0
        for victim in victims:
            freed += self._releasable_blocks(victim)
            debt += victim.num_computed_tokens
            if freed >= shortage_blocks:
                break
        if freed < shortage_blocks:
            debt += (shortage_blocks - freed) * self.scheduler.cache_config.block_size
        return debt

    def _releasable_blocks(self, request: Request) -> int:
        cached = self._releasable_cache.get(request.request_id)
        if cached is not None:
            return cached
        return self._read_releasable_blocks(request)

    def _read_releasable_blocks(self, request: Request) -> int:
        blocks = self.scheduler.kv_cache_manager.get_blocks(request.request_id)
        return sum(
            block.ref_cnt == 1 and not block.is_null
            for group_blocks in blocks.blocks
            for block in group_blocks
        )

    @staticmethod
    def _candidate_widths(maximum: int, minimum: int) -> list[int]:
        values = {
            maximum,
            max(minimum, ceil(maximum * 0.75)),
            max(minimum, ceil(maximum * 0.50)),
            max(minimum, ceil(maximum * 0.375)),
            max(minimum, ceil(maximum * 0.25)),
        }
        return sorted((min(maximum, value) for value in values), reverse=True)

    @staticmethod
    def _event_candidate_widths(maximum: int, baseline: int) -> list[int]:
        values = {maximum, max(baseline, ceil(maximum * 0.75)), baseline}
        return sorted((min(maximum, value) for value in values), reverse=True)

    def _next_event_distance(self, selected: list[Request]) -> int:
        block_size = self.scheduler.cache_config.block_size
        distances = []
        for request in selected:
            remaining = max(1, request.max_tokens - request.num_output_tokens)
            computed = request.num_computed_tokens
            boundary = (
                1 if computed <= 0 else block_size - ((computed - 1) % block_size)
            )
            distances.append(min(remaining, boundary))
        return max(1, min(distances, default=1))

    def _minimum_parent_width(self, candidates: list[Request]) -> int:
        groups: dict[str, int] = {}
        for request in candidates:
            group_id = self.scheduler._taper_plus_group_id(request)
            groups[group_id] = groups.get(group_id, 0) + 1
        return max(groups.values(), default=1)

    @staticmethod
    def _percentile(values: list[float], q: float) -> float:
        if not values:
            return 0.0
        position = q * (len(values) - 1)
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        weight = position - lower
        return values[lower] * (1.0 - weight) + values[upper] * weight
