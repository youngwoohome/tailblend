# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import copy
from typing import cast

from vllm.outputs import CompletionOutput
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.metrics.stats import IterationStats

TAILBON_REPLAY_LENGTHS_ARG = "tailbon_replay_lengths"
TAILBON_ORACLE_MODE_ARG = "tailbon_oracle_mode"
TAILBON_ORACLE_LONGEST_FIRST = "longest_first"


class ParentRequest:
    """Info, state & processing for parallel sampling request.

    Store parent request ID and sampling params.
    Facilitate generating child request sampling params.
    """

    request_id: str
    external_req_id: str
    sampling_params: SamplingParams

    # To track the completion of child requests
    child_requests: set[str]

    # To aggregate child completions when not streaming
    output_aggregator: list[CompletionOutput]

    # To find the max number of generated tokens across all children
    max_num_generation_tokens: int

    # To efficiently obtain child sampling params
    cached_child_sampling_params: SamplingParams | None
    replay_lengths: tuple[int, ...] | None
    replay_oracle_mode: str | None

    def __init__(self, request: EngineCoreRequest) -> None:
        assert request.external_req_id is not None
        sampling_params = request.params
        self.request_id = request.request_id
        self.external_req_id = request.external_req_id
        self.sampling_params = sampling_params

        self.child_requests = set()
        self.output_aggregator = (
            [cast(CompletionOutput, None)] * sampling_params.n
            if (sampling_params.output_kind == RequestOutputKind.FINAL_ONLY)
            else []
        )
        self.max_num_generation_tokens = 0
        self.cached_child_sampling_params = None
        self.replay_lengths, self.replay_oracle_mode = self._get_replay_config()

    def _get_replay_config(self) -> tuple[tuple[int, ...] | None, str | None]:
        extra_args = self.sampling_params.extra_args or {}
        raw_lengths = extra_args.get(TAILBON_REPLAY_LENGTHS_ARG)
        oracle_mode = extra_args.get(TAILBON_ORACLE_MODE_ARG)
        if raw_lengths is None:
            if oracle_mode is not None:
                raise ValueError(
                    f"{TAILBON_ORACLE_MODE_ARG} requires {TAILBON_REPLAY_LENGTHS_ARG}"
                )
            return None, None
        if not isinstance(raw_lengths, (list, tuple)):
            raise ValueError(f"{TAILBON_REPLAY_LENGTHS_ARG} must be a list")
        if len(raw_lengths) != self.sampling_params.n:
            raise ValueError(
                f"{TAILBON_REPLAY_LENGTHS_ARG} has {len(raw_lengths)} entries, "
                f"expected n={self.sampling_params.n}"
            )
        if any(not isinstance(length, int) or length <= 0 for length in raw_lengths):
            raise ValueError(
                f"{TAILBON_REPLAY_LENGTHS_ARG} must contain positive integers"
            )
        if oracle_mode not in (None, TAILBON_ORACLE_LONGEST_FIRST):
            raise ValueError(f"Unsupported {TAILBON_ORACLE_MODE_ARG}: {oracle_mode}")
        return tuple(raw_lengths), oracle_mode

    def _get_child_sampling_params(
        self,
        index: int,
    ) -> SamplingParams:
        """Efficiently obtain child `sampling_params`

        If `sampling_params.seed` is not `None` then
        each child request requires a unique clone of
        parent `sampling_params` with a unique seed.

        Args:
          index: index within `n` child requests

        Returns:
          Child `sampling_params` instance.
        """
        seed = self.sampling_params.seed
        if self.cached_child_sampling_params:
            # Reuse child sampling_params data structure
            return self.cached_child_sampling_params
        # Build child sampling_params
        child_sampling_params = copy(self.sampling_params)
        child_sampling_params.n = 1
        if self.replay_lengths is not None:
            replay_length = self.replay_lengths[index]
            child_sampling_params.max_tokens = replay_length
            # ignore_eos only suppresses the model EOS token. Generation
            # configs may register additional stop-token IDs, so pinning the
            # lower bound as well is required for an exact-length replay.
            child_sampling_params.min_tokens = replay_length
            child_sampling_params.ignore_eos = True
        if seed is None:
            # Exact-length replay params differ for every child.
            if self.replay_lengths is None:
                self.cached_child_sampling_params = child_sampling_params
        else:
            # Each child gets a clone with a unique seed
            child_sampling_params.seed = seed + index
        return child_sampling_params

    def child_priority(self, index: int, default: int) -> int:
        if self.replay_oracle_mode == TAILBON_ORACLE_LONGEST_FIRST:
            assert self.replay_lengths is not None
            return -self.replay_lengths[index]
        return default

    def get_child_info(self, index: int) -> tuple[str, SamplingParams]:
        """Get child request ID and sampling params.

        Args:
          index: index within `n` child requests.

        Returns:
          (request ID, sampling_params) tuple
        """
        child_req_id = f"{index}_{self.request_id}"
        self.child_requests.add(child_req_id)
        return child_req_id, self._get_child_sampling_params(index)

    @property
    def n(self) -> int:
        return self.sampling_params.n

    def get_outputs(
        self,
        child_request_id: str,
        completion_output: CompletionOutput,
    ) -> tuple[list[CompletionOutput], bool]:
        already_finished_and_returned: bool = False
        if completion_output.finished():
            if child_request_id in self.child_requests:
                self.child_requests.remove(child_request_id)
            else:
                # child request ID is not available in child_requests
                # which means the request had finished in previous
                # batch step and returned to the client earlier
                already_finished_and_returned = True

        if self.sampling_params.output_kind != RequestOutputKind.FINAL_ONLY:
            # If streaming, just return the current output
            #
            # DO NOT output finished and already returned child request to client again
            outputs = [] if already_finished_and_returned else [completion_output]
        else:
            # If not streaming, aggregate the n final outputs.
            self.output_aggregator[completion_output.index] = completion_output
            outputs = [] if self.child_requests else self.output_aggregator

        finished = not self.child_requests
        return outputs, finished

    def observe_num_generation_tokens(self, num_generation_tokens: int):
        self.max_num_generation_tokens = max(
            num_generation_tokens, self.max_num_generation_tokens
        )
        return self.max_num_generation_tokens

    @staticmethod
    def observe_finished_request(
        parent_req: "ParentRequest | None",
        iteration_stats: IterationStats,
        num_generation_tokens: int,
    ):
        n_param = parent_req.n if parent_req is not None else 1

        if parent_req is not None:
            num_generation_tokens = parent_req.observe_num_generation_tokens(
                num_generation_tokens
            )

        # Child requests finished, we can now record to iteration stats
        if parent_req is None or not parent_req.child_requests:
            iteration_stats.max_num_generation_tokens_iter.append(num_generation_tokens)
            iteration_stats.n_params_iter.append(n_param)
