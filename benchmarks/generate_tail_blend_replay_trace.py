# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate scheduler-independent TailBlend output-length replay traces.

Each logical request is generated in isolation with ``n=16`` (or ``--bon-n``),
so its sibling branches behave like a real BoN request without interference
from other logical requests. The seed mapping matches vLLM parallel sampling:

    branch_seed = base_seed + request_index * seed_stride + branch_index

The output file is checkpointed after every logical request and can be resumed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser

TRACE_FORMAT = "tail_blend_length_replay_v1"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _token_ids_sha256(token_ids: list[int]) -> str:
    serialized = ",".join(str(token_id) for token_id in token_ids)
    return _sha256_text(serialized)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _slope(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    x_mean = (len(values) - 1) / 2
    y_mean = sum(values) / len(values)
    denominator = sum((index - x_mean) ** 2 for index in range(len(values)))
    if denominator == 0:
        return None
    numerator = sum(
        (index - x_mean) * (value - y_mean) for index, value in enumerate(values)
    )
    return numerator / denominator


def _quantile(sorted_values: list[int], q: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def _is_punctuation_token(text: str) -> bool:
    return any(character in ".,;:!?)}]>" for character in text)


def _structural_markers(text: str) -> dict[str, bool]:
    lowered = text.lower()
    return {
        "has_think_close": "</think>" in lowered,
        "has_boxed_answer": "\\boxed" in lowered or "boxed{" in lowered,
        "has_code_fence_close": lowered.count("```") >= 2,
    }


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class BranchFeatureCollector:
    def __init__(
        self,
        branch_index: int,
        seed: int,
        tokenizer: Any,
        eos_token_id: int | None,
        checkpoint_interval: int,
        rolling_window: int,
    ) -> None:
        self.branch_index = branch_index
        self.seed = seed
        self.tokenizer = tokenizer
        self.eos_token_id = eos_token_id
        self.checkpoint_interval = checkpoint_interval
        self.rolling_window = rolling_window
        self.token_ids: list[int] = []
        self.sample_logprobs: list[float | None] = []
        self.eos_logprobs: list[float | None] = []
        self.eos_ranks: list[int | None] = []
        self.top1_logprobs: list[float | None] = []
        self.top2_logprobs: list[float | None] = []
        self.top_entropy: list[float | None] = []
        self.top_mass: list[float | None] = []
        self.checkpoints: list[dict[str, Any]] = []
        self._next_checkpoint = checkpoint_interval

    def observe(self, token_ids: list[int], logprobs: Any | None) -> None:
        logprob_positions = list(logprobs or [])
        for offset, token_id in enumerate(token_ids):
            position_logprobs = (
                logprob_positions[offset] if offset < len(logprob_positions) else None
            )
            self.token_ids.append(token_id)
            self._observe_logprobs(token_id, position_logprobs)
            while len(self.token_ids) >= self._next_checkpoint:
                self.checkpoints.append(self._build_checkpoint(self._next_checkpoint))
                self._next_checkpoint += self.checkpoint_interval

    def finish(self) -> None:
        if self.token_ids and (
            not self.checkpoints
            or self.checkpoints[-1]["generated_tokens"] != len(self.token_ids)
        ):
            self.checkpoints.append(self._build_checkpoint(len(self.token_ids)))

    def _observe_logprobs(self, token_id: int, logprobs: Any | None) -> None:
        entries = [] if logprobs is None else list(logprobs.items())
        chosen = next(
            (entry for entry_token_id, entry in entries if entry_token_id == token_id),
            None,
        )
        eos = (
            next(
                (
                    entry
                    for entry_token_id, entry in entries
                    if entry_token_id == self.eos_token_id
                ),
                None,
            )
            if self.eos_token_id is not None
            else None
        )
        sorted_logprobs = sorted(
            (float(entry.logprob) for _, entry in entries),
            reverse=True,
        )
        probabilities = [math.exp(value) for value in sorted_logprobs]
        probability_mass = sum(probabilities)
        entropy = (
            -sum(probability * math.log(probability) for probability in probabilities)
            if probabilities
            else None
        )
        self.sample_logprobs.append(None if chosen is None else float(chosen.logprob))
        self.eos_logprobs.append(None if eos is None else float(eos.logprob))
        self.eos_ranks.append(None if eos is None else eos.rank)
        self.top1_logprobs.append(sorted_logprobs[0] if sorted_logprobs else None)
        self.top2_logprobs.append(
            sorted_logprobs[1] if len(sorted_logprobs) > 1 else None
        )
        self.top_entropy.append(entropy)
        self.top_mass.append(probability_mass if probabilities else None)

    def _decode_tail(self, end: int, width: int) -> str:
        start = max(0, end - width)
        return self.tokenizer.decode(
            self.token_ids[start:end],
            skip_special_tokens=False,
        )

    def _build_checkpoint(self, generated_tokens: int) -> dict[str, Any]:
        start = max(0, generated_tokens - self.rolling_window)
        eos_values = [
            math.exp(value)
            for value in self.eos_logprobs[start:generated_tokens]
            if value is not None
        ]
        entropy_values = [
            value
            for value in self.top_entropy[start:generated_tokens]
            if value is not None
        ]
        sample_values = [
            value
            for value in self.sample_logprobs[start:generated_tokens]
            if value is not None
        ]
        top1 = self.top1_logprobs[generated_tokens - 1]
        top2 = self.top2_logprobs[generated_tokens - 1]
        eos_logprob = self.eos_logprobs[generated_tokens - 1]
        tail_text = self._decode_tail(generated_tokens, self.rolling_window)
        short_tail_text = self._decode_tail(generated_tokens, 8)
        return {
            "generated_tokens": generated_tokens,
            "sample_logprob": self.sample_logprobs[generated_tokens - 1],
            "rolling_sample_logprob_mean": _mean(sample_values),
            "eos_logprob": eos_logprob,
            "eos_probability": None if eos_logprob is None else math.exp(eos_logprob),
            "eos_rank": self.eos_ranks[generated_tokens - 1],
            "eos_rank_censored_at_top_k": self.eos_ranks[generated_tokens - 1] is None,
            "rolling_eos_probability_mean": _mean(eos_values),
            "rolling_eos_probability_trend": _slope(eos_values),
            "top_logprob_entropy": self.top_entropy[generated_tokens - 1],
            "rolling_top_logprob_entropy_mean": _mean(entropy_values),
            "rolling_top_logprob_entropy_trend": _slope(entropy_values),
            "top_logprob_mass": self.top_mass[generated_tokens - 1],
            "top1_logprob": top1,
            "top2_logprob": top2,
            "top1_top2_logprob_margin": (
                None if top1 is None or top2 is None else top1 - top2
            ),
            "recent_newline_count": short_tail_text.count("\n"),
            "recent_punctuation_count": sum(
                1 for character in short_tail_text if _is_punctuation_token(character)
            ),
            "recent_stop_marker_count": sum(
                short_tail_text.count(marker)
                for marker in ("</s>", "<|endoftext|>", "<|im_end|>")
            ),
            **_structural_markers(tail_text),
        }


def load_prompt_rows(path: Path, expected_count: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            prompt = raw.get("prompt")
            if prompt is None:
                prompt = raw.get("problem") or raw.get("Problem")
            if prompt is None:
                raise ValueError(f"Missing prompt at {path}:{line_number}")
            sample_id = raw.get("id", f"row-{len(rows)}")
            rows.append({"sample_id": str(sample_id), "prompt": str(prompt)})
            if len(rows) == expected_count:
                break

    if len(rows) != expected_count:
        raise ValueError(
            f"Expected {expected_count} prompts in {path}, found {len(rows)}"
        )
    return rows


def build_empty_trace(
    args: argparse.Namespace, prompt_rows: list[dict[str, str]]
) -> dict[str, Any]:
    metadata = {
        "model": args.model,
        "revision": args.revision,
        "tokenizer": args.tokenizer,
        "tokenizer_revision": args.tokenizer_revision,
        "dtype": args.dtype,
        "dataset": args.dataset,
        "prompt_jsonl": str(Path(args.prompt_jsonl).resolve()),
        "num_requests": args.num_requests,
        "generated_bon": args.bon_n,
        "temperature": args.temperature,
        "max_tokens": args.output_len,
        "ignore_eos": False,
        "base_sampling_seed": args.sampling_seed,
        "sampling_seed_stride": args.sampling_seed_stride,
        "seed_mapping": (
            "base_sampling_seed + request_index * sampling_seed_stride + branch_index"
        ),
        "generation_mode": "isolated_logical_requests",
        "max_model_len": args.max_model_len,
        "enforce_eager": args.enforce_eager,
        "vllm_git_commit": _git_commit(),
    }
    if args.feature_checkpoint_interval:
        metadata["feature_collection"] = {
            "format": "tail_blend_checkpoint_features_v1",
            "checkpoint_interval": args.feature_checkpoint_interval,
            "rolling_window": args.feature_rolling_window,
            "logprobs": args.feature_logprobs,
            "notes": (
                "top_logprob_entropy is computed over returned top-k/sample "
                "logprobs, not the full vocabulary unless feature_logprobs=-1"
            ),
        }
    return {
        "format": TRACE_FORMAT,
        "complete": False,
        "metadata": metadata,
        "requests": [
            {
                "request_index": index,
                "request_id": f"bon{args.bon_n}-{index}",
                "sample_id": row["sample_id"],
                "prompt_sha256": _sha256_text(row["prompt"]),
                "branches": [None] * args.bon_n,
            }
            for index, row in enumerate(prompt_rows)
        ],
    }


def load_or_initialize_trace(
    args: argparse.Namespace, prompt_rows: list[dict[str, str]], output_path: Path
) -> dict[str, Any]:
    expected = build_empty_trace(args, prompt_rows)
    if not output_path.exists():
        return expected

    existing = json.loads(output_path.read_text(encoding="utf-8"))
    if existing.get("format") != TRACE_FORMAT:
        raise ValueError(f"Unsupported trace format in {output_path}")
    if existing.get("metadata") != expected["metadata"]:
        raise ValueError(
            f"Trace metadata does not match this run: {output_path}. "
            "Use a different output path or remove the stale partial trace."
        )

    expected_requests = expected["requests"]
    existing_requests = existing.get("requests", [])
    if len(existing_requests) != len(expected_requests):
        raise ValueError(f"Request count mismatch in {output_path}")
    for old, new in zip(existing_requests, expected_requests, strict=True):
        for key in (
            "request_index",
            "request_id",
            "sample_id",
            "prompt_sha256",
        ):
            if old.get(key) != new[key]:
                raise ValueError(f"Prompt identity mismatch in {output_path}: {key}")
        if len(old.get("branches", [])) != args.bon_n:
            raise ValueError(f"Branch count mismatch in {output_path}")
        parent_seed = (
            args.sampling_seed + int(old["request_index"]) * args.sampling_seed_stride
        )
        for branch_index, branch in enumerate(old["branches"]):
            if branch is None:
                continue
            expected_seed = parent_seed + branch_index
            if branch.get("index") != branch_index:
                raise ValueError(f"Branch index mismatch in {output_path}")
            if branch.get("seed") != expected_seed:
                raise ValueError(f"Branch seed mismatch in {output_path}")
            target_tokens = branch.get("target_tokens")
            if not isinstance(target_tokens, int) or not (
                1 <= target_tokens <= args.output_len
            ):
                raise ValueError(f"Invalid branch length in {output_path}")
    return existing


def write_trace_atomic(path: Path, trace: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(trace, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary_path, path)


def _add_parent_features(
    branch: dict[str, Any],
    branch_lengths: list[int],
    bon_n: int,
) -> None:
    branch_index = int(branch["index"])
    branch_length = int(branch["target_tokens"])
    sibling_lengths = [
        length for index, length in enumerate(branch_lengths) if index != branch_index
    ]
    for checkpoint in branch.get("checkpoints", []):
        generated_tokens = int(checkpoint["generated_tokens"])
        completed_siblings = [
            length for length in sibling_lengths if length <= generated_tokens
        ]
        live_siblings = [
            length for length in sibling_lengths if length > generated_tokens
        ]
        sorted_completed = sorted(completed_siblings)
        checkpoint["parent_state"] = {
            "finished_sibling_count": len(completed_siblings),
            "live_sibling_count": len(live_siblings),
            "live_branch_count": len(live_siblings)
            + (1 if branch_length > generated_tokens else 0),
            "survival_fraction": (
                len(live_siblings) + (1 if branch_length > generated_tokens else 0)
            )
            / bon_n,
            "branch_survived_sibling_count": len(completed_siblings),
            "branch_survived_sibling_fraction": len(completed_siblings)
            / max(1, bon_n - 1),
            "completed_sibling_length_mean": (
                _mean([float(length) for length in completed_siblings])
            ),
            "completed_sibling_length_min": (
                min(completed_siblings) if completed_siblings else None
            ),
            "completed_sibling_length_max": (
                max(completed_siblings) if completed_siblings else None
            ),
            "completed_sibling_length_p25": _quantile(sorted_completed, 0.25),
            "completed_sibling_length_p50": _quantile(sorted_completed, 0.50),
            "completed_sibling_length_p75": _quantile(sorted_completed, 0.75),
            "completed_sibling_length_p90": _quantile(sorted_completed, 0.90),
        }


def generate_one_request(
    engine: Any,
    prompt: str,
    request_id: str,
    parent_seed: int,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    feature_enabled = bool(args.feature_checkpoint_interval)
    sampling_params = SamplingParams(
        n=args.bon_n,
        temperature=args.temperature,
        max_tokens=args.output_len,
        ignore_eos=False,
        seed=parent_seed,
        detokenize=feature_enabled,
        logprobs=args.feature_logprobs if feature_enabled else None,
        output_kind=(
            RequestOutputKind.DELTA if feature_enabled else RequestOutputKind.FINAL_ONLY
        ),
    )
    engine.add_request(
        request_id,
        prompt,
        sampling_params,
        arrival_time=time.time(),
    )

    prompt_token_ids: list[int] = []
    collectors: list[BranchFeatureCollector] = []
    if feature_enabled:
        tokenizer = engine.get_tokenizer()
        prompt_token_ids = tokenizer.encode(prompt, add_special_tokens=False)
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        collectors = [
            BranchFeatureCollector(
                branch_index=index,
                seed=parent_seed + index,
                tokenizer=tokenizer,
                eos_token_id=eos_token_id,
                checkpoint_interval=args.feature_checkpoint_interval,
                rolling_window=args.feature_rolling_window,
            )
            for index in range(args.bon_n)
        ]
    final_output = None
    finish_reasons: list[str | None] = [None] * args.bon_n
    stop_reasons: list[int | str | None] = [None] * args.bon_n
    while engine.has_unfinished_requests():
        for request_output in engine.step():
            if request_output.request_id != request_id:
                continue
            if feature_enabled:
                for completion in request_output.outputs:
                    branch_index = int(completion.index)
                    collectors[branch_index].observe(
                        list(completion.token_ids), completion.logprobs
                    )
                    if completion.finished():
                        finish_reasons[branch_index] = completion.finish_reason
                        stop_reasons[branch_index] = completion.stop_reason
            if request_output.finished:
                final_output = request_output

    if feature_enabled:
        if any(reason is None for reason in finish_reasons):
            missing = [
                index for index, reason in enumerate(finish_reasons) if reason is None
            ]
            raise RuntimeError(
                f"Missing final feature outputs for {request_id}: {missing}"
            )
    else:
        if final_output is None or len(final_output.outputs) != args.bon_n:
            num_outputs = 0 if final_output is None else len(final_output.outputs)
            raise RuntimeError(
                f"Expected {args.bon_n} final outputs for {request_id}, "
                f"got {num_outputs}"
            )

    branches: list[dict[str, Any] | None] = [None] * args.bon_n
    completion_by_index = (
        {}
        if feature_enabled
        else {int(completion.index): completion for completion in final_output.outputs}
    )
    for branch_index in range(args.bon_n):
        completion = completion_by_index.get(branch_index)
        if not 0 <= branch_index < args.bon_n:
            raise RuntimeError(f"Invalid branch index {branch_index} for {request_id}")
        if branches[branch_index] is not None:
            raise RuntimeError(
                f"Duplicate branch index {branch_index} for {request_id}"
            )
        if feature_enabled:
            collectors[branch_index].finish()
            token_ids = collectors[branch_index].token_ids
            finish_reason = finish_reasons[branch_index]
            stop_reason = stop_reasons[branch_index]
        else:
            assert completion is not None
            token_ids = list(completion.token_ids)
            finish_reason = completion.finish_reason
            stop_reason = completion.stop_reason
        if not token_ids:
            raise RuntimeError(
                f"Generated an empty completion for {request_id} branch {branch_index}"
            )
        if len(token_ids) > args.output_len:
            raise RuntimeError(
                f"Completion exceeded max_tokens for {request_id} branch "
                f"{branch_index}: {len(token_ids)}"
            )
        branches[branch_index] = {
            "index": branch_index,
            "seed": parent_seed + branch_index,
            "target_tokens": len(token_ids),
            "finish_reason": finish_reason,
            "stop_reason": stop_reason,
            "token_ids_sha256": _token_ids_sha256(token_ids),
        }
        if feature_enabled:
            branches[branch_index]["checkpoints"] = collectors[branch_index].checkpoints
            branches[branch_index]["prompt"] = {
                "token_count": len(prompt_token_ids),
                "prefix_cache_block_footprint": math.ceil(
                    len(prompt_token_ids) / engine.vllm_config.cache_config.block_size
                ),
                "cache_block_size": engine.vllm_config.cache_config.block_size,
            }

    if any(branch is None for branch in branches):
        raise RuntimeError(f"Missing branch output for {request_id}")
    completed_lengths = [branch["target_tokens"] for branch in branches if branch]
    for branch in branches:
        if branch is not None and feature_enabled:
            _add_parent_features(branch, completed_lengths, args.bon_n)
    return [branch for branch in branches if branch is not None]


def validate_complete_trace(trace: dict[str, Any], args: argparse.Namespace) -> None:
    completed = 0
    for request_index, request in enumerate(trace["requests"]):
        if request["request_index"] != request_index:
            raise RuntimeError(f"Unexpected request index at row {request_index}")
        parent_seed = args.sampling_seed + request_index * args.sampling_seed_stride
        for branch_index, branch in enumerate(request["branches"]):
            if branch is None:
                raise RuntimeError(
                    f"Missing request {request_index}, branch {branch_index}"
                )
            if branch["index"] != branch_index:
                raise RuntimeError(
                    f"Wrong index for request {request_index}, branch {branch_index}"
                )
            if branch["seed"] != parent_seed + branch_index:
                raise RuntimeError(
                    f"Wrong seed for request {request_index}, branch {branch_index}"
                )
            if not 1 <= branch["target_tokens"] <= args.output_len:
                raise RuntimeError(
                    f"Wrong length for request {request_index}, branch {branch_index}"
                )
            completed += 1
    expected = args.num_requests * args.bon_n
    if completed != expected:
        raise RuntimeError(f"Expected {expected} branches, validated {completed}")


def parse_args() -> argparse.Namespace:
    parser = FlexibleArgumentParser(
        description="Generate isolated branch-length traces for TailBlend replay."
    )
    parser = EngineArgs.add_cli_args(parser)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--prompt-jsonl", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--num-requests", type=int, default=80)
    parser.add_argument("--bon-n", type=int, default=16)
    parser.add_argument("--output-len", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--sampling-seed", type=int, required=True)
    parser.add_argument("--sampling-seed-stride", type=int, default=100000)
    parser.add_argument(
        "--feature-checkpoint-interval",
        type=int,
        default=0,
        help=(
            "When positive, stream generations and record branch-local and "
            "parent/group checkpoint features every N generated tokens."
        ),
    )
    parser.add_argument(
        "--feature-rolling-window",
        type=int,
        default=64,
        help="Recent generated-token window for rolling feature statistics.",
    )
    parser.add_argument(
        "--feature-logprobs",
        type=int,
        default=20,
        help=(
            "Number of sampled-token top logprobs to request while collecting "
            "features. Use -1 for full-vocabulary logprobs if memory allows."
        ),
    )
    args = parser.parse_args()
    if args.num_requests <= 0 or args.bon_n <= 0 or args.output_len <= 0:
        parser.error("num-requests, bon-n, and output-len must be positive")
    if args.feature_checkpoint_interval < 0:
        parser.error("feature-checkpoint-interval must be non-negative")
    if args.feature_rolling_window <= 0:
        parser.error("feature-rolling-window must be positive")
    if args.feature_logprobs == 0 or args.feature_logprobs < -1:
        parser.error("feature-logprobs must be positive or -1")
    return args


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_path)
    prompt_rows = load_prompt_rows(Path(args.prompt_jsonl), args.num_requests)
    trace = load_or_initialize_trace(args, prompt_rows, output_path)
    if trace.get("complete"):
        print(f"Trace already complete: {output_path}", flush=True)
        return

    # The trace must not depend on any experimental scheduling policy.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_ENABLE_TAPER_PLUS"] = "0"

    from vllm import LLMEngine

    engine_args = EngineArgs.from_cli_args(args)
    engine = LLMEngine.from_engine_args(engine_args, enable_multiprocessing=False)

    completed_before = sum(
        branch is not None
        for request in trace["requests"]
        for branch in request["branches"]
    )
    total_branches = args.num_requests * args.bon_n
    print(
        f"Generating {args.dataset} seed={args.sampling_seed}: "
        f"resuming at {completed_before}/{total_branches} branches",
        flush=True,
    )

    for request_index, (row, request_trace) in enumerate(
        zip(prompt_rows, trace["requests"], strict=True)
    ):
        parent_seed = args.sampling_seed + request_index * args.sampling_seed_stride
        existing_branches = request_trace["branches"]
        if all(branch is not None for branch in existing_branches):
            continue
        if any(branch is not None for branch in existing_branches):
            raise RuntimeError(
                f"Partially completed logical request {request_index}; "
                "remove its partial branches before resuming"
            )
        internal_request_id = (
            f"trace-{args.dataset}-seed{args.sampling_seed}-req{request_index}"
        )
        branches = generate_one_request(
            engine,
            row["prompt"],
            internal_request_id,
            parent_seed,
            args,
        )
        request_trace["branches"] = branches
        write_trace_atomic(output_path, trace)
        completed_before += args.bon_n
        lengths = [branch["target_tokens"] for branch in branches]
        print(
            f"[{completed_before}/{total_branches}] request={request_index} "
            f"branch_lengths={lengths}",
            flush=True,
        )

    validate_complete_trace(trace, args)
    trace["complete"] = True
    trace["completed_branches"] = total_branches
    write_trace_atomic(output_path, trace)
    print(f"Completed trace: {output_path}", flush=True)


if __name__ == "__main__":
    main()
