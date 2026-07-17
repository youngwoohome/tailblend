#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Train nonlinear sibling rankers at fixed early-generation checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tailbon.predictor_gate import (  # noqa: E402
    FEATURE_SETS,
    HorizonExample,
    build_last_sibling_examples,
    split_name,
    train_finish_within_model,
)
from tailbon.trace import load_trace_root  # noqa: E402


class TailRanker(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values).squeeze(-1)


def grouped(rows: list[HorizonExample]) -> list[list[int]]:
    indices: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        indices[(row.group_id, row.checkpoint_tokens)].append(index)
    return list(indices.values())


def make_inputs(
    rows: list[HorizonExample],
    means: list[float],
    scales: list[float],
) -> torch.Tensor:
    values = []
    for row in rows:
        normalized = [
            0.0 if value is None else (value - mean) / scale
            for value, mean, scale in zip(row.features, means, scales)
        ]
        missing = [float(value is None) for value in row.features]
        values.append(normalized + missing)
    return torch.tensor(values, dtype=torch.float32)


def fit_scaler(rows: list[HorizonExample]) -> tuple[list[float], list[float]]:
    means = []
    scales = []
    for feature_index in range(len(rows[0].features)):
        values = [
            row.features[feature_index]
            for row in rows
            if row.features[feature_index] is not None
        ]
        mean = sum(values) / max(1, len(values))
        variance = sum((value - mean) ** 2 for value in values) / max(1, len(values))
        means.append(mean)
        scales.append(max(1e-6, math.sqrt(variance)))
    return means, scales


def ranking_metrics(
    rows: list[HorizonExample], scores: list[float]
) -> dict[str, float | int]:
    group_indices = grouped(rows)
    hit_at_1 = hit_at_2 = hit_at_4 = 0.0
    reciprocal_ranks = []
    pair_correct = pair_total = 0
    for indices in group_indices:
        ordered = sorted(
            indices, key=lambda index: (-scores[index], rows[index].sample_id)
        )
        positives = {index for index in indices if rows[index].label}
        hit_at_1 += float(bool(set(ordered[:1]) & positives))
        hit_at_2 += float(bool(set(ordered[:2]) & positives))
        hit_at_4 += float(bool(set(ordered[:4]) & positives))
        reciprocal_ranks.append(
            1.0
            / min(rank for rank, index in enumerate(ordered, 1) if index in positives)
        )
        for positive in positives:
            for negative in indices:
                if negative in positives:
                    continue
                pair_correct += int(scores[positive] > scores[negative])
                pair_correct += 0.5 * int(scores[positive] == scores[negative])
                pair_total += 1
    count = max(1, len(group_indices))
    return {
        "groups": len(group_indices),
        "mean_live_branches": sum(len(indices) for indices in group_indices) / count,
        "hit_at_1": hit_at_1 / count,
        "hit_at_2": hit_at_2 / count,
        "hit_at_4": hit_at_4 / count,
        "mrr": sum(reciprocal_ranks) / count,
        "pairwise_accuracy": pair_correct / max(1, pair_total),
    }


def within_group_ranks(rows: list[HorizonExample], scores: list[float]) -> list[float]:
    """Normalize heterogeneous model scores to sibling-local rank fractions."""
    ranks = [0.0] * len(rows)
    for indices in grouped(rows):
        ordered = sorted(
            indices, key=lambda index: (scores[index], rows[index].sample_id)
        )
        denominator = max(1, len(ordered) - 1)
        for rank, index in enumerate(ordered):
            ranks[index] = rank / denominator
    return ranks


def train_ranker(
    train_rows: list[HorizonExample],
    validation_rows: list[HorizonExample],
    *,
    hidden_size: int,
    epochs: int,
    learning_rate: float,
    seed: int,
) -> tuple[TailRanker, list[float], list[float], int]:
    random.seed(seed)
    torch.manual_seed(seed)
    means, scales = fit_scaler(train_rows)
    train_inputs = make_inputs(train_rows, means, scales)
    validation_inputs = make_inputs(validation_rows, means, scales)
    train_groups = grouped(train_rows)
    model = TailRanker(train_inputs.shape[1], hidden_size)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )

    best_state: dict[str, torch.Tensor] | None = None
    best_hit = -1.0
    best_epoch = 0
    stale = 0
    for epoch in range(epochs):
        model.train()
        random.shuffle(train_groups)
        optimizer.zero_grad()
        scores = model(train_inputs)
        losses = []
        for indices in train_groups:
            group_scores = scores[indices]
            positive_mask = torch.tensor(
                [bool(train_rows[index].label) for index in indices]
            )
            losses.append(
                torch.logsumexp(group_scores, dim=0)
                - torch.logsumexp(group_scores[positive_mask], dim=0)
            )
        loss = torch.stack(losses).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        if epoch % 5:
            continue
        model.eval()
        with torch.no_grad():
            validation_scores = model(validation_inputs).tolist()
        hit = float(ranking_metrics(validation_rows, validation_scores)["hit_at_1"])
        if hit > best_hit + 1e-6:
            best_hit = hit
            best_epoch = epoch
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= 20:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, means, scales, best_epoch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--feature-set", choices=sorted(FEATURE_SETS), default="full_relative"
    )
    parser.add_argument("--checkpoints", default="128,256,512,1024")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--split-seed", type=int, default=0)
    args = parser.parse_args()

    checkpoints = [int(value) for value in args.checkpoints.split(",")]
    seeds = [int(value) for value in args.seeds.split(",")]
    feature_names = FEATURE_SETS[args.feature_set]
    traces = load_trace_root(args.trace_root)
    examples, row_stats = build_last_sibling_examples(
        traces,
        feature_names=feature_names,
        min_checkpoint_tokens=min(checkpoints),
        checkpoint_stride=1,
    )
    output: dict[str, Any] = {
        "format": "tailbon_fixed_checkpoint_tail_ranker_v1",
        "feature_set": args.feature_set,
        "feature_count": len(feature_names),
        "checkpoints": checkpoints,
        "seeds": seeds,
        "split_seed": args.split_seed,
        "row_stats": row_stats,
        "results": {},
    }

    for checkpoint in checkpoints:
        checkpoint_rows = [
            row for row in examples if row.checkpoint_tokens == checkpoint
        ]
        splits = {
            name: [
                row
                for row in checkpoint_rows
                if split_name(row.split_key, seed=args.split_seed) == name
            ]
            for name in ("train", "validation", "test")
        }
        if any(not rows for rows in splits.values()):
            continue

        linear = train_finish_within_model(
            splits["train"], feature_names=feature_names, epochs=12, seed=0
        )
        linear_scores = linear.probabilities(splits["test"])
        runs = []
        mlp_test_scores = []
        for seed in seeds:
            model, means, scales, best_epoch = train_ranker(
                splits["train"],
                splits["validation"],
                hidden_size=args.hidden_size,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                seed=seed,
            )
            model.eval()
            with torch.no_grad():
                train_scores = model(
                    make_inputs(splits["train"], means, scales)
                ).tolist()
                test_scores = model(make_inputs(splits["test"], means, scales)).tolist()
            mlp_test_scores.append(test_scores)
            runs.append(
                {
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "train": ranking_metrics(splits["train"], train_scores),
                    "test": ranking_metrics(splits["test"], test_scores),
                }
            )

        test_hits = [float(run["test"]["hit_at_1"]) for run in runs]
        ranked_models = [
            within_group_ranks(splits["test"], scores)
            for scores in [linear_scores, *mlp_test_scores]
        ]
        ensemble_scores = [
            sum(model_scores[index] for model_scores in ranked_models)
            / len(ranked_models)
            for index in range(len(splits["test"]))
        ]
        output["results"][str(checkpoint)] = {
            "split_rows": {name: len(rows) for name, rows in splits.items()},
            "split_groups": {name: len(grouped(rows)) for name, rows in splits.items()},
            "random_hit_at_1": sum(
                1.0 / len(indices) for indices in grouped(splits["test"])
            )
            / len(grouped(splits["test"])),
            "linear_test": ranking_metrics(splits["test"], linear_scores),
            "rank_ensemble_test": ranking_metrics(splits["test"], ensemble_scores),
            "mlp_runs": runs,
            "mlp_hit_at_1_mean": sum(test_hits) / len(test_hits),
            "mlp_hit_at_1_min": min(test_hits),
            "mlp_hit_at_1_max": max(test_hits),
        }
        linear_hit = output["results"][str(checkpoint)]["linear_test"]["hit_at_1"]
        print(
            f"checkpoint={checkpoint} linear={linear_hit:.3f} "
            f"mlp_mean={sum(test_hits) / len(test_hits):.3f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
