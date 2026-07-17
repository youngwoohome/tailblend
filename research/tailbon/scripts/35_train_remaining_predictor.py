#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tailbon.remaining_predictor import train_boundary_predictor
from tailbon.trace import load_trace_root


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a censor-aware next-boundary completion predictor."
    )
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feature-set", default="branch_bon")
    parser.add_argument("--block-size", type=int, default=544)
    parser.add_argument("--min-checkpoint-tokens", type=int, default=128)
    parser.add_argument("--checkpoint-stride", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    summary = train_boundary_predictor(
        load_trace_root(args.trace_root),
        output_dir=args.output_dir,
        feature_set=args.feature_set,
        block_size=args.block_size,
        min_checkpoint_tokens=args.min_checkpoint_tokens,
        checkpoint_stride=args.checkpoint_stride,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "test_ranking": summary["test_ranking"],
                "safe_operating_points": summary["safe_operating_points"],
                "output": str(args.output_dir / "summary.json"),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
