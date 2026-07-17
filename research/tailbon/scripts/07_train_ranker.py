#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tailbon.trace import load_trace_root
from tailbon.training import train_pairwise_ranker


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup-tokens", type=int, default=128)
    parser.add_argument(
        "--feature-set",
        choices=["scheduler", "full"],
        default="scheduler",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = train_pairwise_ranker(
        load_trace_root(args.trace_root),
        output_path=args.output,
        warmup_tokens=args.warmup_tokens,
        feature_set=args.feature_set,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
