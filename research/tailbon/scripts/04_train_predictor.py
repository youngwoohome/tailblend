#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tailbon.trace import load_trace_root
from tailbon.training import train_logistic_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--label",
        choices=["group_max", "group_top2", "global_p90", "survive_horizon"],
        default="group_top2",
    )
    parser.add_argument("--warmup-tokens", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=512)
    parser.add_argument(
        "--checkpoint-mode",
        choices=["static", "dynamic"],
        default="static",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = train_logistic_model(
        load_trace_root(args.trace_root),
        output_path=args.output,
        label_name=args.label,
        warmup_tokens=args.warmup_tokens,
        horizon=args.horizon,
        checkpoint_mode=args.checkpoint_mode,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
