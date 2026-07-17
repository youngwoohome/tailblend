#!/bin/bash

set -euo pipefail

cd /rds/general/user/yj2425/home/tailblend

export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${TAIL_BLEND_CUDA_VISIBLE_DEVICES:-0}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

PYTHON="${PYTHON:-.venv-gpu/bin/python}"
MODEL="${MODEL:-Qwen/Qwen3.5-2B}"
DTYPE="${DTYPE:-float16}"
PROMPT_DIR="${PROMPT_DIR:-benchmark_outputs/tail_blend_generalization_prompts_80}"
OUTPUT_ROOT="${OUTPUT_ROOT:-benchmark_outputs/tail_blend_grid_sweep}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
NUM_REQUESTS="${NUM_REQUESTS:-80}"
TTFT_SLO="${TTFT_SLO:-180.0}"
TPOT_SLO="${TPOT_SLO:-0.20}"
TPOT_SLO_AGGREGATION="${TPOT_SLO_AGGREGATION:-p99}"
TAIL_BLEND_ADMISSION_MODE="${TAIL_BLEND_ADMISSION_MODE:-ttft_fair_guarded}"
TAIL_BLEND_PREEMPTION_MODE="${TAIL_BLEND_PREEMPTION_MODE:-full}"
IGNORE_EOS="${IGNORE_EOS:-0}"
FIRST_MODE="${FIRST_MODE:-tail_blend}"
SECOND_MODE="${SECOND_MODE:-irp_eager}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

read -r -a DATASETS <<< "${DATASETS_STR:-gsm8k mbpp longbench_qasper chat_ultrachat}"
read -r -a BON_VALUES <<< "${BON_VALUES_STR:-8}"
read -r -a REQUEST_RATES <<< "${REQUEST_RATES_STR:-0.5 1.0 2.0}"
read -r -a GPU_MEMORY_UTILIZATIONS <<< "${GPU_MEMORY_UTILIZATIONS_STR:-0.50}"
read -r -a OUTPUT_LENS <<< "${OUTPUT_LENS_STR:-4096}"
read -r -a SEEDS <<< "${SEEDS_STR:-0 1 2}"
read -r -a MODES <<< "${MODES_STR:-$FIRST_MODE $SECOND_MODE}"

echo "== host =="
hostname
echo "== gpu =="
nvidia-smi
echo "== python/cuda check =="
"$PYTHON" - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
print("cuda version", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available")
PY

run_mode() {
  local dataset="$1"
  local bon="$2"
  local request_rate="$3"
  local gpu_memory_utilization="$4"
  local output_len="$5"
  local seed="$6"
  local mode="$7"
  local prompt_jsonl="$PROMPT_DIR/${dataset}_${NUM_REQUESTS}.jsonl"
  local out_dir="$OUTPUT_ROOT/${dataset}_bon${bon}/rate${request_rate}_util${gpu_memory_utilization}_out${output_len}_seed${seed}/${mode}"
  local extra_args=()
  local common_args=()

  if [[ ! -f "$prompt_jsonl" ]]; then
    echo "missing prompt file: $prompt_jsonl" >&2
    exit 1
  fi

  mkdir -p "$out_dir"

  if [[ "$SKIP_EXISTING" == "1" \
        && -f "$out_dir/${mode}_summary.json" \
        && -f "$out_dir/${mode}_requests.csv" ]]; then
    echo "== Skipping existing dataset=$dataset bon=$bon request_rate=$request_rate gpu_memory_utilization=$gpu_memory_utilization output_len=$output_len seed=$seed mode=$mode -> $out_dir =="
    return
  fi

  common_args=(
    --model "$MODEL"
    --dtype "$DTYPE"
    --max-model-len "$MAX_MODEL_LEN"
    --gpu-memory-utilization "$gpu_memory_utilization"
    --max-num-seqs "$MAX_NUM_SEQS"
    --num-requests "$NUM_REQUESTS"
    --request-rate "$request_rate"
    --serial-fraction 0.0
    --output-len "$output_len"
    --ttft-slo "$TTFT_SLO"
    --tpot-slo "$TPOT_SLO"
    --tpot-slo-aggregation "$TPOT_SLO_AGGREGATION"
    --parallel-slo-mode logical
    --sampling-seed "$seed"
    --workload-seed "$seed"
    --enforce-eager
    --log-level WARNING
  )

  if [[ "$IGNORE_EOS" == "1" ]]; then
    common_args+=(--ignore-eos)
  fi

  if [[ "$mode" == "tail_blend" ]]; then
    extra_args=(
      --enable-tail-blend-preemption
      --tail-blend-preemption-mode "$TAIL_BLEND_PREEMPTION_MODE"
      --tail-blend-admission-mode "$TAIL_BLEND_ADMISSION_MODE"
    )
  fi

  echo "== Running dataset=$dataset bon=$bon request_rate=$request_rate gpu_memory_utilization=$gpu_memory_utilization output_len=$output_len seed=$seed mode=$mode -> $out_dir =="
  {
    echo "dataset=$dataset"
    echo "bon=$bon"
    echo "request_rate=$request_rate"
    echo "gpu_memory_utilization=$gpu_memory_utilization"
    echo "output_len=$output_len"
    echo "seed=$seed"
    echo "mode=$mode"
    echo "host=$(hostname)"
    echo "date=$(date -Is)"
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    echo "VLLM_USE_FLASHINFER_SAMPLER=$VLLM_USE_FLASHINFER_SAMPLER"
    echo "MODEL=$MODEL"
    echo "MAX_MODEL_LEN=$MAX_MODEL_LEN"
    echo "MAX_NUM_SEQS=$MAX_NUM_SEQS"
    echo "NUM_REQUESTS=$NUM_REQUESTS"
    echo "IGNORE_EOS=$IGNORE_EOS"
    echo "TPOT_SLO_AGGREGATION=$TPOT_SLO_AGGREGATION"
    echo "TAIL_BLEND_ADMISSION_MODE=$TAIL_BLEND_ADMISSION_MODE"
    echo "TAIL_BLEND_PREEMPTION_MODE=$TAIL_BLEND_PREEMPTION_MODE"
    echo "SKIP_EXISTING=$SKIP_EXISTING"
    nvidia-smi
  } > "$out_dir/env.log" 2>&1

  "$PYTHON" benchmarks/benchmark_taper_plus.py \
    --mode "$mode" \
    --bon-n "$bon" \
    --prompt-jsonl "$prompt_jsonl" \
    "${extra_args[@]}" \
    "${common_args[@]}" \
    --output-dir "$out_dir" \
    --result-json "$out_dir/${mode}_summary.json" \
    --raw-csv "$out_dir/${mode}_requests.csv" \
    2>&1 | tee "$out_dir/run.log"
}

for bon in "${BON_VALUES[@]}"; do
  for request_rate in "${REQUEST_RATES[@]}"; do
    for gpu_memory_utilization in "${GPU_MEMORY_UTILIZATIONS[@]}"; do
      for output_len in "${OUTPUT_LENS[@]}"; do
        for seed in "${SEEDS[@]}"; do
          for dataset in "${DATASETS[@]}"; do
            for mode in "${MODES[@]}"; do
              run_mode "$dataset" "$bon" "$request_rate" "$gpu_memory_utilization" "$output_len" "$seed" "$mode"
            done
          done
        done
      done
    done
  done
done

SUMMARY_CSV="${SUMMARY_CSV:-$OUTPUT_ROOT/sweep_summary_by_slo.csv}"
DATASET_LIST="${DATASETS[*]}"
BON_LIST="${BON_VALUES[*]}"
REQUEST_RATE_LIST="${REQUEST_RATES[*]}"
GPU_MEMORY_UTILIZATION_LIST="${GPU_MEMORY_UTILIZATIONS[*]}"
OUTPUT_LEN_LIST="${OUTPUT_LENS[*]}"
SEED_LIST="${SEEDS[*]}"
MODE_LIST="${MODES[*]}"
"$PYTHON" - <<PY
import csv
import json
from pathlib import Path

root = Path("$OUTPUT_ROOT")
datasets = "$DATASET_LIST".split()
bon_values = [int(value) for value in "$BON_LIST".split()]
request_rates = "$REQUEST_RATE_LIST".split()
gpu_memory_utils = "$GPU_MEMORY_UTILIZATION_LIST".split()
output_lens = "$OUTPUT_LEN_LIST".split()
seeds = "$SEED_LIST".split()
modes = "$MODE_LIST".split()
ttft_slo = float("$TTFT_SLO")
tpot_slo = float("$TPOT_SLO")
aggregations = ("max", "p99", "p95", "mean")
summary_csv = Path("$SUMMARY_CSV")


def as_bool(value):
    return str(value).lower() == "true"


def met_slo(row, aggregation):
    return (
        as_bool(row["finished"])
        and int(row["num_finished_branches"]) == int(row["expected_branches"])
        and float(row["ttft_s"]) <= ttft_slo
        and float(row[f"{aggregation}_tpot_s"]) <= tpot_slo
    )


fieldnames = [
    "dataset",
    "bon",
    "request_rate",
    "gpu_memory_utilization",
    "output_len",
    "seed",
    "mode",
    "aggregation",
    "met_slo_requests",
    "total_requests",
    "slo_attainment_pct",
    "goodput_tokens_s",
    "tpot_violations",
    "avg_ttft_s",
    "p99_ttft_s",
    "system_throughput_tokens_s",
    "preemption_count",
    "predictor_preemption_count",
    "duration_s",
    "output_dir",
]
summary_csv.parent.mkdir(parents=True, exist_ok=True)
with summary_csv.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for dataset in datasets:
        for bon in bon_values:
            for request_rate in request_rates:
                for gpu_memory_utilization in gpu_memory_utils:
                    for output_len in output_lens:
                        for seed in seeds:
                            config_dir = (
                                root
                                / f"{dataset}_bon{bon}"
                                / f"rate{request_rate}_util{gpu_memory_utilization}_out{output_len}_seed{seed}"
                            )
                            for mode in modes:
                                out_dir = config_dir / mode
                                metrics_path = out_dir / f"{mode}_summary.json"
                                raw_path = out_dir / f"{mode}_requests.csv"
                                if not metrics_path.exists() or not raw_path.exists():
                                    raise FileNotFoundError(out_dir)
                                metrics = json.loads(metrics_path.read_text())["metrics"]
                                rows = list(csv.DictReader(raw_path.open()))
                                duration_s = float(metrics["duration_s"])
                                for aggregation in aggregations:
                                    tpot_key = f"{aggregation}_tpot_s"
                                    good = [
                                        row for row in rows
                                        if met_slo(row, aggregation)
                                    ]
                                    writer.writerow({
                                        "dataset": dataset,
                                        "bon": bon,
                                        "request_rate": request_rate,
                                        "gpu_memory_utilization": gpu_memory_utilization,
                                        "output_len": output_len,
                                        "seed": seed,
                                        "mode": mode,
                                        "aggregation": aggregation,
                                        "met_slo_requests": len(good),
                                        "total_requests": len(rows),
                                        "slo_attainment_pct": 100.0 * len(good) / len(rows) if rows else 0.0,
                                        "goodput_tokens_s": sum(int(row["output_tokens"]) for row in good) / max(duration_s, 1e-9),
                                        "tpot_violations": sum(float(row[tpot_key]) > tpot_slo for row in rows),
                                        "avg_ttft_s": metrics["avg_ttft_s"],
                                        "p99_ttft_s": metrics["p99_ttft_s"],
                                        "system_throughput_tokens_s": metrics["system_throughput_tokens_s"],
                                        "preemption_count": metrics["preemption_count"],
                                        "predictor_preemption_count": metrics["predictor_preemption_count"],
                                        "duration_s": duration_s,
                                        "output_dir": str(out_dir),
                                    })
print(summary_csv)
PY

echo "== summary =="
cat "$SUMMARY_CSV"
