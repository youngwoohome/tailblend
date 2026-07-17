# TailBoN: BoN Scheduling Under KV-Cache Pressure

This directory contains the research harness, traces, experiment entrypoints,
analysis code, and curated evidence for TailBoN. The modified vLLM runtime lives
in the same repository, so this checkout is now self-contained at the source
code level.

Read this file before submitting experiments. The longer pre-consolidation
history is in [docs/HISTORY_AND_MIGRATION.md](docs/HISTORY_AND_MIGRATION.md).

## Research objective

Best-of-N (BoN) requests create multiple sibling decode branches from one
prompt. In the tested Qwen3.5 hybrid-cache configuration, physical cache growth
occurs in coarse 544-token units. Siblings share prompt length and start time,
so their cache phases can remain correlated. Under low KV headroom, tail events
with many same-parent boundary crossings create allocation bursts, preemption,
and recomputation waste.

The project asks:

> Can a deployable controller use cache geometry and live KV pressure to adjust
> decode concurrency, avoid allocation failure, and improve TTFT/TPOT SLO
> goodput for interactive BoN serving?

The main control variable is decode width, not output-length ordering. Oracle
length experiments are retained only as ablations and sanity bounds.

## Current status

What is validated:

1. Actual-engine telemetry shows tail-synchronized same-parent cache crossings.
2. Under high pressure, width control sharply reduces preemption and wasted
   computation relative to FCFS.
3. Boundary-aware admission reduces preemption but does not consistently beat
   Dynamic Width on parent completion.
4. Oracle remaining-length ordering does not beat a fixed width controller.
5. The geometry-derived Epoch Reservation controller improves closed-loop FCFS
   and removes almost all preemption, but remains slightly behind tuned
   Step-0.90.

What is not yet validated:

1. A steady-state open-loop SLO-goodput win.
2. A consistent win over Step-0.90.
3. A causal sibling-phase ablation. The previous grouped baseline had an exact
   replay mismatch and was deliberately removed during consolidation.
4. Runtime value from sibling-release prediction. Offline signal exists, but
   the current release-aware controller regressed badly.

The immediate task is FCFS-only steady-state pressure calibration. Do not run a
new paired method grid until that calibration brackets low, knee, and saturated
KV regimes.

## Repository layout

From the repository root:

```text
vllm/
  v1/core/sched/
    hybrid_memory_controller.py   Boundary-aware and Epoch policies
    tail_blend_controller.py      Runtime controller integration
    scheduler.py                  Scheduler hooks and telemetry
  v1/engine/parallel_sampling.py  Exact per-child replay hook

benchmarks/
  benchmark_taper_plus.py
  generate_tail_blend_replay_trace.py

research/tailbon/
  tailbon/                        Analysis and predictor package
  scripts/                        Runners, analyzers, and PBS entrypoints
  tests/                          Harness unit tests
  docs/evidence/                  Small, Git-tracked result summaries
  data/                           Large local traces, ignored by Git
  results/                        Large local telemetry, ignored by Git
```

## Where the three core mechanisms live

### Boundary-aware scheduling

Harness and experiment definitions:

- `scripts/06_run_vllm_oracle.py`
- `scripts/run_vllm_boundary_policy_n32.pbs`
- `scripts/run_vllm_boundary_survival_paired_n32.pbs`
- `scripts/11_analyze_boundary_policy.py`

Runtime implementation:

- `../../vllm/v1/core/sched/hybrid_memory_controller.py`
- `../../vllm/v1/core/sched/tail_blend_controller.py`
- `../../vllm/v1/core/sched/scheduler.py`

The policy classifies decode candidates as boundary-crossing or non-boundary.
It keeps non-boundary work eligible and limits immediate crossings by current
free physical blocks.

### Step-0.90

`step_090` is a harness label. It maps to:

```text
mode                  adaptive_width_fcfs
kv_high_watermark     0.90
kv_critical_watermark 1.00
width_curve           step
```

The PBS files provide these parameters. The generic utilization-to-width
implementation is `_auto_active_target()` in
`../../vllm/v1/core/sched/tail_blend_controller.py`.

Step-0.90 is a strong tuned heuristic baseline. It is not the final principled
method because 0.90 was selected by sweep rather than derived from a model.

### Exact replay traces

Trace files and validation:

- `data/raw_traces/`
- `tailbon/trace.py`
- `scripts/06_run_vllm_oracle.py`

Trace generation and engine replay:

- `../../benchmarks/generate_tail_blend_replay_trace.py`
- `../../benchmarks/benchmark_taper_plus.py`
- `../../vllm/v1/engine/parallel_sampling.py`

The runner places `tailbon_replay_lengths` in `SamplingParams.extra_args`.
`parallel_sampling.py` assigns one exact positive length to each child, sets
both `min_tokens` and `max_tokens`, and ignores EOS. Every real-engine analysis
must fail closed when observed child lengths or total output work differ from
the trace.

## Current method: Epoch Reservation

Epoch Reservation derives its horizon from cache geometry rather than a swept
utilization threshold.

Let:

- `L` be cache block size, 544 tokens in the current model;
- `H = ceil(L/2) = 272` be mean residual distance to a boundary;
- `d_i` be branch `i`'s exact distance to its next boundary;
- `G` be physical cache groups allocated per crossing;
- `F` be currently free physical blocks;
- `M` be eligible FCFS decode width.

Near-horizon demand is:

```text
D(H) = G * sum_i 1[d_i <= H]
```

If `D(H) <= F`, the controller leaves width unrestricted. Otherwise it starts
from:

```text
W_headroom = floor(M * F / D(H))
```

It lower-bounds progress by the largest live parent cohort and caps exact
next-step crossings by `floor(F/G)`. The active set remains an FCFS prefix.

Implementation: `../../vllm/v1/core/sched/hybrid_memory_controller.py`, policy
name `epoch_reservation`.

## Evidence summary

Curated machine-readable summaries are under `docs/evidence/`.

### Boundary telemetry

`docs/evidence/boundary_causality.json`:

| Metric | FCFS value |
| --- | ---: |
| Boundary steps | 4,291 / 15,376 (27.9%) |
| Decode allocation failures | 561 |
| Boundary allocation failures | 561 |
| Preemptions on boundary steps | 561 |
| Maximum boundary width | 24 |
| Maximum same-parent boundary width | 21 / 32 |
| Wasted output tokens | 1,869,588 |

The useful claim is tail synchronization under pressure. Allocation failure at
an allocation boundary is structurally expected and is not, by itself, a
contribution.

### Boundary-aware versus width control

`docs/evidence/boundary_policy.json`:

| Policy | BCT (s) | Mean parent (s) | Preemptions |
| --- | ---: | ---: | ---: |
| FCFS | 1,396.2 | 1,125.1 | 561 |
| Dynamic Width | 1,225.7 | 938.5 | 34 |
| Boundary-aware | 1,224.4 | 1,018.9 | 8 |

Boundary-aware is an important baseline but parent completion favors Dynamic
Width.

### Epoch closed-loop result

`docs/evidence/epoch_reservation_pilot.json`, three repeats:

- mean BCT gain versus FCFS: 9.54%
- mean parent-completion gain versus FCFS: 13.59%
- mean BCT relative to Step: -2.98%
- mean parent completion relative to Step: -4.71%
- mean preemptions: Epoch 0, Step 7, FCFS 561

Generalization in `docs/evidence/epoch_generalization.json` covered N=8/16/32
and memory utilization 0.85/0.90/0.95. Epoch stayed neutral at low pressure and
controlled N=32 pressure, but remained roughly 3.6-4.2% behind Step in the
aggregate pressure comparison.

### Results that stopped a direction

- `fixed_width_oracle_ranking.json`: keep Step FCFS ordering; drop length
  ranking. Oracle remaining-LPT caused 667 preemptions and severe regression.
- `auto_headroom.json`: pressure control collapsed useful width and hurt parent
  completion.
- `slack_headroom.json`: over 83% of steps deferred work and BCT roughly
  doubled.
- `remaining_predictor.json`: no nonzero coverage at the 90% or 95% safe hard
  release gate.
- `release_aware_epoch_failed.json`: zero safe-release blocks affected control,
  BCT regressed 39.6%, and planning consumed 32.8% of runtime.
- `open_loop_first_token_failed.json`: policy never activated because max KV
  usage was only about 0.19-0.56. Apparent sustainable-rate gains are invalid.

## Data and artifacts

`data/` and `results/` are intentionally ignored by Git. A clone contains code,
documentation, and curated evidence, but not large traces or scheduler CSVs.

Primary trace location:

```text
data/raw_traces/max_tokens_8192/bon32_seed0/
```

It should contain four datasets: Chat UltraChat, GSM8K, LongBench Qasper, and
MBPP. Verify the copied checksum manifest:

```bash
sha256sum data/raw_traces/SHA256SUMS
```

The known manifest hash at consolidation time was:

```text
6dfb48aeece8ba7a10827e1ca2d158d23326ef96a41dd166e9d2f9c1cc988d14
```

N=64 traces currently support release-prediction analysis, not a complete
actual-vLLM serving claim.

## Imperial Custom Computing migration

The consolidated source tree on the Imperial HPC is:

```text
/rds/general/user/yj2425/home/tailblend
```

On the Custom Computing machines, keep the reproducible working copy in the
permanent 200 GB allocation:

```text
/mnt/ccnas2/bdp/yj2425/tailblend
```

The current ignored TailBoN artifacts are about 2.2 GB, so both `data/` and
`results/` fit comfortably in the permanent allocation. Use
`/mnt/ccnas2/tdp/yj2425/` for regenerable model caches, virtual environments,
and future large temporary runs. Do not place them in `$HOME`.

Move the repository in two parts:

1. Commit and push all source, scripts, tests, documentation, and curated
   evidence from the HPC, then clone the repository into the BDP path.
2. Transfer the Git-ignored `research/tailbon/data/` and
   `research/tailbon/results/` directories separately with `rsync`.

From `ccgpu4`, after cloning the repository:

```bash
mkdir -p /mnt/ccnas2/bdp/yj2425/tailblend/research/tailbon/{data,results}

rsync -ah --info=progress2 --partial --append-verify \
  yj2425@login.cx3.hpc.imperial.ac.uk:/rds/general/user/yj2425/home/tailblend/research/tailbon/data/ \
  /mnt/ccnas2/bdp/yj2425/tailblend/research/tailbon/data/

rsync -ah --info=progress2 --partial --append-verify \
  yj2425@login.cx3.hpc.imperial.ac.uk:/rds/general/user/yj2425/home/tailblend/research/tailbon/results/ \
  /mnt/ccnas2/bdp/yj2425/tailblend/research/tailbon/results/
```

These commands assume the Custom Computing network can reach the HPC login
node. If that route is blocked, run the same transfer through a local staging
directory; do not use a non-resumable tar stream for the only copy.

After transfer, compare sizes and verify the trace manifest:

```bash
du -sh research/tailbon/data research/tailbon/results
sha256sum research/tailbon/data/raw_traces/SHA256SUMS
```

Recreate the Python environment on `ccgpu4`; never copy `.venv-gpu` from the
HPC because the CUDA and driver stacks may differ.

## Environment setup

The old server used:

```text
Python       3.12.13
torch        2.11.0+cu128
transformers 5.10.1
triton       3.6.0
model        Qwen/Qwen3.5-2B
```

From repository root:

```bash
uv venv --python 3.12 .venv-gpu
VLLM_USE_PRECOMPILED=1 uv pip install \
  --python .venv-gpu/bin/python -e . --torch-backend=auto
uv pip install \
  --python .venv-gpu/bin/python -e 'research/tailbon[predictor]'
```

Do not copy a virtual environment between machines with different CUDA or
driver stacks.

## PBS execution contract

Always submit from this directory:

```bash
cd /path/to/tailblend/research/tailbon
qsub scripts/run_vllm_steady_pressure_calibration_n32.pbs
```

PBS scripts derive paths as follows:

- `TAILBON_ROOT`, defaulting to `PBS_O_WORKDIR`
- `TAILBLEND_ROOT`, defaulting to two directories above `TAILBON_ROOT`
- `PYTHON`, defaulting to `$TAILBLEND_ROOT/.venv-gpu/bin/python`

Override those variables when the cluster does not preserve `PBS_O_WORKDIR`:

```bash
qsub -v \
TAILBON_ROOT=/path/to/tailblend/research/tailbon,\
TAILBLEND_ROOT=/path/to/tailblend,\
PYTHON=/path/to/tailblend/.venv-gpu/bin/python \
scripts/run_vllm_steady_pressure_calibration_n32.pbs
```

PBS resource headers and queue names remain cluster-specific.

## Immediate experiment: steady-state pressure calibration

Entry point:

```text
scripts/run_vllm_steady_pressure_calibration_n32.pbs
```

Configuration:

- FCFS only
- N=32, `max_num_seqs=512`, GPU memory utilization 0.90
- fixed 1,800-second Poisson arrival interval
- first 300 seconds discarded as warm-up
- rates 0.030, 0.040, 0.050, 0.060 parents/s
- three seeds per rate, 12 one-GPU array cells

Analyze with:

```bash
.venv-gpu/bin/python \
  research/tailbon/scripts/46_analyze_steady_pressure_calibration.py \
  --result-root \
  research/tailbon/results/steady_pressure_calibration/max_tokens_8192/bon_n_32/max_num_seqs_512/run_01
```

The analyzer requires:

1. three complete seeds at all four rates;
2. low pressure with mean p95 KV <=0.75;
3. a knee with mean p95 KV in [0.80, 0.94] and at least 1% KV>=0.90
   exposure;
4. saturation with mean p95 KV >=0.95;
5. three distinct recommended rates.

If these gates fail, recalibrate FCFS rates only. Do not submit paired policy
runs.

The old-cluster job `3307898[].pbs-7` was canceled during consolidation. PBS
jobs do not migrate with the repository.

## Evaluation after calibration

Use the same trace, arrival offsets, parent order, and seeds for:

1. FCFS
2. Step-0.90
3. Epoch Reservation
4. first-token-fair Epoch only after a pilot proves it activates under pressure

Report metrics in this order:

1. parent SLO attainment
2. `user_goodput_tokens_s`
3. p99 parent-first TTFT and parent branch-TPOT
4. preemptions and wasted/recomputed tokens
5. KV>=90/95% exposure and waiting growth
6. throughput and BCT as supporting metrics

Use at least three paired seeds. Do not infer sustainable-rate gains from one
32-parent threshold jump.

## Validation

From repository root:

```bash
.venv-gpu/bin/python -m pytest \
  research/tailbon/tests/test_online.py \
  research/tailbon/tests/test_steady_pressure_analysis.py -q

uvx ruff check \
  research/tailbon/tailbon \
  research/tailbon/scripts \
  research/tailbon/tests

for script in research/tailbon/scripts/*.pbs; do
  bash -n "$script" || exit 1
done
```

Before a full GPU array, run one cell or dry-run and verify:

- zero replay-length mismatches;
- scheduler CSV telemetry exists;
- arrival offsets span the requested fixed duration;
- KV usage changes over time;
- output JSON records `arrival_duration_s` and `arrival_parent_count`.

## Artifact retention policy

Keep in Git:

- runtime and harness source
- PBS scripts and analyzers
- tests
- this README and historical handoff
- small final analysis JSONs in `docs/evidence/`

Keep outside Git but transfer between servers:

- `data/raw_traces/`
- full result JSONs
- branch, parent, scheduler, and GPU CSV telemetry for valid experiments

Discard:

- virtual environments and Python caches
- PBS stdout copied into project root after its result JSON is verified
- invalid exact-replay experiments
- duplicate raw telemetry from a run whose policy never activated, after its
  analysis JSON and per-run result JSONs are retained

This policy preserves reproducibility without turning the repository into a
multi-gigabyte artifact store.
