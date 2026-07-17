# TailBoN Research and Server Migration Handoff

> Historical note: this document was written before TailBoN was consolidated
> into `tailblend/research/tailbon`. Paths and migration warnings below describe
> the old two-tree layout. Use `../README.md` for the current layout and commands.

Snapshot date: 2026-07-17 (Europe/London)

This document is the handoff for the BoN scheduling work spread across:

- `/rds/general/user/yj2425/home/tailbon`: experiment harness, traces, analyzers, and results
- `/rds/general/user/yj2425/home/tailblend`: modified vLLM runtime used by the experiments

## 0. Migration warning

Do not migrate only `tailbon`, and do not replace `tailblend` with a clean clone.

- `tailbon` is not a Git repository. Its scripts, tests, and results exist only as files.
- `tailblend` is at commit `2f969eba8b731a22bd2f958e8f1727e9f5c44e4b` on `main`, but has substantial uncommitted work:
    - 9 modified tracked files, approximately 1,596 insertions and 29 deletions
    - 26 untracked source, test, and benchmark files
    - important untracked files include `vllm/v1/core/sched/hybrid_memory_controller.py`, `oracle_mpc_controller.py`, `sibling_release_predictor.py`, and their tests
- Most PBS scripts contain absolute `/rds/general/user/yj2425/home/...` paths.
- The GPU experiments use `/rds/general/user/yj2425/home/tailblend/.venv-gpu/bin/python`, not `tailbon/.venv`.

The safest migration is an `rsync` of both working trees, including `tailblend/.git`, while rebuilding virtual environments on the new machine.

## 1. Current research state in one paragraph

The strongest validated result is that BoN siblings on Qwen3.5 exhibit tail-synchronized, coarse-grained KV growth: under high KV pressure, same-parent siblings can cross a 544-token hybrid-cache boundary together, producing bursty physical-block demand, preemption, and recomputation waste. Width/concurrency control is a substantially stronger lever than length-based active-set ordering. A geometry-derived `epoch_reservation` controller removes almost all preemption and improves closed-loop FCFS, but is still slightly worse than the tuned `step_090` heuristic. The open-loop interactive contribution is not yet established because the previous workload did not reach steady KV pressure. A corrected, FCFS-only steady-state pressure calibration is implemented and queued; method comparisons must wait until that calibration passes its pressure gates.

## 2. Intended paper direction

### Problem

Existing vLLM schedules parallel BoN branches largely as independent sequences. In the tested Qwen3.5 hybrid model, allocations occur in coarse 544-token units. Siblings share a prompt and begin together, so their cache phases can remain correlated. Under high resident concurrency, tail-synchronized crossings create more near-term physical-block demand than the remaining KV headroom can absorb. The result is allocation failure, preemption, recomputation, and degraded useful serving capacity.

The nontrivial claim is **not** merely that allocation failures occur on allocation-boundary steps. That is structurally expected in paged attention. The useful observations are:

1. Same-parent crossings are synchronized in the tail of the per-step demand distribution.
2. This synchronization becomes harmful when resident concurrency leaves little headroom.
3. Controlling decode width greatly reduces preemption and waste; changing ordering alone does not.
4. In interactive serving, the controller must preserve TTFT and TPOT SLO goodput, not merely reduce batch completion time.

### Target contribution

A deployable, pressure-aware elastic decode controller that derives its control horizon and demand estimate from cache geometry and live request phases, then chooses resident decode concurrency to avoid near-horizon allocation failure while preserving useful saturation.

The evaluation target is:

- parent-level TTFT and TPOT SLO attainment
- `user_goodput_tokens_s`
- preemptions and recomputed/wasted tokens
- KV pressure exposure and waiting growth
- closed-loop BCT and parent completion only as supporting batch metrics

Oracle length is an ablation or upper-bound signal, not the main method.

## 3. Validated mechanism evidence

Primary artifact:

`results/hybrid_boundary_causality/max_tokens_8192/bon_n_32/groups_per_dataset_08/max_num_seqs_512/run_02/boundary_analysis.json`

FCFS, BoN=32, `max_num_seqs=512`:

| Metric | Value |
| --- | ---: |
| Engine steps | 15,376 |
| Boundary steps | 4,291 (27.9%) |
| Decode allocation failures | 561 |
| Boundary allocation failures | 561 |
| Preemptions on boundary steps | 561 |
| Maximum boundary width | 24 |
| Maximum same-parent boundary width | 21/32 |
| Same-parent synchronization fraction | 0.65625 |
| FCFS wasted output tokens | 1,869,588 |
| FCFS BCT | 1,272.1 s in this run |

The boundary-demand distribution previously extracted from scheduler telemetry was tail-heavy:

- attempted crossings per boundary step: mean 2.01, p90 4, p99 12, max 24
- same-parent boundary width: mean 1.79, p90 4, p99 11, max 21
- failure-step free blocks: p50 3, p90 8

Safe paper wording:

> BoN does not continuously create large allocation bursts. Because siblings share a prompt and start together, their cache-boundary crossings become synchronized in the tail of per-step demand. Under low KV headroom, these tail events coincide with allocation failure, preemption, and recomputation waste.

Do not claim that all siblings always cross together.

## 4. Current principled method: Epoch Reservation

Implementation:

- `tailblend/vllm/v1/core/sched/hybrid_memory_controller.py`
- selection name: `epoch_reservation`
- runtime integration: `tailblend/vllm/v1/core/sched/tail_blend_controller.py`

Let:

- `L` be the physical cache block size; here `L=544` tokens
- `H=ceil(L/2)=272` be the mean residual distance to the next boundary
- `d_i` be branch `i`'s exact distance to its next boundary
- `G` be the number of physical KV-cache groups allocated by one crossing
- `F` be the current free physical blocks
- `M` be the eligible FCFS decode width

The near-horizon block demand is

```text
D(H) = G * sum_i 1[d_i <= H].
```

If `D(H) <= F`, all eligible decode work remains active. Otherwise the FCFS-prefix width is scaled approximately as

```text
W_headroom = floor(M * F / D(H)).
```

The final width is lower-bounded by the largest live parent cohort so that one parent can continue making progress and eventually release KV. Immediate boundary crossings are also capped by `floor(F/G)`. Non-decode work is always admitted.

Why this is preferable to `step_090` as a method description:

- `H` comes from block geometry, not a swept token horizon.
- intervention comes from predicted near-horizon demand versus free blocks, not a chosen KV-utilization threshold.
- ordering remains FCFS, so the method changes concurrency rather than introducing an unrelated length-priority objective.

Current limitation: the mean-residual model does not accurately credit future KV release and can be slightly more conservative than the best tuned threshold.

## 5. Main experiment results

### 5.1 Boundary-aware admission

Artifact:

`results/hybrid_boundary_policy/max_tokens_8192/bon_n_32/groups_per_dataset_08/max_num_seqs_512/run_02/boundary_policy_analysis.json`

| Policy | BCT (s) | Mean parent completion (s) | Preemptions | Wasted output tokens |
| --- | ---: | ---: | ---: | ---: |
| FCFS | 1,396.2 | 1,125.1 | 561 | 1,869,588 |
| Dynamic Width | 1,225.7 | 938.5 | 34 | 123 |
| Boundary-aware FCFS | 1,224.4 | 1,018.9 | 8 | 12,208 |

Conclusion: boundary-aware admission strongly reduces preemption and matches Dynamic Width on BCT, but its parent completion is worse. It is a useful mechanism baseline, not the final method.

The later sibling-survival variant also did not help. In its paired result, Dynamic Width was best overall; boundary-aware and sibling-survival had 8 preemptions each, but worse parent completion than Dynamic Width.

### 5.2 Fixed-width oracle ordering

Artifact:

`results/fixed_width_oracle_ranking/max_tokens_8192/bon_n_32/groups_per_dataset_08/max_num_seqs_512/run_01/fixed_width_oracle_ranking_analysis.json`

Decision: `keep_step_fcfs_and_drop_length_ranking`.

- Step mean BCT: 1,212.5 s; mean parent completion: 922.1 s
- boundary-safe ranking improved BCT by only 0.38% and worsened parent completion by 1.54%
- oracle remaining-LPT was disastrous: BCT 1,608.1 s, 667 preemptions, 2,827,990 preempted output tokens
- oracle SPT and oracle release-efficiency did not beat the Step baseline

Conclusion: exact length/order information is not the main leverage once width is controlled.

### 5.3 AutoHeadroom and SlackHeadroom

Artifacts:

- `results/auto_headroom/.../auto_headroom_analysis.json`
- `results/slack_headroom/.../slack_headroom_analysis.json`

`auto_headroom` removed severe pressure but collapsed admitted width too far. H16 had BCT 1,412.6 s but mean parent completion 1,176.8 s, 8.5% worse than the Step mean. Pressure-step median width was around 27 versus about 237 for Step.

`slack_headroom` was substantially worse: H16/H32 BCT was about 2,700 s, GPU utilization fell to about 50%, and more than 83% of steps deferred boundary work. Avoiding every preemption by throttling is not success.

Conclusion: a controller needs both a safety constraint and a useful-saturation/progress constraint.

### 5.4 Epoch Reservation closed-loop pilot

Artifact:

`results/epoch_reservation_pilot/max_tokens_8192/bon_n_32/groups_per_dataset_08/max_num_seqs_512/run_01/epoch_reservation_analysis.json`

Three repeats:

- mean BCT gain versus FCFS: +9.54%
- mean parent-completion gain versus FCFS: +13.59%
- mean BCT versus Step: -2.98%
- mean parent completion versus Step: -4.71%
- mean preemptions: Epoch 0, Step 7, FCFS 561
- Epoch pressure-active fraction: 36.5%

Decision at the time: proceed to generalization. This is a real closed-loop success against FCFS, but not a win over the tuned Step heuristic.

### 5.5 Epoch generalization

Artifact:

`results/epoch_reservation_generalization/max_tokens_8192/groups_per_dataset_08/max_num_seqs_512/run_01/epoch_generalization_analysis.json`

The sweep covered BoN 8/16/32 and memory utilization 0.85/0.90/0.95 with three repeats. Low-pressure N=8/N=16 cases were mostly neutral and had no preemption. In N=32 pressure regimes Epoch reduced FCFS preemption drastically, but the aggregate pressure comparison remained slightly behind Step:

- mean pressure BCT gain versus Step: -3.61%
- mean pressure parent-completion gain versus Step: -4.17%

The analyzer decision was `proceed_to_open_loop`, meaning the method was stable enough to test interactively, not that it had beaten every baseline.

### 5.6 Original open-loop calibration

Artifact:

`results/epoch_open_loop_calibration/max_tokens_8192/bon_n_32/max_num_seqs_512/run_01/open_loop_calibration_analysis.json`

Rates 0.05, 0.075, 0.10, and 0.125 parent requests/s all hit max KV usage 1.0 and 2,392-3,690 preemptions. The sweep failed to bracket low/knee/high pressure and returned `adjust_arrival_rates`.

The derived SLOs were:

- TTFT SLO: 3.2711 s
- TPOT SLO: 0.05011 s

### 5.7 First-token open-loop experiment

Artifact:

`results/epoch_open_loop_first_token/max_tokens_8192/bon_n_32/max_num_seqs_512/run_01/epoch_first_token_analysis.json`

This result must not be used as evidence of controller value.

- rates: 0.005, 0.015, 0.025 parent requests/s
- only one 32-parent repetition per run
- max KV usage was only about 0.19-0.56
- pressure-active fraction was 0
- preemptions were 0
- `policy_activated=false`
- analyzer decision: `open_loop_gate_failed`

The reported +50.7% mean gain versus FCFS is an SLO-threshold/counting artifact: one parent is 3.125% of only 32 parents, and the policy never activated. TTFT was generally below its SLO; TPOT was the binding metric at medium/high load.

Root cause: the pre-submit gate used token offered-load ratio rather than actual resident block-time, and repetition-count arrivals ended before a steady resident population formed.

### 5.8 Length and sibling-release prediction

Remaining-length hard gate:

`results/remaining_predictor_analysis.json`

- best branch+BoN PR-AUC: 0.4422
- after four completed siblings: PR-AUC 0.4747
- 90% and 95% safe hard-release coverage: 0
- decision: `ranking_or_probabilistic_credit_only`

This predictor is not safe enough to directly free/release cache based on a hard decision.

Sibling-release multisplit gate:

`results/sibling_release_predictor/bon_n_32_multisplit_stratified/multisplit_gate.json`

- observed 8 of 32 siblings, 24 still live
- mean MAE reduction versus global model: 16.5%
- mean safe-release capture: 31.0%
- minimum lower-bound safety across splits: 95.9%
- all five split seeds improved; offline gate passed

N=64 scaling:

`results/sibling_release_scaling/paired_80_seed0/scaling_comparison.json`

- observe 16 of 64, 48 still live
- normalized learned MAE: 0.0631 versus N=32's 0.0852
- safe-release capture: 41.7% versus N=32's 30.3%
- scaling gate passed

Important limitation: the N=64 artifacts are small release-prediction traces, not yet a full N=64 actual-vLLM serving evaluation.

Runtime release-aware pilot:

`results/analytic_release_epoch_pilot/max_tokens_8192/bon_n_32/groups_08_11/max_num_seqs_512/run_01/analysis.json`

- predicted safe release blocks affecting control: 0
- BCT regressed by 39.6%
- mean parent completion regressed by 39.7%
- planning overhead fraction: 32.8%
- decision: `stop_analytic_release_estimator_as_main_method`

Conclusion: offline release predictability exists, especially as N grows, but the current runtime integration did not convert it into scheduler value. Do not present the predictor as the method.

### 5.9 Sibling phase ablation validity failure

Results exist under:

`results/sibling_phase_ablation/max_tokens_8192/bon_n_32/groups_per_dataset_08/max_num_seqs_512/run_01`

However, `scripts/30_analyze_sibling_phase_ablation.py` correctly fails closed because the `grouped` baseline replay is invalid:

- expected output tokens: 4,143,776
- actual output tokens: 258,188
- each logical parent returned only one actual branch length instead of 32
- `branch_aligned`, `branch_staggered`, and `branch_random` do match exact total work

Therefore this experiment does **not** currently establish causal sibling-phase evidence. Fix the grouped replay wiring and rerun before citing it.

## 6. Corrected steady-state calibration now pending

New files:

- `tailbon/online.py`: `poisson_arrival_offsets_for_duration()`
- `scripts/06_run_vllm_oracle.py`: `--arrival-duration-s`
- `scripts/46_analyze_steady_pressure_calibration.py`
- `scripts/run_vllm_steady_pressure_calibration_n32.pbs`
- `tests/test_steady_pressure_analysis.py`
- additions to `tests/test_online.py`

Design:

- FCFS only; no method is compared during calibration
- N=32, max sequences 512, GPU memory utilization 0.90
- fixed 1,800 s Poisson arrival window
- discard the first 300 s as warm-up
- rates: 0.030, 0.040, 0.050, 0.060 parent requests/s
- three independent arrival/order seeds per rate
- 12 independent one-GPU PBS array cells

Pressure gates in the analyzer:

1. All four rates must have three valid seeds.
2. A low-pressure point must have mean p95 KV usage at most 0.75.
3. A knee point must have mean p95 KV usage in [0.80, 0.94] and at least 1% exposure at KV usage >=0.90.
4. A saturation point must have mean p95 KV usage at least 0.95.
5. Low, knee, and saturation recommendations must be three distinct rates.

If any gate fails, run another FCFS-only rate calibration. Do not launch paired method jobs.

Current PBS status as of this document:

```text
job: 3307898[].pbs-7
queue: v1_gpu72
submitted: 2026-07-15 23:57 Europe/London
state: 12 queued, 0 running
resources per cell: 1 GPU, 4 CPU, 32 GB, walltime 8 h
```

The job is valid but the GPU queue is heavily congested. The array does not require 12 GPUs simultaneously. Migrating files does not migrate this PBS job; check or cancel it explicitly before abandoning the old server.

Status commands:

```bash
qstat -t 3307898[].pbs-7
qstat -f 3307898[].pbs-7
```

After completion:

```bash
cd /rds/general/user/yj2425/home/tailbon
.venv/bin/python scripts/46_analyze_steady_pressure_calibration.py \
  --result-root results/steady_pressure_calibration/max_tokens_8192/bon_n_32/max_num_seqs_512/run_01
```

## 7. What should happen next

### Step 1: finish pressure calibration

Run or recover the 12 FCFS calibration cells and apply the analyzer gates. Do not choose arrival rates from token throughput or a single peak-KV observation.

The relevant steady-state quantity is resident block-time:

```text
E[resident KV blocks] ~= lambda * E[integral K_parent(age) da].
```

### Step 2: paired interactive evaluation only after the gate passes

At each selected low/knee/saturation rate, use identical arrival offsets, parent order, traces, and seeds for:

1. FCFS vLLM
2. `step_090` as the strong tuned heuristic baseline
3. `epoch_reservation` as the geometry-derived method
4. a first-token-fair Epoch variant only if it changes behavior in a pressure-activated dry/pilot run

Primary reporting order:

1. parent SLO attainment
2. `user_goodput_tokens_s`
3. p99 parent-first TTFT and p99 parent branch-TPOT
4. preemptions, wasted/recomputed tokens, KV pressure exposure
5. throughput/BCT only as secondary metrics

Use at least three paired seeds. Report each rate/seed pair and confidence intervals; do not infer a sustainable-rate gain from a 32-parent threshold jump.

### Step 3: decide whether Epoch is sufficient

Continue only if Epoch improves FCFS SLO goodput under the knee/saturation regimes without a meaningful low-load regression and is competitive with Step. If it only removes pressure by lowering useful width, stop and redesign the progress/saturation constraint.

### Step 4: N=64 only as stress/generalization

N=64 may increase pressure at lower parent arrival rates and provides more sibling observations, but it is not a substitute for valid N=32 steady-state calibration. Generate full exact-replay N=64 serving traces before making actual-engine N=64 claims.

## 8. Ideas to keep versus stop

Keep:

- synchronized coarse KV growth as the motivation
- width/concurrency control as the main actuator
- Epoch Reservation as the current principled method candidate
- Step-0.90 as a strong heuristic baseline
- predictor/release results as an ablation showing signal exists but is difficult to operationalize
- pressure-triggered confidence-based branch shedding as a future direction only if output quality/vote accuracy can be measured

Stop as main-method directions:

- oracle LPT/SPT/release ordering
- oracle MPC as the paper contribution
- current AutoHeadroom and SlackHeadroom implementations
- current analytic release-aware Epoch implementation
- hard remaining-length release decisions with zero safe coverage
- interpreting the invalid sibling-phase run

## 9. Paper contribution status

What is currently defensible:

1. **Measurement contribution:** strong actual-engine evidence for tail-synchronized same-parent cache growth and pressure-time preemption/waste in BoN on a hybrid-cache model.
2. **Design insight:** controlling resident decode width matters more than oracle length ordering, and a controller must balance allocation safety with useful saturation.
3. **Method candidate:** a cache-geometry-derived Epoch Reservation controller that robustly improves closed-loop FCFS and removes almost all preemption without swept utilization thresholds.

What is not yet complete:

1. A validated interactive/open-loop SLO-goodput win under correctly bracketed steady-state pressure.
2. A consistent win over the strong Step-0.90 heuristic.
3. A valid causal sibling-phase ablation.
4. A demonstrated runtime benefit from deployable sibling-length/release prediction.

The paper is therefore not ready to claim a complete end-to-end method, but it has a real problem, strong mechanism evidence, several useful negative results, and a principled controller candidate.

## 10. Code and artifact map

### `tailbon` harness

- `scripts/06_run_vllm_oracle.py`: central real-vLLM replay runner and policy CLI
- `tailbon/online.py`: Poisson arrival generation and SLO/goodput helpers
- `tailbon/trace.py`: trace loading and exact-work validation
- `tailbon/remaining_predictor.py`: boundary completion predictor and safe-threshold logic
- `tailbon/sibling_release_predictor.py`: sibling release model and conformal lower bounds
- `scripts/10` through `46`: experiment-specific analyzers
- `scripts/run_vllm_*.pbs`: PBS entrypoints
- `results/`: JSON summaries plus branch/parent/GPU/scheduler CSV telemetry
- `data/raw_traces/max_tokens_8192/bon32_seed0`: primary full N=32 traces
- `data/raw_traces/max_tokens_8192/bon64_seed0`: small N=64 release-prediction traces

### `tailblend` modified vLLM

Most relevant files:

- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/tail_blend_controller.py`
- `vllm/v1/core/sched/hybrid_memory_controller.py`
- `vllm/v1/core/sched/sibling_release_predictor.py`
- `vllm/v1/core/sched/oracle_mpc_controller.py`
- `vllm/v1/engine/parallel_sampling.py`
- `vllm/v1/metrics/stats.py`
- `vllm/envs.py`
- `benchmarks/benchmark_taper_plus.py`

The replay hook passes exact per-child lengths through `SamplingParams.extra_args` / `tailbon_replay_lengths`. Preserve this wiring and keep exact-length mismatch checks fail-closed.

## 11. Data and storage inventory

Approximate sizes on the old server:

```text
tailbon/data       1.2 GB
tailbon/results    2.0 GB
tailbon/scripts    2.2 MB
tailbon package    0.9 MB
tailbon tests      0.5 MB
tailblend tree     2.1 GB excluding .git and .venv-gpu
tailblend/.git     453 MB
Qwen3.5-2B cache   4.3 GB (optional to copy; can re-download)
```

`data/raw_traces/max_tokens_8192/bon32_seed0` contains four large traces:

- Chat UltraChat: about 188 MB
- GSM8K: about 140 MB
- LongBench Qasper: about 113 MB
- MBPP: about 155 MB

The existing trace checksum manifest is `data/raw_traces/SHA256SUMS`.

## 12. Migration procedure

Example, replacing `NEW_SERVER:/path/to/home` as appropriate:

```bash
# Preserve the entire non-Git TailBoN project, including traces and results.
rsync -a --info=progress2 \
  --exclude '.venv/' --exclude '__pycache__/' \
  /rds/general/user/yj2425/home/tailbon/ \
  NEW_SERVER:/path/to/home/tailbon/

# Preserve the dirty vLLM working tree and .git metadata.
rsync -a --info=progress2 \
  --exclude '.venv/' --exclude '.venv-gpu/' --exclude '__pycache__/' \
  /rds/general/user/yj2425/home/tailblend/ \
  NEW_SERVER:/path/to/home/tailblend/
```

After transfer, compare:

```bash
du -sh /path/to/home/tailbon/{data,results,scripts,tailbon,tests}
cd /path/to/home/tailblend
git status --short
git rev-parse HEAD
```

Update embedded paths:

```bash
cd /path/to/home/tailbon
rg -n '/rds/general/user/yj2425/home' scripts
```

PBS headers and queue names are cluster-specific. Update `#PBS` resource directives or convert them to the new scheduler before submission.

## 13. Environment reconstruction

Current important versions:

```text
Python       3.12.13
torch        2.11.0+cu128
transformers 5.10.1
triton       3.6.0
vllm         editable from /rds/general/user/yj2425/home/tailblend
model        Qwen/Qwen3.5-2B
```

Do not copy the old virtual environments across machines with different CUDA/driver stacks. Rebuild with `uv`:

```bash
cd /path/to/home/tailblend
uv venv --python 3.12 .venv-gpu
VLLM_USE_PRECOMPILED=1 uv pip install \
  --python .venv-gpu/bin/python -e . --torch-backend=auto

cd /path/to/home/tailbon
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[predictor]'
```

Then change every PBS `PYTHON` default to the new `tailblend/.venv-gpu/bin/python`.

## 14. Post-migration validation

Run CPU-side harness tests first:

```bash
cd /path/to/home/tailbon
.venv/bin/python -m pytest \
  tests/test_online.py \
  tests/test_steady_pressure_analysis.py -q
```

The latest validation on the old server was `7 passed`, plus successful Ruff, Python compile, PBS `bash -n`, and all 12 calibration array dry-runs.

Then validate vLLM import and model visibility on a GPU node before submitting a full array:

```bash
/path/to/home/tailblend/.venv-gpu/bin/python -c \
  'import torch, vllm; print(torch.__version__, vllm.__file__)'
```

Submit one calibration array cell or a shortened dry-run first. Confirm:

- exact replay length mismatch count is zero
- scheduler CSV telemetry is produced
- KV usage changes over time
- arrival offsets span the requested fixed duration
- output JSON records `arrival_duration_s` and `arrival_parent_count`

Only then submit the complete calibration grid.
