# Verification status

## Completed

| Check | Result |
|---|---|
| CPU pytest suite | 65 passed on Python 3.12.16 and PyTorch 2.7.1+cpu |
| CUDA test cases | 2 skipped because this environment had no CUDA GPU |
| CPU smoke | 16 completed trials across eight methods and two dimensions, with 704 recorded queries |
| Reduced paired CPU pilot | 54 completed trials, 4,320 recorded queries and two task-level timing reports |
| Analytic sampler sweep | 57 completed runs over Gaussian, changing-prior quadratic, mixture reversal and bounded grid targets |
| Upstream DiBO smoke | Pinned official and warm runs each completed 12 queries and exported their complete ledgers |
| Shared diffusion target | Pinned RTB, fresh CFM and prior IS ran against the same frozen prior and acquisition with an independent importance-weighted reference |
| Pinned objective / scale checks | BoTorch synthetic value parity and 100D Rover initialization/RNG parity passed. A tiny 400D rotated Rosenbrock pipeline completed. |
| Launcher | CPU dispatch passed for both a FlowDiBO and a DiBO manifest. Node and array scripts passed shell syntax checks. |
| Code checks | Ruff lint and format checks passed. |

Tests cover sign conventions, initial design pairing, partial batches, two kinds of run recovery, stable log weights, non-diagonal analytic tilts, weighted CFM, solver order, map inverses and Jacobians, invariant MH, target snapshots, fallbacks, all core algorithms, optional BoTorch TuRBO and official baseline launch. Details and run evidence are in [results](results/).

## Commands executed

~~~bash
FLOWDIBO_TEST_UPSTREAM=/path/to/the/pinned/DiBO pytest -q
ruff check .
ruff format --check .
bash scripts/smoke.sh runs/smoke-verified

flowdibo sweep --config configs/pilot_cpu.yaml \
  --methods random,sobol,prior_is,fm_fresh,fm_warm,seq_resample,seq_fm,seq_smc,seq_transport_smc \
  --seeds 0:3 --tasks rastrigin:20,rosenbrock:50 --device cpu \
  --output runs/pilot-verified --execute
flowdibo aggregate --runs-dir runs/pilot-verified --output results/pilot_cpu
flowdibo plot --input results/pilot_cpu --output results/pilot_cpu/figures

flowdibo dibo-run --config configs/paper_dibo/smoke.yaml \
  --checkout /path/to/the/pinned/DiBO --device cpu --threads 1 --output runs/upstream-final/official
flowdibo dibo-run --config configs/paper_dibo/smoke.yaml \
  --checkout /path/to/the/pinned/DiBO --device cpu --threads 1 \
  --warm proxy,prior,posterior --output runs/upstream-final/warm

flowdibo matched-dibo --config configs/analytic.yaml --checkout /path/to/the/pinned/DiBO \
  --case gaussian_tilt --width 64 --diffusion-steps 12 --prior-updates 60 --rtb-updates 100 \
  --reference-count 8192 --set particles.count=512 --set particles.prior_proposal_count=4096 \
  --set flow.updates_initial=125 --output results/analytic/dibo_matched_smoke.json
~~~

The path in the commands represents the separately installed checkout. The actual commands ran in the tested CPU environment.

## Evidence boundaries

The A100 and cluster paths require hardware verification. Published-size DiBO reproduction and full-budget main experiments are pending. The current quantitative evidence comes from the small CPU pilot and analytic experiments. Continuous neural ODE likelihoods, MuJoCo, LassoBench, Diffusion-BBO and FMTR are outside the first runtime release. The corrected sampler uses discrete, analytically invertible couplings. See [baseline protocol](docs/BASELINE_DEVIATIONS.md) and the [pilot memo](docs/DECISION_MEMO.md).
