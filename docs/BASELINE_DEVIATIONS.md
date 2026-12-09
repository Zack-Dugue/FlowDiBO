# DiBO reference and comparison protocol

## Pinned source

FlowDiBO calls commit `31ff265563a01a13c34c3038cc13f84c60a9e5a0` from a separately obtained checkout. The adapter verifies the revision and tracked source. Published-task arguments are transcribed from the launch script into `configs/paper_dibo/`. The checkout has no tracked redistribution license. [Official source](https://github.com/umkiyoung/DiBO/tree/31ff265563a01a13c34c3038cc13f84c60a9e5a0) · [Launch script](https://github.com/umkiyoung/DiBO/blob/31ff265563a01a13c34c3038cc13f84c60a9e5a0/baselines/scripts/dibo.sh)

| Item | Reference behavior |
|---|---|
| Task setup | 200D and 400D Ackley, Rastrigin, Rosenbrock and Levy profiles, and 100D RoverPlanning |
| Synthetic budgets | 200 initial, 100 designs per batch, 10,000 total |
| Rover budget | 100 initial, 50 designs per batch, 2,000 total |
| Reward scale | Recomputed mean and std from the active training buffer |
| Training | Reward-weighted minibatch sampling, fresh proxy ensemble and diffusion prior, and RTB with a new posterior per round |
| Candidate pool | `batch_size * num_proposals**2` with filtering enabled, yielding 100 candidates per query at the default setting of 10 |
| Postprocessing | Prior-likelihood estimator inside the score, exponential-score local refinement and density-based ranking |
| Buffer | Upstream top-reward truncation, with task sizes set by the launch script |

## Launch adaptation

`dibo_official` executes the pinned upstream module. The worker observes its initialization and round log events, turns off remote W&B tracking, and exports the final design and reward arrays. The upstream script saves its own reward arrays only in 1,000-query increments. Capturing the final in-memory arrays enables a complete ledger for smoke budgets and other whole-batch budgets. Training, candidate generation and postprocessing use the source as checked out.

The verified compatibility environment uses Python 3.12 and the versions in `configs/paper_dibo/requirements.txt`. The original repository README specifies an older environment. Its eager imports of gym, celer, sparse-ho, and related packages are required even on a synthetic launch. The dependency file also pins torchdiffeq, which the source imports. The checked runs cover Ackley smoke and Rover objective parity. Original large-scale results require a separate reproduction run.

`dibo_warm` adds parameter reuse through an opt-in constructor hook. It carries the chosen proxy, prior score model and/or posterior residual network parameters across rounds. Fresh optimizers, the current round’s proxy and prior dependencies, and a fresh log partition parameter remain part of the ablation. DiBO’s dynamic input and reward scaling is still active in warm trials. Use matching flags and seeds, and report which components were reused.

## Two comparison levels

1. **Matched task.** Run the pinned DiBO profiles and the FlowDiBO profiles with the same objective, initial seeds, dimensions, budget, and batch sizes. The surrogate, design prior, coordinate measure, temperature and postprocessing are method-specific. Very large official proposal pools and local search should be timed explicitly in any end-to-end comparison. The synthetic functions were checked numerically against BoTorch’s reference functions, and RoverPlanning uses the upstream objective itself.
2. **Matched target.** `matched-dibo` fits one upstream diffusion prior on analytic-case designs. The same frozen prior and acquisition energy define the target for importance resampling, CFM and upstream QFlow RTB. The harness sets RTB alpha to one so the supplied energy and beta are shared exactly. It compares samples to a separately drawn, importance-weighted reference pool, whose ESS is reported. This is a sampler comparison with independent reference draws. Its finite-pool reference is a Monte Carlo estimate. The analytic harness provides exact or quadrature references for the density-aware SMC methods.

The script’s two-round CPU smoke preserves the structure of the official run with deliberately small networks and budget. It verifies the integration and ledger, while the published-size profiles encode the author settings for subsequent GPU reproduction. The optional external baselines Diffusion-BBO and FMTR remain in the literature review.
