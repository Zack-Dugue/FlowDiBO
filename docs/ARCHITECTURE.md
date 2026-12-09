# FlowDiBO architecture

## Deliverable and research boundary

This repository tests whether sequential reuse of acquisition distributions improves the quality–compute tradeoff of online black-box optimization. It starts with paired synthetic experiments, an analytic sampler harness, and an isolated launch path for the authors’ DiBO baseline. The first production profile sizes networks for a single A100. An eight-GPU allocation runs eight independent trials, with one process, RNG state and output directory per trial.

The reference is Yun et al., ICML 2025, and the official checkout at `31ff265563a01a13c34c3038cc13f84c60a9e5a0`. The checkout has no redistribution license in its tracked tree. The integration calls code from a separately obtained checkout. Its original training, RTB, local search, filtering and scoring stay under the upstream entry point. Read the committed DiBO source and scripts for exact reproduction settings. [Paper](https://proceedings.mlr.press/v267/yun25a.html) · [Reference checkout](https://github.com/umkiyoung/DiBO/tree/31ff265563a01a13c34c3038cc13f84c60a9e5a0)

## Component ownership

| Component | Contract |
|---|---|
| `objectives` | A bounded physical domain and evaluator. `BudgetOracle` validates a whole batch and charges it once. The evaluator owns task functions, seeds, optional observation noise and any known optimum. |
| `data` | Append-only evaluated designs and signed rewards, a training view with a declared replay policy, and objective units frozen from the initial observations. |
| `models` | Batched independent regressors, continuous-time velocity MLP, and invertible affine coupling. Models accept latent coordinates. |
| `inference` | Acquisition snapshots, fitted priors, endpoint resampling, ODE integration, particles, tempered SMC, and MH. The only inputs are models, known analytic densities, and the tensors used by inference. |
| `optimizers` | Proposal and observation interfaces for each method. The optimizer sees the archive and bounds. The runner holds the oracle. |
| `selection` | Scoring, latent local refinement and batch selection downstream of the unfiltered inference particles. |
| `runner` and `storage` | Seed isolation, authoritative query sequence, pending evaluation journal, atomic checkpoint, timing and deterministic log repair. |
| `upstream` | Revision check, official command setup and artifact collection. Optional task wrappers use the declared upstream objective or matching synthetic definitions. |
| `cli`, `experiments`, `reporting` | Strict YAML and CLI overrides, manifests, per-GPU workers, aggregation and plots. |

## Coordinates and posterior

For each physical design \(x\in[l,h]\), learning operates in \(z=\operatorname{logit}((x-l)/(h-l))\). The encoder moves initial input endpoints to the representable interior and counts that adjustment. The decoder uses the sigmoid in double precision and records any numerical saturation. Densities and Jacobians in the core inference code are with respect to latent Lebesgue measure. An optional uniform physical prior includes the logit transform Jacobian. Upstream code uses its own normalized Sobol designs and per-round affine scaling. The paper-task profile matches bounds, unshifted functions, and upstream’s float32 Sobol draw before conversion to double precision.

Each round fits an ensemble on one frozen initial reward scale. Acquisition snapshots carry the ensemble, prior, acquisition rule, inverse temperature, and round version. A warm fit starts from a copy of the previous model weights and gets a new optimizer. Prior and surrogate references used by the preceding target remain frozen through the transition. The ensemble sees bounded sigmoid features of the latent input, which keeps the acquisition bounded. The latent target satisfies \(\log\tilde q_r(z)=\log p_r(z)+\beta a_r(z)\). Ensemble UCB uses population spread. Thompson mode fixes one ensemble member per target so the target is stable through fitting and inference.

## Inference paths

| Method | Source and update |
|---|---|
| `random`, `sobol` | Broad physical designs. Paired methods share the initial Sobol design and noise seed. |
| `prior_only` | Direct samples from the selected prior. |
| `prior_is` | Fresh prior pool, log weights \(\beta a_r\), weighted resampling. |
| `fm_fresh`, `fm_warm` | The same weighted endpoint pool objective, independent Gaussian starts, and a fresh or reused velocity model. |
| `seq_resample`, `seq_fm` | A fixed prior and a persistent unfiltered particle bank. Incremental weights are \(\beta(a_{r+1}-a_r)\). The learned method trains on a separate bank with independent source/endpoint draws. Its integrated particles approximate the next target. The resampling-only variant provides the direct cost control. |
| `seq_smc` | Full target differences in log space, adaptive CESS bridge, ESS-triggered resampling, and target-invariant random-walk MH. |
| `seq_transport_smc` | SMC plus an invertible map fitted using separate training particles. Each moved particle gets \(\log\tilde\pi_{\lambda+h}(T(x))-\log\tilde\pi_\lambda(x)+\log|J_T(x)|\). The training bank follows its own identity SMC/MH path. |
| `surrogate_multistart`, `cem`, `cmaes`, `turbo` | Acquisition ascent and classical search controls. CEM and CMA-ES update from actual observations. The optional TuRBO path uses a GP and trust-region candidate generation. |
| `dibo_official`, `dibo_warm` | Pinned upstream process with an optional parameter-reuse ablation. |

CFM learns velocities along straight interpolations from independent fixed-pool draws. We apply endpoint weights through resampling once. Integrators support Euler, Heun and RK4, including reverse integration for numerical tests. Fixed-step CFM is used as a sample-only model. RealNVP-style couplings provide analytical inverse and log determinants for density-aware operations. Annealing uses stable log normalizers and evaluates the actual final bridge. If a bridge cap is exhausted, a new importance-weighted pool from the current prior replaces the bank and the fallback is recorded. Transport accuracy, finite-particle bias and stochastic results are measured in the analytic harness.

## Evaluation and persistence

1. Resolve and validate the configuration up front. Seed the initial Sobol design independently of all method components. Persist the configuration and environment record.
2. For each round, train using the observed archive, build the candidate pool, refine and select using the surrogate, and compute pre-query predictions. The last batch is capped by remaining oracle budget.
3. Write a pending evaluation journal before entering the oracle. Once values return, atomically commit a receipt with the exact designs, raw and signed observations, updated RNG and optimizer state. Incorporate the receipt into the next checkpoint. The checkpoint is authoritative for rebuilding CSV and JSONL projections.
4. On resume, complete any recorded receipt without calling the objective again. A submitted batch with no saved receipt has ambiguous completion and blocks resumption at that batch. Automatic replay could charge an already completed call. A lock prevents concurrent processes from using the same run directory.

Separate timing scopes cover model fit, proposal pools, integration, bridges, selection, oracle and persistence. CUDA synchronization belongs at phase boundaries. Every sampler run records proposal count, NFE and particle metrics where applicable. Evaluation reports signed reward in original units and regret only where the oracle is noiseless and its optimum is known. Output reports preserve seed-level curves and distinguish CPU smoke evidence, pilot results and official reproduction.

## Verification sequence

1. Test budgets, domains, initial pairing, snapshot immutability, log weights, Jacobians, ODE convergence and MH invariance.
2. Compare samplers on Gaussian linear and quadratic tilts, mode reversal, and a bounded quadrature reference.
3. Execute the CPU smoke suite through the public CLI and check resume, aggregation and plots.
4. Run a reduced paired pilot and record the measured outcomes. The bundled A100 pilot and main configurations can be dispatched through a Slurm node or an array. Official results use a separately installed upstream checkout and the published script settings. The matched-target test also calls upstream RTB under a common diffusion prior and frozen energy.
