# FlowDiBO: Flow-Based Posterior Inference for Online Black-Box Optimization

> **Research repository specification / implementation brief — v0.1, December 8, 2026**
>
> This is an instruction document for the coding agent implementing the repository, not a description of completed software or experimental results. `FlowDiBO` is a provisional name. The primary goal is to test whether flow-based posterior inference, and particularly sequential transport of acquisition distributions, can reduce end-to-end optimization cost without degrading oracle efficiency. Do not claim novelty, correctness of approximate sampling, or measured speedups until the corresponding tests and comparisons exist.

## 0. Instructions to the implementation agent

Build a runnable, modular PyTorch research repository, not a collection of disconnected notebooks. The first deliverable is an end-to-end CPU smoke test on a continuous synthetic black-box objective, including reproducible runs of random search, importance resampling, flow matching from noise, and sequential flow matching. Then implement the faithful DiBO comparison and the density-aware sequential method. Do not start with robotics or a large sweep. Do not invent results, silently substitute a baseline, or represent a failed run as success.

Use Python, PyTorch, `argparse`, YAML experiment configurations, pytest, NumPy/SciPy, and optional Weights & Biases. Support a single GPU (including Colab A100), CPU debugging, and independent seed-level jobs on Slurm. Prefer simple tensorized MLPs over elaborate architectures. Use float32 for model training initially; use float64 for numerical reference tests and optionally log-weight accumulation. Provide local CSV/JSONL logging even when W&B is disabled. No external account, data download, or simulator should be needed for the smoke test. Pin tested dependencies and record upstream baseline commit hashes. Check licenses before vendoring code; otherwise use optional separately installed integrations.

**Implement in order:**

1. Shared objective interface, budget enforcement, reproducible datasets, runner and basic optimizers.
2. Analytic posterior tests and a weighted conditional flow-matching implementation.
3. Fresh and warm-started FlowDiBO, including strong resampling-only baselines.
4. Frozen-prior sequential transport and adaptive importance tempering.
5. Tractable-density prior and corrected transport with changing priors.
6. Faithful upstream DiBO reproduction and controlled ablations; integrate early if practical, but do not let dependency issues block the core smoke test.
7. High-dimensional synthetic tasks, then RoverPlanning; other tasks only after preliminary results warrant them.

All CLI examples below are a proposed interface to implement, not commands verified to work yet. Defaults are starting hypotheses and must be treated as such. Keep a `STATUS.md` with completed features, commands actually executed, test outcomes, known deviations from published algorithms, and blockers.

## 1. Scientific motivation

We are interested in online, batch, expensive black-box optimization rather than offline design or training a general-purpose in-context optimizer. An oracle supplies objective values at requested designs, but its derivative is unavailable. We want to learn a distribution over useful candidates rather than optimize one point at a time. The closest motivating method is Yun et al., [Posterior Inference with Diffusion Models for High-dimensional Black-box Optimization (DiBO), ICML 2025](https://proceedings.mlr.press/v267/yun25a.html) ([paper HTML](https://arxiv.org/html/2502.16824v2), [official code](https://github.com/umkiyoung/DiBO)). Its conclusion explicitly identifies model reuse across optimization rounds as a future direction.

Our original idea is to replace diffusion posterior generation with flow matching, potentially avoiding a separately trained relative-trajectory-balance (RTB) sampler and reducing the number of neural evaluations. A stronger hypothesis is that adjacent acquisition targets are often similar enough to justify updating previous posterior particles rather than repeatedly starting from Gaussian noise. A third hypothesis is that inexpensive oversampling can reduce the need for costly local refinement. Each is separable and must be tested independently.

These hypotheses are not novelty claims. Energy-weighted flow matching, adaptive sampling, Annealed Flow Transport (AFT), CRAFT, and more recent flow-based BBO are established related work. The research question is whether their relevant ideas, in the particular setting of online surrogate updates, enable a better quality–compute tradeoff than existing optimizers and simple reuse.

### 1.1 Research questions

- **RQ1 — Sampler replacement:** at matched oracle budget and matched target, how does direct energy-weighted flow matching compare with diffusion + RTB?
- **RQ2 — Parameter reuse:** how much does warm-starting alone reduce model fitting time?
- **RQ3 — Distribution reuse:** does posterior-to-posterior transport add anything beyond warm-started parameters, importance resampling, and SMC rejuvenation?
- **RQ4 — Candidate postprocessing:** at matched wall time, can faster candidate generation replace some or all local ascent and density-based filtering?
- **RQ5 — Robustness:** when the acquisition target changes sharply, can adaptive tempering, refresh proposals and a correction mechanism preserve useful modes?
- **RQ6 — End-to-end tradeoff:** under what dimensions, batch sizes, oracle latency and target drift does generative amortization pay for itself?

A publishable result would ideally identify the regimes and reasons for improvement, not simply a larger final score after more compute. A negative result on learned transport versus resampling is a useful outcome and should trigger an early stop or a redesign.

## 2. Notation and problem definition

Let $f:\mathcal X\to\mathbb R$ be the oracle; maximize $f$ throughout. Initially $\mathcal X$ is a bounded subset of $\mathbb R^d$. Define $y=f(x)+\epsilon$ for optional observation noise. For minimization problems convert exactly once, $y=-f_{\min}(x)$, at the objective wrapper. Store raw and signed values. All methods receive the same initial design and observations for each paired seed.

| Symbol | Meaning |
|---|---|
| $r$ | Outer BBO round (do not confuse with ODE time) |
| $D_r$ | All evaluated pairs through round $r$; append-only |
| $H_r$ | Optional moving training buffer drawn from $D_r$ |
| $B$ | Number of oracle queries per round |
| $M$ | Number of candidate proposals generated before selection |
| $N$ | Number of persistent posterior particles |
| $K$ | Number of surrogate ensemble members |
| $p_r$ | Design prior at round $r$ |
| $a_r$ | Acquisition function at round $r$ |
| $\beta_r$ | Inverse temperature |
| $\gamma$ | UCB uncertainty coefficient |
| $\tilde q_r$ | Unnormalized acquisition density |
| $q_r$ | Normalized target distribution |
| $\hat q_r$ | Learned or particle approximation to $q_r$ |
| $t\in[0,1]$ | Flow integration time; 0 source, 1 target |
| $\lambda\in[0,1]$ | Annealing bridge coordinate; separate from $t$ |
| $T_r$ | Map transporting one distribution toward another |

Report best observed reward $b_n=\max_{i\le n}y_i$, and simple regret $f^*-\max_{i\le n}f(x_i)$ only when a known optimum and noiseless ground-truth metric are available. For noisy tasks do not let the optimizer use hidden noiseless scores; reporting may use separate evaluator-only information. The oracle budget includes initial evaluations. No candidate scoring, tuning, data generation, or diagnostic is permitted to call the oracle outside the budget. For analytic sampler unit tests only, known densities may be evaluated directly and are not part of the BBO benchmark.

### 2.1 Coordinate system

Normalize physical bounded coordinates to $u\in(0,1)^d$. For likelihood-based methods use $z=\operatorname{logit}(u)$, and model densities in $z$. Decode with $x=l+(h-l)\odot\operatorname{sigmoid}(z)$. Initialize interior points (Sobol or uniform), clip input to $(\varepsilon,1-\varepsilon)$ for encoding and record any clipping. Do not clip ODE states or decoded samples in a density-aware sampler: clipping is not invertible. Handle extreme saturation numerically and report it. In $z$ coordinates,

$$\log |\det J_{x\leftarrow z}|=\sum_j [\log(h_j-l_j)+\log\sigma(z_j)+\log(1-\sigma(z_j))].$$

Then $\log p_x(x)=\log p_z(z)-\log |\det J_{x\leftarrow z}|$. Explicitly define target densities with respect to one base measure. The default posterior is defined in $z$ and mapped to physical space; selecting modes in physical coordinates may differ from selecting modes in latent coordinates. If a uniform prior in physical coordinates is required, include this Jacobian in its latent density. Keep upstream DiBO's original preprocessing separate for reproduction. No cross-coordinate comparisons of log densities without the change of variables.

## 3. Mathematical background: DiBO and the acquisition posterior

### 3.1 Surrogate ensemble

Train $K$ independent regressors $g_{r,k}(x)$ on evaluated designs, with independent initialization and optional bootstrap. For common standardized objective values, define

$$\mu_r(x)=\frac1K\sum_k g_{r,k}(x),\qquad \sigma_r^2(x)=\frac1K\sum_k(g_{r,k}(x)-\mu_r(x))^2.$$

$$a_r(x)=\mu_r(x)+\gamma\sigma_r(x).$$

Ensemble spread is an epistemic uncertainty proxy, not a guaranteed calibrated posterior variance. With noisy observations, an optional heteroscedastic head can estimate aleatoric variance separately. Default use epistemic spread for UCB. Log error and calibration on held-out already-evaluated data, and out-of-sample candidate predictions before evaluations. Do not use true oracle values in acquisition computation. Add greedy mean, UCB and Thompson sampling as independent options; Thompson sampling samples one fixed surrogate function per candidate search (do not resample the member every gradient step).

DiBO trains both the prior and proxies with reward-dependent weights (paper Eq. 9–11). Faithful reproduction must use the upstream convention, including its objective scaling. For the research variants use configurable weights

$$\omega_i=\operatorname{softmax}_i(\alpha s(y_i)),\quad \mathcal L_{\rm proxy}=\sum_i\omega_i(y_i-g_k(x_i))^2,$$

where $s$ is documented standardization and $\alpha=0$ is uniform. Implement reward-weighting and bootstrap as independent switches. If weighted data sampling is used, do not multiply by the same weights again. Maintain a full evaluation history even when using a capped training buffer. Test top-only buffer versus replay mixing top and uniformly sampled history. Avoid changing preprocessing under warm starts: freeze objective scaling based on initial data for primary experiments; if dynamic scaling is used, retain old snapshots and use consistent units for each density evaluation.

### 3.2 Derivation of the acquisition target

Define the entropy-regularized acquisition problem over distributions absolutely continuous w.r.t. $p_r$:

$$\max_q\left\{\mathbb E_q[a_r(x)]-\frac1{\beta_r}D_{\rm KL}(q\Vert p_r)\right\}.$$

For $\beta_r>0$ and finite partition function $Z_r$, let

$$\tilde q_r(x)=p_r(x)e^{\beta_r a_r(x)},\qquad q_r(x)=\tilde q_r(x)/Z_r,\qquad Z_r=\int\tilde q_r(x)dx.$$

Substitution gives

$$\mathbb E_q[a_r]-\beta_r^{-1}D_{\rm KL}(q\Vert p_r)=\beta_r^{-1}(\log Z_r-D_{\rm KL}(q\Vert q_r)).$$

The target is therefore the unique optimizer up to null sets. A fixed prior and $\beta=0$ give the prior as a limiting case. Low temperature may cause collapse; a learned prior may exclude unexplored areas. This is an acquisition-induced Gibbs distribution, **not** a Bayesian posterior over the unknown objective function. It is not guaranteed to discover the global maximizer of $f$.

DiBO's published inverse temperatures are tied to its scaling (see Appendix B.2.3); do not copy them into standardized UCB runs. Proposed variants start with $\beta\in\{0.5,1,2,4\}$, $\gamma\in\{0,1,2\}$. Keep fixed values during initial method comparisons. An ESS-driven acquisition-temperature schedule changes the target, whereas bridge tempering changes the path to a fixed target; label and ablate these separately.

### 3.3 Reference implementation: diffusion + RTB

Use the official implementation as a reference and wrapper. DiBO fits a diffusion prior and an ensemble, then fine-tunes a posterior diffusion model using relative trajectory balance. With reverse trajectory $\tau=(x_T,\ldots,x_0)$ and a frozen prior path distribution,

$$\mathcal L_{\rm RTB}=\mathbb E_{\tau\sim m}\big[\log Z_\psi+\log P_\psi(\tau)-\log P_\theta(\tau)-\beta a_r(x_0)\big]^2.$$

Here $m$ can mix on-policy and off-policy trajectories, with the support needed for the RTB equality. If equality holds on all relevant paths, integrating out the latent trajectory yields the target marginal. Finite optimization does not imply unbiased samples. A deterministic ODE cannot just reuse these stochastic path likelihoods.

DiBO also uses oversampling, local search using an estimate of the prior density, filtering by posterior density, and an elite-capped buffer. Preserve these when calling a run `dibo_official`. Paper Eq. 15 ascends the unnormalized density, not necessarily its log; a log-density gradient with fixed learning rate is a different algorithm. Reproduce upstream behavior before changing it. The paper uses $M=100B$ in its published setting; verify exact task settings against the code and record discrepancies. Include the official version without any postprocessing only as an ablation. A lightweight reimplementation must be labeled `dibo_reimpl` until matched against upstream results. Record proxy, prior, RTB, likelihood integration, local search and filtering time separately.

## 4. Core flow matching model

### 4.1 Conditional flow matching (CFM)

Let $X_0\sim\rho$ be a source sample, $X_1\sim\nu$ a target endpoint, and $t\sim U[0,1]$. The initial coupling is independent. A straight interpolation and its conditional velocity are

$$X_t=(1-t)X_0+tX_1,\quad U_t=X_1-X_0.$$

Train an MLP $v_\theta(x,t)$ using

$$\mathcal L_{\rm CFM}=\mathbb E_{t,X_0,X_1}\|v_\theta(X_t,t)-U_t\|_2^2/d.$$

The population MSE minimizer is $v^*(x,t)=\mathbb E[U_t\mid X_t=x,t]$. Under appropriate regularity, the marginal density path satisfies the continuity equation $\partial_t\rho_t+\nabla\cdot(\rho_t v^*)=0$, so the ODE $\dot X_t=v^*(X_t,t)$ transports the source distribution into the target. Empirical training, finite network capacity and finite solver steps introduce error. Use [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), [generalized CFM / OT-CFM](https://arxiv.org/abs/2302.00482), and [Rectified Flow](https://arxiv.org/abs/2209.03003) as references.

The prior flow uses Gaussian $X_0$ and endpoints sampled from evaluated (possibly weighted) designs. A deterministic continuous ODE cannot exactly map a full-dimensional continuous distribution to a finite discrete empirical distribution. For small datasets optionally dequantize endpoints with documented isotropic latent noise, and measure resulting density bias. In analytic tests use continuous endpoint distributions. Distinguish data-fit prior from posterior sampler. No diffusion timestep schedule is required for straight CFM.

### 4.2 Energy-weighted flow matching (direct posterior baseline)

For frozen $p_r$ and acquisition $a_r$, choose source $\rho=\mathcal N(0,I)$, endpoints $X_1\sim p_r$, and positive endpoint weight $w(X_1)=e^{\beta_r a_r(X_1)}$. For independent coupling,

$$\frac{\mathbb E_{\rho,p_r,t}[w(X_1)\ell_\theta]}{\mathbb E_{p_r}[w(X_1)]}=\mathbb E_{\rho,q_r,t}[\ell_\theta],\quad \ell_\theta=\|v_\theta(X_t,t)-(X_1-X_0)\|^2/d.$$

This is an exact population identity, independent of $Z_r$. Implement with a large fixed proposal pool, stabilized log weights and either (a) weighted empirical loss or (b) resampled target endpoints, then independent source sampling. Do not both resample and apply weights. Mini-batch self-normalized importance weights introduce finite-sample bias; prefer globally normalized pool weights or a weighted sampler. Freeze all priors and surrogates while generating and weighting training endpoints; no gradient through weights or endpoint samples.

**Important limitation:** if target mass is rare under $p_r$, this approach fails regardless of flow capacity. Fit cannot recover missing target modes. Log raw ESS, maximum weight, unique ancestors and estimated target coverage; add proposal enrichment or a corrected SMC baseline before tuning the flow more. Clipped weights change the target and must be separately labeled.

General proposal $s(x)$ with tractable density requires log weight $\log p_r(x)+\beta a_r(x)-\log s(x)$. Do not apply $e^{\beta a_r}$ directly to samples from an arbitrary learned posterior or proposal mixture. If the source–endpoint coupling is dependent, reweighting the endpoint may alter the source marginal; first resample endpoints and then construct a coupling that preserves the intended source marginal (e.g., independent pairs or a balanced OT assignment). This distinction is critical to implementing sequential CFM.

### 4.3 Integration and architectures

Default velocity MLP: 4 residual hidden layers, width 256, SiLU, Fourier/sinusoidal time embedding (32 frequencies), linear input/output, optional LayerNorm. Concatenate time embedding; optional round context is an extension only. Initial optimizer AdamW, learning rate 3e-4, batch size 256, gradient clipping 1.0; fixed gradient-update counts. Compare 1, 2, 4, 8, 16, 32 Euler steps; Heun (2 function evaluations per step); RK4 (4 per step); optional adaptive `torchdiffeq` reference. Count actual number of field evaluations (NFE), wall time, and total sample-element evaluations; distinguish a batch NFE from the number of samples processed. An ODE with four steps is not necessarily four times cheaper after all training and solver costs. Few-step accuracy must be checked against a high-accuracy reference.

A warm-started direct posterior still starts from Gaussian at sampling time and reuses only model weights (and optionally optimizer moments). Sequential transport starts from previous posterior particles. These must have different method names and comparable hyperparameter tuning budgets.

## 5. Sequential acquisition transport (main research direction)

### 5.1 Exact density ratio

Suppose $q_r$ was the previous target. For arbitrary updates of the prior, acquisition and temperature,

$$\Delta_r(x)=\log\tilde q_{r+1}(x)-\log\tilde q_r(x)$$
$$=\log p_{r+1}(x)-\log p_r(x)+\beta_{r+1}a_{r+1}(x)-\beta_r a_r(x).$$

$$\frac{q_{r+1}(x)}{q_r(x)}=\frac{Z_r}{Z_{r+1}}e^{\Delta_r(x)}.$$

For frozen prior and fixed temperature this reduces to $\beta(a_{r+1}-a_r)$. Preserve old model snapshots (including transforms, scaler, temperature, buffer IDs and RNG state) until a transition finishes. Dropping the prior ratio when the prior changes is mathematically wrong. Using only the new acquisition weight on old posterior samples double counts old reward. If particles are from $\hat q_r$ rather than exact $q_r$, the naive ratio is only approximate; exact IS would require $\tilde q_{r+1}/\hat q_r$ or a properly weighted SMC construction. Label the approximation and track error accumulation.

### 5.2 Minimal frozen-prior algorithm (`seq_fm`)

Start with a frozen prior for the full run. Initialize posterior particles by weighted prior resampling / SMC (or direct posterior flow, as an explicitly recorded variant). Maintain a persistent **unfiltered** candidate particle bank of size $N$ independent of the $B$ oracle-selected points and training buffer.

```
old_target = fit_target(D0, frozen_prior)
P = initialize_particles(old_target, N)
for r in rounds:
    C = generate_candidates(P, optional_fresh_proposals)
    X = select_batch(C, target=old_target, B=B)
    Y = oracle.evaluate(X)                 # only budget-consuming line
    D.append(X, Y)
    if oracle_budget_exhausted: break
    new_target = fit_target(D, frozen_prior, warm_start=True)
    delta = new_target.log_unnorm(P) - old_target.log_unnorm(P)
    E = resample(P, stable_softmax(delta))
    T = fit_CFM(source=P, endpoints=E, independent_pairs=True)
    P = integrate(T, P)
    old_target = new_target
```

Use disjoint training and diagnostic particle sets (or independent reference runs) to detect memorization. In the sample-only version, `log_unnorm` may be replaced by acquisition difference only under the frozen-prior assumption. Do not use selected elite oracle queries as the sole posterior particles. They have a different distribution. The minimal algorithm transports a finite empirical approximation; it does not by itself discover novel modes. Track duplicates; optionally dequantize endpoints and note target perturbation. Separate state used for inference from the evaluated archive.

**Critical baseline:** replacing the flow training and integration with `P = E` yields `seq_resample`. If both have comparable search performance, flow training may be unnecessary. Also test `seq_resample_jitter` (documented heuristic), and `seq_smc` (valid density-aware rejuvenation). Never characterize a learned map as necessary merely because it moves points continuously.

### 5.3 Adaptive annealing bridge

Define intermediate unnormalized targets

$$\log\tilde\pi_\lambda(x)=(1-\lambda)\log\tilde q_r(x)+\lambda\log\tilde q_{r+1}(x).$$

Incremental log weights for identity transport from $\lambda$ to $\lambda+h$ are $h\Delta_r(x)$. For normalized particle weights $W_i$, use conditional ESS

$$\mathrm{CESS}(h)=N\frac{(\sum_i W_i e^{h\Delta_i})^2}{\sum_i W_i e^{2h\Delta_i}}.$$

For equally weighted particles it reduces to ordinary ESS of the incremental weights. Choose largest $h\in(0,1-\lambda]$ giving CESS at least $\kappa N$ (default $\kappa=0.8$), via bounded bisection. Calculate in log space. Update log weights and compute actual ESS $1/\sum_i W_i^2$; resample when it falls below $0.5N$. Separate target path selection from resampling decision. Resampling resets weights uniformly. Cap number of bridges and log failure if the target cannot be reached; do not silently skip the remaining path. For severely non-overlapping targets, fall back to a fresh corrected sampler and count all compute. A high ESS among existing particles does not prove that missing modes are covered.

### 5.4 Density-aware transport with change-of-variables correction (`seq_transport_smc`)

Implement after the simpler methods. Choose a tractable-density bijection $T_\lambda$ (RealNVP-style coupling layers first; optionally CNF). If a source particle $x_i\sim\pi_\lambda$ with weight $W_i$ is moved to $y_i=T_\lambda(x_i)$, update

$$\log\tilde W_i'=\log W_i+\log\tilde\pi_{\lambda+h}(y_i)-\log\tilde\pi_\lambda(x_i)+\log|\det J_{T_\lambda}(x_i)|.$$

The Jacobian sign is positive here because the transported proposal density is $\pi_\lambda(x_i)/|\det J_T(x_i)|$. Normalize with logsumexp, resample when ESS is low, and apply an optional target-invariant MH kernel. Identity map must recover the ordinary SMC update. This is the core AFT-style comparison, not a new sampling identity. A map trained to minimize reverse KL to the next target can use

$$\mathcal L_T=\mathbb E_{x\sim\pi_\lambda}[\log\tilde\pi_\lambda(x)-\log|\det J_T(x)|-\log\tilde\pi_{\lambda+h}(T(x))].$$

The first term is constant in map parameters. Optimize with source samples (weighted if needed) and frozen target; gradient is through the surrogate/prior, not the oracle. Compare an identity-initialized affine map, a coupling-flow map, and CFM-based maps with density correction. For an honest correctness reference, fit maps using independent training particles and apply to separate inference particles; reuse of the same finite particle cloud for map fitting and weighting requires care and should be labeled adaptive/approximate unless justified. Likewise, independently chosen fixed bridge schedules are preferable for validating normalizer estimates. Do not advertise finite-sample unbiasedness for adaptive experiments.

### 5.5 CNF likelihood and implementation caveats

A continuous normalizing flow (CNF) has log-density dynamics along its trajectory

$$\frac{d\log p_t(X_t)}{dt}=-\operatorname{tr}(\partial v_\theta/\partial x).$$

For forward integration from source to target, $\log|\det J_T|=\int_0^1\nabla\cdot v_\theta(X_t,t)dt$. For prior log density at a given point, integrate backwards to the Gaussian base and apply the same change-of-variables identity with the correct direction. Use exact divergence in small-dimensional tests and Hutchinson trace estimation only as a configurable approximation in large dimensions. Use a fixed probe per ODE trajectory; log probe count and integration error. A numerical Euler/Heun map is not generally the exact invertible continuous flow and its true Jacobian is not necessarily the integral of divergence; stochastic trace and solver errors can break exact weight correction or MH detailed balance. Label approximate CNF correction accordingly. Use analytically invertible coupling flows with exact log determinants as the strict baseline. Add round-trip, logdet and finite-difference Jacobian tests. Do not confuse an ordinary flow-matching sampler with cheap exact likelihood access.

### 5.6 Changing priors and refreshing particle diversity

Use two explicit regimes:

- `fixed_prior`: fit once to initial data (or use a known broad reference prior). Cheap acquisition-only ratios; isolates sequential transport. May limit discovery if prior too narrow.
- `adaptive_prior`: refit/warm-start a tractable-density prior after each round. Keep old and new copies. Use complete density ratios. Compare against full re-training and prior-only parameter reuse. A sample-only changing prior cannot provide this ratio; fresh weighted endpoints from the new prior or an explicitly approximate density-ratio estimator are different variants.

Consider a defensive prior $p_r=(1-\varepsilon)p_r^{\rm learned}+\varepsilon p_{\rm broad}$, with $\varepsilon\in\{0.05,0.1,0.2\}$. Its log density is a logsumexp of both components; this changes the target and must be shared by matched comparisons. Do not treat a mixture of previous posterior particles and fresh prior samples as if all were drawn from the posterior. When sampling from a proposal mixture with evaluable component densities, use the mixture density in IS weights. With implicit particles, fresh restarts can be maintained as a separately labeled heuristic candidate source or a properly corrected independence-MH move using a tractable proposal. Do not append unweighted prior draws to a posterior bank and call it exact.

### 5.7 Rejuvenation and alternatives

Start with random-walk MH in latent coordinates, accepting $y$ from symmetric proposal with probability $\min(1,\tilde\pi(y)/\tilde\pi(x))$. Optional MALA requires proposal-density asymmetry correction. Tune step sizes on training runs and log acceptance. Independence MH with a density-aware flow proposal requires its log density in the acceptance ratio. Compare resample-only, resample+MH, and learned map+MH at matched total cost. Metropolis moves may still fail to traverse modes in a high-dimensional separated mixture; mode-discovery tests are mandatory.

## 6. Candidate selection: posterior approximation is not the same as optimization

The optimizer may benefit from deliberately non-posterior selection. Keep it downstream of inference. Generate $M$ candidates (including a separately labeled exploration fraction if configured). Implement independent selection modes:

- `sample`: choose uniformly from generated candidate indices (or according to correct particle weights).
- `top_ucb`: sort by $a_r(x)$.
- `top_log_target`: sort by $\log p_r(x)+\beta a_r(x)$, requiring evaluable log density in the declared coordinates.
- `diverse_top`: greedy acquisition ranking with a minimum normalized distance or a tunable diversity penalty. Log duplicates and fallback behavior if too few distinct points remain.
- `local_search`: gradient ascent of the surrogate acquisition or log target (two separate variants). Never differentiate the true oracle. If comparing with DiBO, reproduce its exact local search before interpreting this ablation.

Test $M/B\in\{1,10,100\}$ and local steps $J\in\{0,5,10,30\}$ at matched time. For density-free samplers do not secretly implement `top_log_target` using just UCB. Compare all methods under identical selectors when measuring inference quality, then compare their individually tuned end-to-end versions under a matched tuning budget. Candidate oversampling, top selection and local refinement can increase surrogate exploitation; record actual queried values against pre-query predictions and nearest-neighbor distances from evaluated data.

## 7. Required algorithms and ablations

| Method ID | Description | Priority |
|---|---|---|
| `random`, `sobol` | Broad independent designs / low-discrepancy sequence | P0 |
| `prior_only` | Sample design prior, optional shared selector | P0 |
| `prior_is` | Fresh prior samples + weighted resampling; no posterior network | P0 |
| `fm_fresh` | Fit prior and energy-weighted posterior flow fresh each round | P0 |
| `fm_warm` | Same objective and Gaussian source; warm-start weights | P0 |
| `seq_resample` | Reweight old posterior particles, no learned map | P0 |
| `seq_fm` | Frozen-prior posterior-to-posterior CFM | P0 |
| `seq_smc` | Adaptive SMC with MH rejuvenation | P1 |
| `seq_transport_smc` | AFT-style learned invertible map plus corrected weights | P1 |
| `dibo_official` | Unmodified upstream implementation and verified config | P1 |
| `dibo_warm` | Prior/surrogate/RTB warm-start variants, clearly documented | P1 |
| `surrogate_multistart` | Acquisition ascent with random/multi-start initialization | P1 |
| `cem`, `cmaes` | Cross-entropy method and CMA-ES using actual budgeted evaluations | P1 |
| `turbo` | Upstream or vetted BoTorch implementation of trust-region BO | P1 |
| `diffbbo`, `fmtr` | Recent relevant baselines if code, budget and setting permit | P2 |

Run matched ablations of prior family, fixed versus adaptive prior, uniform versus reward-weighted training, fresh versus warm surrogate, fresh versus warm posterior network, flow source distribution, coupling (independent versus minibatch OT), tempering, particle refresh, exact correction, number of solver steps, proposal pool size, local search, and buffer policy. Do not sweep every cross-product initially. Start with one factor at a time and promote only stable configurations. Use common prior and surrogate snapshots for offline posterior diagnostics; online trajectories diverge naturally once queries differ.

## 8. Benchmarks and reference tests

### 8.1 Analytic sampling tests (before black-box optimization)

1. Gaussian prior $N(m,S)$ tilted by $a(x)=b^T x$: exact target $N(m+\beta S b,S)$ and $\log Z=\beta b^T m+\frac12\beta^2 b^T S b$. Test mean, covariance, sign of weights, sequential ratios and normalizer estimate under fixed bridge schedules.
2. Quadratic tilt $a(x)=-\frac12(x-c)^T A(x-c)$ with $A\succeq0$: precision $\Lambda=S^{-1}+\beta A$, mean $\Lambda^{-1}(S^{-1}m+\beta Ac)$. Test changing target and prior. Use non-diagonal covariance.
3. Gaussian mixtures with known component weights and a linear tilt: component $j$ gets mean $m_j+\beta S_j b$ and weight proportional to $\pi_j\exp(\beta b^T m_j+\beta^2 b^T S_j b/2)$. Use tilt reversal to shift mass between modes. This directly exposes missing-mode and ancestry collapse.
4. Two-dimensional bounded target on a grid (proper quadrature reference). Plot particle scatter, weights, target contours and trajectories before/after update.
5. Stress test increasing drift, dimension, number of sequential rounds, and nearly disjoint modes. Evaluate mean/covariance error, sliced Wasserstein, MMD, mode proportions, log-normalizer error where known, and ESS before/after transitions. Use multiple independent particle banks and reference sample sizes; avoid declaring perfect samples from a low training loss.

A useful optional drift analysis: for a fixed prior and temperature, if the acquisition change has bounded range, $\operatorname{osc}(\Delta)=\sup\Delta-\inf\Delta\le c$, then normalized target ratio lies in $[e^{-c},e^c]$ (assuming exact common support). For equally weighted exact old samples with finite empirical incremental weights, $\mathrm{ESS}/N\ge e^{-2c}$ is a conservative bound from max/min weights. This motivates diagnostics but does not establish a useful bound when $c$ is large, nor does it cover approximate or missing modes. For independent exact old samples, asymptotic ESS fraction is $1/(1+\chi^2(q_{r+1}\Vert q_r))$ under finite second moment. Estimate drift from held-out particles, never interpret empirical oscillation as global proof.

### 8.2 Continuous black-box tasks

Start in 2D/10D; then 50D, 100D, 200D and 400D. Implement vectorized functions using common definitions, test known optima and domains, and use seeded shifts/rotations to avoid a trivial origin shortcut. Include unrotated variants for published comparisons. No optimizer gets the hidden optimum, rotation matrix, or oracle gradients. Provide evaluator-only metadata for analysis.

| Function | Difficulty / reason |
|---|---|
| Sphere / ill-conditioned quadratic | Sanity, smooth geometry and scaling |
| Rosenbrock | Curved narrow valley |
| Rastrigin | Many local optima |
| Ackley | Broad flat regions / central basin |
| Levy | Multimodality and nontrivial geometry |
| Griewank | Additional multimodal benchmark |
| Rotated or embedded variants | Nonseparability / low effective dimension |
| Synthetic multimodal mixture reward | Deliberately changing useful search regions |

For paper comparisons use the exact DiBO definitions, dimensions, reward scaling, bounds, initial observations, query budgets, batch sizes and seeds from upstream; keep these in `configs/paper_dibo/` rather than assume equivalence to local synthetic functions. DiBO evaluates 200D/400D synthetics and RoverPlanning-100D, HalfCheetah-102D, DNA-180D LassoBench. Start real-task integration with RoverPlanning; match upstream task wrapper and constraints. Add LassoBench and locomotion only after basic tests; document simulator versions and policy parameterization. Do not claim benchmark reproduction if an approximate rover substitute was used.

### 8.3 Proposed run budgets (not paper reproduction settings)

| Profile | Dimensions | Initial data | Batch | Additional queries | Seeds |
|---|---|---:|---:|---:|---:|
| CPU smoke | 2, 10 | 32 | 4 | 12 | 1 |
| GPU pilot | 20, 50 | 100 | 10 | 200 | 3–5 |
| Main synthetic | 100, 200, 400 | 200 | 20 | 1000 | 10 |
| Batch-size study | 50, 200 | 200 | 5, 20, 100 | 1000 | 10 |

These are provisional research choices; tune cost in pilot before running all main experiments. Independent RNG streams per method component (init, bootstrap, prior, candidate, resampling, oracle noise); paired initial design seed for comparison. Ensure partial last batches cannot exceed budget. Separate development functions/seeds from final evaluation. Measure true oracle runtime and separate optimizer overhead; optionally simulate fixed oracle latency in a clearly labeled cost model, not as measured simulator timing.

## 9. Repository structure

```
flowdibo/
  README.md                  # condensed from this brief once implemented
  RESEARCH_SPEC.md           # retain full equations and protocol
  STATUS.md
  LICENSE                    # choose only with owner's approval
  pyproject.toml
  requirements-lock.txt
  configs/
    smoke.yaml
    pilot.yaml
    methods/*.yaml
    tasks/*.yaml
    paper_dibo/*.yaml
  src/flowdibo/
    cli.py                   # argparse: run, sweep, sample-test, aggregate, plot
    config.py                # validated dataclasses + YAML, CLI override precedence
    objectives/
      base.py                # oracle abstraction, budget counter, coordinate maps
      synthetic.py
      rover.py               # optional upstream adapter
    data/
      archive.py             # append-only full history
      buffers.py             # top, uniform, elite/replay mix
      transforms.py
    surrogates/
      ensemble.py
      acquisition.py
    models/
      velocity.py
      coupling_flow.py
      diffusion_adapter.py
    inference/
      cfm.py                 # endpoint pairing, weighted loss, prior/posterior training
      ode.py                 # fixed-step and reference solver, NFE
      weights.py             # logsumexp, ESS, CESS, resampling
      targets.py             # immutable old/new snapshots, density conventions
      particles.py           # weighted state, ancestry, checkpoint
      sequential.py          # bridge schedules, map application
      mh.py                  # target-invariant rejuvenation
      cnf.py                 # optional approximate divergence
    optimizers/
      base.py
      random_search.py
      prior_is.py
      flowdibo.py
      sequential_flow.py
      sequential_smc.py
      dibo_adapter.py
      classical.py
    selection.py
    runner.py
    logging.py
    metrics.py
    checkpoint.py
    analysis.py
  tests/
    test_objectives.py
    test_budget.py
    test_weights.py
    test_targets.py
    test_flow_matching.py
    test_ode.py
    test_change_of_variables.py
    test_smc.py
    test_mh.py
    test_resume.py
    test_smoke.py
  scripts/
    smoke.sh
    run_pilot.sh
    run_colab.py
    slurm_pilot.sbatch
    slurm_main.sbatch
  notebooks/
    01_sampler_diagnostics.ipynb
    02_results.ipynb
  docs/
    literature.md
    reproducibility.md
    baseline_deviations.md
  runs/                      # gitignored
```

### 9.1 Shared interfaces and invariants

```python
class Oracle:
    dim: int
    bounds: Tensor            # [2, d] physical coordinates
    def evaluate(self, x: Tensor) -> Tensor: ...  # [n,d] -> [n], counts every query

class Prior:
    def fit(self, x, weights=None, warm_start=False): ...
    def sample(self, n, generator=None) -> Tensor: ...
    def log_prob(self, x) -> Tensor: ...  # optional; fail explicitly if unsupported

class AcquisitionTarget:
    # immutable model snapshots and scalers; x denotes consistent latent coordinates
    def log_unnorm(self, x: Tensor) -> Tensor: ...
    def acquisition(self, x: Tensor) -> Tensor: ...

class Optimizer:
    def initialize(self, archive, config): ...
    def ask(self, batch_size: int) -> Tensor: ...
    def tell(self, x: Tensor, y: Tensor): ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict): ...
```

The runner alone owns the oracle; pass evaluated data and objective bounds to optimizers, not an objective callable. `ask` may call prior, flow and surrogate, but never oracle. `tell` updates after the queried values become available. Store shape contracts, device consistency, and whether coordinates are physical or latent in docstrings. Use particle state with positions `[N,d]`, normalized log weights `[N]`, ancestry IDs, target version, and stage. No gradient through historical model parameters or oracle. Candidate selectors must return valid physical queries or explicit errors. Check for NaN/Inf, invalid shapes, wrong device and missing density support. Maintain deterministic checkpoint/resume including RNG states, data, transforms, network and optimizer state, pending rounds, counters, particle ancestry, and wall-time accumulation. Never count evaluation twice on resume: make round commits atomic or record pending evaluations explicitly.

## 10. Configuration, command-line interface and HPC

### 10.1 Example configuration

```yaml
# configs/smoke.yaml — proposed, not yet executed
seed: 0
method: seq_fm
device: cpu
task:
  name: rastrigin
  dim: 2
  shift_seed: 17
  rotate: false
  noise_std: 0.0
budget:
  initial: 32
  additional: 12
  batch: 4
archive:
  buffer_size: 256
  policy: elite_replay
  elite_fraction: 0.5
surrogate:
  members: 3
  width: 64
  layers: 2
  lr: 0.001
  updates_initial: 100
  updates_per_round: 50
  batch_size: 32
  bootstrap: true
  reward_weight_alpha: 0.0
  warm_start: true
  scaling: initial_zscore
acquisition:
  name: ucb
  gamma: 1.0
  beta: 1.0
prior:
  family: cfm
  update: fixed
  reward_weight_alpha: 0.0
  training_updates: 100
  endpoint_noise_std: 0.01
  broad_mixture: 0.0
flow:
  width: 64
  layers: 2
  time_frequencies: 16
  lr: 0.0003
  batch_size: 64
  updates_initial: 100
  updates_per_round: 50
  coupling: independent
  integrator: heun
  steps: 8
  warm_start: false
particles:
  count: 256
  prior_proposal_count: 1024
  initialization: prior_is
  adaptive_tempering: false
  conditional_ess_fraction: 0.8
  resample_ess_fraction: 0.5
  max_bridges: 32
  mh_steps: 0
  refresh_fraction: 0.0
selection:
  proposal_count: 64
  name: top_ucb
  local_steps: 0
  min_distance: 0.0
logging:
  wandb: false
  save_particles: true
  checkpoint_each_round: true
```

Validate config combinations before launching. For example, `adaptive_prior` plus sample-only CFM with ratio-based sequential inference must fail with an actionable message unless an explicitly implemented approximation is selected. A density-requiring selector must reject an unavailable prior likelihood. The smoke profile uses small networks and uncorrected sequential CFM; analytic tests should use separate configurations. Production profiles start with ensemble size 5, hidden width 256 and particles 2048–8192, adjusting after profiling. Record effective config after CLI overrides. Never silently alter a requested number of seeds or training steps.

### 10.2 Proposed commands

```bash
python -m pip install -e '.[dev]'
pytest -q
python -m flowdibo.cli sample-test --case gaussian_tilt --device cpu --seed 0
python -m flowdibo.cli run --config configs/smoke.yaml --method random --seed 0
python -m flowdibo.cli run --config configs/smoke.yaml --method seq_fm --seed 0
python -m flowdibo.cli run --config configs/smoke.yaml --method seq_resample --seed 0
python -m flowdibo.cli sweep --config configs/pilot.yaml --methods prior_is,fm_fresh,fm_warm,seq_resample,seq_fm,seq_smc --seeds 0,1,2,3,4 --device cuda
python -m flowdibo.cli aggregate --runs-dir runs/pilot --output results/pilot
python -m flowdibo.cli plot --input results/pilot --output results/pilot/figures
```

Support `--dry-run`, `--resume`, explicit output directory, and dotted overrides such as `--set flow.steps=4`. Sweep should emit a manifest of tasks and seeds; local execution may be serial, whereas Slurm uses independent jobs. Do not require distributed training for the initial MLP models. If allocating multiple GPUs, run independent trials unless profiling justifies DDP. Include a Colab-friendly entry point that installs the package, reads one config, runs a single seed, and optionally copies checkpoints/results to a user-specified Drive directory. Do not hard-code accounts, partitions, or private paths in the repository.

```bash
#!/bin/bash
#SBATCH --job-name=flowdibo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --array=0-29
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
# User supplies site-specific account/partition and activates its environment.
# Generate manifest.json before submitting. Each index is one method/task/seed.
python -m flowdibo.cli run-manifest --manifest manifest.json --index "$SLURM_ARRAY_TASK_ID" --device cuda
```

This is a template, not a verified SMU job configuration. Create `logs/` before submission; record GPU type, driver, CUDA, PyTorch version, CPU count and host metadata. Match hardware and resource allocations for timing claims. GPU synchronize at timing boundaries (not every micro-operation unless measuring it) and distinguish one-time initialization/compile cost from steady-state overhead. Include initialization costs in the primary end-to-end report.

## 11. Logging and metrics contract

Each run writes:

```
runs/<experiment_id>/<task>/<method>/<seed>/
  config_resolved.yaml
  environment.json
  round_metrics.jsonl
  oracle_calls.csv
  particle_metrics.csv
  checkpoints/round_*.pt
  diagnostics/              # optional compressed arrays + plots
  summary.json
  stdout.log
  status.json
```

Required `oracle_calls.csv` columns: run_id, method, task, dim, seed, round, query_index, candidate_id, raw_objective, signed_reward, best_signed_reward, pre_query_mean, pre_query_std, pre_query_acquisition, elapsed_wall_seconds, elapsed_oracle_seconds. Designs can be stored as separate npz/Parquet with candidate IDs. Keep the original values, not only normalized values. The logger must not change RNG state for optimizer sampling. Record failures and missing observations with explicit status rather than forward-filling a failed run as successful.

Required round metrics:

| Category | Metrics |
|---|---|
| Optimization | best reward, simple regret if known, mean/max queried reward, improvement, success threshold, oracle call count |
| Time | initial fit, surrogate fit, prior fit, posterior fit, proposal generation, flow integration, density evaluation, resampling, rejuvenation, selection/local search, oracle evaluation, checkpoint overhead, total wall clock |
| Compute | update steps per model, forward/backward counts where available, NFE, candidate count, total processed sample-elements, peak GPU memory, GPU-seconds, CPU allocation |
| Particle diagnostics | ESS, CESS, min/max normalized log weight, entropy, unique ancestry fraction, duplicate fraction, bridge count, refresh count, MH acceptance, fallback count |
| Distribution quality | reference MMD/sliced Wasserstein, mean/covariance error, mode proportions, normalizer error on analytic tasks; no fake ground-truth posterior metric on real tasks |
| Surrogate quality | holdout RMSE, rank correlation, ensemble calibration diagnostics, pre-query prediction error, predicted–observed gap, distance to evaluated history |
| Target drift | acquisition-delta mean/std/quantiles, old/new prior log-density change, estimated importance-weight variance, prior/surrogate snapshot IDs |

Store a per-round candidate bank optionally (not all large sweeps by default). Time each stage in nonoverlapping scopes or label nested scopes explicitly; do not add double-counted timing categories. Log peak memory resetting at known boundaries. Record integration failures, nonfinite weights and proposal rejections.

### 11.1 Primary figures

1. Best observed reward versus total oracle queries (including initial data).
2. Best observed reward versus total elapsed wall clock (including all training and oracle calls).
3. Optimizer-only time versus reward, separately from end-to-end time.
4. Stacked per-round time breakdown showing what sampler replacement actually saves.
5. Distribution quality versus NFE and total sampler-training/inference time on analytic cases.
6. ESS, unique ancestry, mode coverage and acquisition drift versus round.
7. Effect of oversampling and local refinement at equal cost.
8. Performance against batch size, dimension, and target drift; Pareto frontier of reward versus optimizer cost.
9. Scatterplot of pre-query predicted acquisition versus actual observed reward, split by method, with calibration diagnostics.

Show per-seed curves as faint traces and aggregate summaries. Use paired bootstrap confidence intervals for differences across shared initial-design seeds; report mean, median and individual seed outcomes. At least 10 seeds for final claims where feasible, with uncertainty acknowledged when fewer are affordable. Align curves on query counts or a predetermined time grid using best-so-far step functions, without extrapolating failed runs. Fix evaluation horizons before running final comparisons. Avoid selecting the best seed. Track tuning cost separately and disclose it. Report raw score units per task rather than average incomparable scales; if aggregating, specify normalization based on fixed references.

## 12. Experimental stages and acceptance criteria

### Phase A — core infrastructure and mathematical sanity

Deliver runnable smoke configs and tests. Unit tests must cover:

- Correct sign and known minima/maxima of synthetic functions; deterministic seeded rotation and initialization.
- Oracle counter, initial budget, final partial batch, ask/tell isolation, invalid/out-of-domain candidate behavior, checkpoint resume and no duplicate budget charging.
- `logsumexp` normalization for extreme values (e.g. logits +/-1000), finite and all-invalid weights handled explicitly, ESS for uniform and one-hot cases, monotonic CESS bisection for valid particles.
- Fixed prior identity $\Delta=0$ gives uniform incremental weights; constant shift in acquisition does not change normalized weights; temperature and changing-prior ratio verified against analytic targets.
- Weighted endpoint loss and resampled endpoint loss approach the same population statistic; verify no accidental double weighting.
- CFM shape/device/dtype correctness; affine velocity with known ODE solution verifies integration order, NFE, inverse sign and likelihood.
- Coupling-flow inverse and analytic logdet versus numerical/autograd Jacobian, using float64 small-dimensional tests; identity map SMC update matches ordinary importance sampling.
- Random-walk MH detailed-balance check on a known Gaussian; use repeatable distributional tests, not single-seed arbitrary threshold failures.
- Snapshot immutability, unchanged previous target evaluation after retraining, consistent coordinates and scaler; no silent use of a changed prior.
- Smoke test runs all P0 optimizers, writes logs and a checkpoint, and aggregates finite output. The run need not beat random search to pass.

Proposed quantitative reference gates: exact algebra and logdet tests use float64 tolerance around 1e-7 where condition numbers permit; ODE convergence tolerance determined by step size and known solver order. For analytic stochastic tests use multiple independent seeds and confidence intervals against reference Monte Carlo error; example target Gaussian mean error below 0.15 per dimension and covariance relative Frobenius error below 0.2 in a 2D pilot with adequate particles. These are starting gates, not universal accuracy guarantees. If flow matching misses them, debug or increase training before the main optimization sweep. Report failed checks explicitly.

### Phase B — fixed target, equal snapshots

Fit a prior and ensemble once. Compare `prior_is`, `fm_fresh`, RTB sampler (when available), and corrected SMC on the same synthetic acquisition distribution. Measure sampling fidelity and total cost separately from BBO. Test the effect of beta, number of proposals, sample count and solver steps. This answers whether direct CFM approximates the intended posterior at all. At low ESS, compare proposal enrichment before increasing model capacity. If prior IS performs comparably or better at lower cost, do not claim that a posterior network is required.

### Phase C — sequential target tracking

Use predefined Gaussian-mixture tilt changes and a fixed recorded sequence of fitted surrogate targets. Compare fresh CFM, warm CFM, `seq_resample`, `seq_smc`, `seq_fm`, and `seq_transport_smc` with the same target snapshots. Sweep drift strength and number of transitions. Include reversal of dominant mode, where posterior reuse risks failure. Report error accumulation and refresh/fallback costs. Then move to actual online BBO. This isolates inference tracking from feedback-induced differences in future datasets.

### Phase D — online BBO pilot

Run 3–5 paired seeds on 20D/50D Rastrigin and Rosenbrock, plus a 2D mode visualizer. Compare random/Sobol, classical baselines, prior IS, fresh/warm FM, sequential resample and learned sequential transport. Plot quality against oracle calls and time. Measure whether any gains exceed ordinary warm-starting and resampling. Decide whether to keep learning maps before investing in a larger benchmark. A useful gate for progression is a repeatable improvement on at least one hard task with no major regression on others, or a clear compute reduction at comparable query efficiency; not a guarantee of publishability.

### Phase E — DiBO reproduction and main experiments

Use the official code and task setups. Document actual baseline settings versus the paper and any changes required for compatibility. Run a small reproduction first; compare with published curves with seed/metric differences disclosed. Then do matched experiments in 200D/400D and RoverPlanning-100D. Match oracle budget, initial data, evaluation protocol, and available hardware. Provide a second matched-target comparison to disambiguate benefits from prior weighting or acquisition changes. Add modern baselines such as FMTR only where the offline-pretraining and online cost budgets can be explained fairly; report pretrained cost, test-time overhead and task-distribution assumptions independently. No claim of being faster than an offline-trained model if pretraining cost is omitted without explanation.

### Phase F — optional extensions, only with evidence

- Learn conditional update maps amortized across rounds, with context encoding acquisition drift, ensemble statistics or recent observations. Test against per-round maps, parameter reuse, and FMTR. Beware history-distribution shift and training cost.
- Explore OT-CFM and rectification to shorten trajectories; compare coupling cost, number of function evaluations and accuracy.
- Use tractable latent prior models or invertible encoders for structured design. Include reconstruction error and oracle-space validity. A VAE encoder alone does not provide an exact design-space likelihood.
- Add constraints via positive feasibility weighting or a support-respecting parameterization, with separate feasibility and reward metrics. Hard zero support can invalidate old-to-new ratios when support expands.
- Test offline RL as a separate task family; do not conflate optimization queries with offline policy evaluation.

## 13. Major failure modes and what to do

| Failure | Diagnostic | Response |
|---|---|---|
| Importance weight collapse | Low ESS, one dominant weight, low ancestry | Smaller bridge, richer proposals, lower beta as a separately labeled target change, or fresh corrected restart |
| Missed modes despite high ESS | Poor mixture mode coverage / low diversity | Broad support, independent proposals, MH or corrected transport; ESS alone is insufficient |
| Overfitting prior to elites | Low support away from archive, duplicate proposals | Uniform replay, defensive prior, frozen-prior ablation |
| Surrogate exploitation | High predicted score, low actual score | Calibrate ensemble, reduce temperature, compare UCB/mean/TS, maintain diversity; never use oracle values to filter before querying |
| Drift from approximate transport | Accumulating reference errors | Reset from a fresh target sampler, introduce exact density corrections, report reset cost |
| No end-to-end speedup | Posterior fit or log-density integration dominates | Profile before optimizing; test resampling-only, fewer updates, cheap selectors, tractable coupling prior |
| Solver instability | Nonfinite samples, roundtrip/logdet errors | More stable solver, smaller steps, bounded parameterization; record failures |
| Weak baseline | Large apparent gain only with incorrect or untuned baseline | Audit official code/config, matched tuning, distinguish reproduction from reimplementation |
| Flow adds no improvement over resampling | Similar curves with greater compute | Treat as a negative result, stop or redesign; do not bury this baseline |

## 14. Literature map (read in this order)

The links below identify the relevant papers and code. This is a targeted starting bibliography, not an exhaustive systematic review. The implementation agent should add a short equation-to-code mapping and a BibTeX entry for each source it actually uses. Check the latest version and the license before importing implementations.

### 14.1 Direct motivating work and close BBO competitors

1. **Yun et al. (ICML 2025), [Posterior Inference with Diffusion Models for High-dimensional Black-box Optimization](https://proceedings.mlr.press/v267/yun25a.html).** [Full HTML](https://arxiv.org/html/2502.16824v2) · [code](https://github.com/umkiyoung/DiBO). Read Sections 3, 5, 7 and Appendix B. Main reference for acquisition posterior, weighted training, RTB, buffer and postprocessing. Its future-work paragraph motivates model reuse. Reproduce before claiming improvement.
2. **Nguyen et al. (October 2026), [In-Context Batch Black-box Optimization via Flow Matching](https://arxiv.org/abs/2610.20138).** FMTR learns a history-conditioned proposal offline using refined Thompson-sampling maximizers, then generates batches without task-specific retraining. Highly relevant competitor in the large-batch/few-round setting; distinct from per-task online posterior tracking. Compare pretraining and deployment cost explicitly.
3. **Grewal et al. (2026), [Active Flow Matching](https://arxiv.org/abs/2603.00877).** Discrete active generation, forward/reverse KL using conditional endpoints and importance weighting. Overlaps broadly with flow-guided active optimization but is not identical to continuous UCB posterior transport.
4. **Om et al., [Posterior Inference in Latent Space for Scalable Constrained Black-box Optimization](https://arxiv.org/abs/2507.00480).** Flow-based latent representation combined with diffusion posterior inference; relevant to the optional latent/constrained extension. Verify the exact version used before reproducing.
5. **Wu et al. (2024), [Diffusion-BBO: Diffusion-Based Inverse Modeling for Online Black-Box Optimization](https://arxiv.org/abs/2407.00610).** Online inverse modeling and uncertainty-based candidate generation.
6. **Krishnamoorthy et al. (ICML 2023), [Diffusion Models for Black-Box Optimization](https://proceedings.mlr.press/v202/krishnamoorthy23a.html).** DDOM; offline inverse generation. Useful methodological baseline, but distinguish its fixed-data setting from online BBO.
7. **Brookes et al. (ICML 2019), [Conditioning by Adaptive Sampling for Robust Design](https://proceedings.mlr.press/v97/brookes19a.html).** [Code](https://github.com/dhbrookes/CbAS). Prior-constrained property optimization, weighted retraining; important conceptual predecessor.
8. **Steinberg et al. (ICLR 2025), [Variational Search Distributions](https://proceedings.iclr.cc/paper_files/paper/2025/hash/055fc19a3ce780b96cff15ffe738c1f1-Abstract-Conference.html).** Variational active generation and distributional optimization.
9. **Eriksson et al. (NeurIPS 2019), [Scalable Global Optimization via Local Bayesian Optimization](https://arxiv.org/abs/1910.01739).** [TuRBO code](https://github.com/uber-research/TuRBO); strong high-dimensional BO comparison.
10. **Hansen, [The CMA Evolution Strategy: A Tutorial](https://arxiv.org/abs/1604.00772).** Non-generative stochastic optimization baseline; [pycma](https://github.com/CMA-ES/pycma).
11. **Srinivas et al., [Gaussian Process Optimization in the Bandit Setting](https://arxiv.org/abs/0912.3995).** GP-UCB motivation; an ensemble UCB is not the same as a GP with theoretical confidence bounds.
12. **Lakshminarayanan et al. (NeurIPS 2017), [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474).** Ensemble construction and uncertainty diagnostics.

### 14.2 Flow matching, energy guidance and density models

13. **Lipman et al. (ICLR 2023), [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747).** Core conditional/marginal velocity identity. [Flow matching library](https://github.com/facebookresearch/flow_matching).
14. **Tong et al., [Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport](https://arxiv.org/abs/2302.00482).** Arbitrary source and target distributions, OT couplings; [TorchCFM](https://github.com/atong01/conditional-flow-matching).
15. **Liu et al., [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003).** Straight paths and iterative rectification.
16. **Zhang et al. (ICLR 2025), [Energy-Weighted Flow Matching for Offline Reinforcement Learning](https://arxiv.org/abs/2503.04975).** [Conference page](https://proceedings.iclr.cc/paper_files/paper/2025/hash/2d9c6cdb4cfe93869c090fea7375044b-Abstract-Conference.html). Direct energy-weighted training; critical prior art for the weighted CFM objective. Adapt, do not present the generic loss as new.
17. **[Energy-Weighted Flow Matching: Unlocking Continuous Normalizing Flows for Efficient and Scalable Boltzmann Sampling](https://arxiv.org/abs/2509.03726).** Energy-based targets and proposal weighting, with CNF sampling.
18. **Chen et al. (NeurIPS 2018), [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366).** Continuous normalizing flow density equation; [torchdiffeq](https://github.com/rtqichen/torchdiffeq).
19. **Grathwohl et al. (ICLR 2019), [FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models](https://arxiv.org/abs/1810.01367).** Stochastic trace estimation for CNF likelihoods.
20. **Dinh et al. (ICLR 2017), [Density Estimation Using Real NVP](https://arxiv.org/abs/1605.08803).** Tractable bijections/log determinants for exact correction reference.
21. **Durkan et al. (NeurIPS 2019), [Neural Spline Flows](https://arxiv.org/abs/1906.04032).** More expressive tractable-density prior, optional after affine coupling works.

### 14.3 Sequential Monte Carlo and flow transport (essential for novelty assessment)

22. **Del Moral, Doucet, Jasra (2006), [Sequential Monte Carlo Samplers](https://doi.org/10.1111/j.1467-9868.2006.00553.x).** Sequential target changes, weights, resampling, rejuvenation.
23. **Arbel, Matthews, Doucet (ICML 2021), [Annealed Flow Transport Monte Carlo](https://proceedings.mlr.press/v139/arbel21a.html).** Very close mathematical precedent for learned maps between annealed targets, weight corrections and SMC. This must be an explicit baseline or closely matched implementation.
24. **Matthews et al. (ICML 2022), [Continual Repeated Annealed Flow Transport Monte Carlo](https://proceedings.mlr.press/v162/matthews22a.html).** CRAFT combines learned flows, repeated optimization and SMC. [AFT/CRAFT code](https://github.com/google-deepmind/annealed_flow_transport). Distinguish adapting to online acquisition updates from generic sequential transport, and do not assert novelty merely for using sequential maps.
25. **Midgley et al. (ICLR 2023), [Flow Annealed Importance Sampling Bootstrap](https://arxiv.org/abs/2208.01893).** Flow training with AIS, mass covering and importance-weight variance; useful for difficult rare modes.
26. **Neal (2001), [Annealed Importance Sampling](https://arxiv.org/abs/physics/9803008).** Foundations for annealing and partition-function estimation.
27. **Uehara et al., [Derivative-Free Guidance in Continuous and Discrete Diffusion Models with Soft Value-Based Decoding](https://arxiv.org/abs/2408.08252).** Relevant to the earlier reward-resampled diffusion alternative. Naively applying the terminal reward at every step need not sample the desired tilted distribution; use appropriate incremental weighting.

### 14.4 Diffusion, RTB and alternative posterior inference

28. **Venkatraman et al. (NeurIPS 2024), [Amortizing Intractable Inference in Diffusion Models for Vision, Language, and Control](https://arxiv.org/abs/2405.20971).** RTB objective, support assumptions and off-policy path training; essential for faithful DiBO.
29. **Ho et al. (NeurIPS 2020), [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).** Basic reverse diffusion.
30. **Song et al. (ICLR 2021), [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456).** Probability-flow ODE, density estimation and solver context.
31. **Song et al., [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502).** Faster diffusion sampling baseline concept; fewer diffusion evaluations need not require switching to flow matching.

### 14.5 Benchmark/software references

- [BoTorch](https://botorch.org/) — BO baselines and GP acquisition optimization.
- [LassoBench](https://github.com/ksehic/LassoBench) — optional high-dimensional real-task suite; confirm exact upstream DiBO configuration.
- [DiBO benchmark definitions and hyperparameters](https://arxiv.org/html/2502.16824v2) — appendices A, B and C are authoritative for reproduction.
- [Weights & Biases](https://docs.wandb.ai/) — optional tracking only; local logs must remain complete.

## 15. Final deliverables requested from the coding agent

- Working Python package, installation instructions and tested CPU/GPU commands.
- Concise top-level README plus retained full mathematical specification and bibliography.
- Unit tests and a reproducible smoke run for all P0 methods, with generated plots/logs and a status report.
- Separate experimental configs for analytic, pilot, official reproduction and main runs; a manifest generator and Slurm/Colab entry points.
- Explicit baseline adapters, dependency isolation and baseline deviation notes.
- A small pilot result table with actual measured values only; no invented publication outcomes.
- A decision memo after the pilot: whether learned flow transport improves on resampling, SMC and ordinary warm-starting; dominant time costs; failure cases; recommended next experiments.

**Most important priority:** demonstrate a correct, cheap baseline and establish whether learning a map adds anything before investing in a large-scale implementation. The central hypothesis is sequential reuse of acquisition distributions, not merely that flow matching is fashionable or that an ODE sampler takes fewer steps than a diffusion sampler.
