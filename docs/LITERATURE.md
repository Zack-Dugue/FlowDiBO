# Literature and equation-to-code map

The complete bibliography and hypotheses are in [RESEARCH_SPEC.md](../RESEARCH_SPEC.md). These are the references used by the runtime.

| Reference | Implementation |
|---|---|
| [Yun et al., ICML 2025, DiBO](https://proceedings.mlr.press/v267/yun25a.html) | Acquisition posterior and ensemble UCB in targets.py. Official trajectory-balance and postprocessing in the pinned baseline. |
| [Lipman et al., Flow Matching](https://arxiv.org/abs/2210.02747) and [Tong et al., generalized CFM](https://arxiv.org/abs/2302.00482) | Straight paths and conditional velocity MSE in training.py, with optional balanced minibatch OT assignments. |
| [Zhang et al., energy-weighted flow matching](https://arxiv.org/abs/2503.04975) | The target tilt enters the empirical endpoint sampler once. |
| [Del Moral et al., SMC samplers](https://doi.org/10.1111/j.1467-9868.2006.00553.x) | Log weights, conditional ESS, resampling and MH in weights.py and smc.py. |
| [Arbel et al., ICML 2021, Annealed Flow Transport](https://proceedings.mlr.press/v139/arbel21a.html) | Reverse-KL maps fit on a separate particle bank, with exact discrete-map change of variables. |
| [Dinh et al., Real NVP](https://arxiv.org/abs/1605.08803) | Coupling transforms with exact determinant and inverse in models.py. |
| [Venkatraman et al., RTB](https://arxiv.org/abs/2405.20971) | Stochastic trajectory-balance correction via upstream QFlow in the DiBO launch and shared-target test. |
| [Hansen, CMA-ES tutorial](https://arxiv.org/abs/1604.00772) and [Eriksson et al., TuRBO](https://arxiv.org/abs/1910.01739) | Rank-mu CMA-ES in bounded latent coordinates and single-region GP BO in classical.py. See also the [BoTorch tutorial](https://botorch.org/docs/v0.15.1/tutorials/turbo_1). |

## Shared measure

All FlowDiBO posterior energies are defined in latent coordinates. Gibbs acquisition tilts, frozen-prior incremental weight differences, general changing-prior differences, and exactly corrected coupling-map weights follow the derivations in sections 3–5 of the research specification. Empirical sequential CFM fits an approximate pushforward. The density-aware path uses the bijection’s analytic determinant and accounts for each prior change. The online loop uses independently fitted snapshots; finite-particle accuracy depends on overlap and model fit.
