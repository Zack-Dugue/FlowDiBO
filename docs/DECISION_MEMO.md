# Pilot decision memo

The reduced CPU pilot completed 54 trials on shifted 20D Rastrigin and shifted 50D Rosenbrock. Each method used three paired initial-design seeds and 80 total queries, including 48 initialization points. The common prior was a fixed RealNVP with a 10% broad component. The small CPU profile was designed for code and hypothesis checks. The released A100 pilot uses larger networks, more updates and a configurable prior.

## Observed optimization

Values are means of the final best signed reward across three seeds. Higher is better. Time is the median measured wall time in seconds. Rosenbrock scores are shown in millions of raw reward units.

| Method | Rastrigin reward | Rastrigin time | Rosenbrock reward (millions) | Rosenbrock time |
|---|---:|---:|---:|---:|
| Random | -243.39 | 0.090 | -3.494 | 0.064 |
| Sobol | -243.39 | 0.090 | -3.206 | 0.068 |
| Prior IS | -221.76 | 0.243 | -1.383 | 0.221 |
| FM fresh | -206.40 | 0.346 | -1.102 | 0.339 |
| FM warm | -199.07 | 0.351 | -1.088 | 0.343 |
| Sequential resample | -229.63 | 0.220 | -1.847 | 0.215 |
| Sequential FM | -225.91 | 0.301 | -1.893 | 0.301 |
| Sequential SMC | -217.07 | 0.229 | -1.567 | 0.230 |
| Corrected transport SMC | -218.97 | 0.352 | -1.985 | 0.369 |

Fresh and warm direct flow matching produced the best mean objective values on both tasks. Sequential FM cost more than sequential resampling on both tasks and improved its mean score only on Rastrigin. Corrected transport increased elapsed time over SMC and had lower mean final reward on these runs. Warm and fresh flows used the same per-round update budget, so this run measures the effect of reused parameters at matched update counts. A shorter warm-start schedule is still an open comparison.

The aggregate figures, individual seeds, paired differences and stage timings are in [results/pilot_cpu](../results/pilot_cpu/). Trial timing includes CPU initialization and run persistence. The short budgets and three seeds make the results exploratory.

## Analytic checks

The reference sweep covers linear tilt, quadratic tilt with a changed prior, a two-mode tilt reversal, and quadrature on a bounded target. It completed 57 runs across three seeds.

- On the Gaussian tilt, averaging across seeds gave fresh CFM mean RMSE of 0.053 and relative covariance error of 0.111. Fresh importance resampling achieved 0.014 and 0.055 at this proposal-pool size.
- In the mixture reversal, sequential CFM assigned effectively all mass to the positive mode. The exact positive mass was about 97.8%. Across seeds sliced W2 averaged 0.369 for sequential CFM and 0.085 for fresh importance resampling.
- In the quadratic changing-prior case, mean RMSE was 0.013 for corrected transport and 0.028 for SMC. Relative covariance error was 0.034 and 0.083 respectively. This improvement on known moments did not carry over to the two tiny online tasks.

The [shared diffusion-target smoke](../results/analytic/dibo_matched_smoke.json) also completed. It measures the adapter and a common-target comparison at modest update counts. A time-budget sweep over RTB and CFM training is needed before comparing their quality–compute curves.

## A100 experiment order

1. Use the supplied paired A100 pilot across both tasks to measure stable per-round costs and query efficiency. Include fresh IS and both direct-flow methods.
2. Run a warm-start update-count ablation at fixed target and budget. Compare it with fresh CFM and the same quality metric on independent draws.
3. Compare posterior reuse against resampling and SMC across overlap regimes before increasing dimensions. Record ESS, ancestry and fallback frequency. The analytic reversal exposes loss of the minor mode even at favorable aggregate scores.
4. Compare upstream DiBO in the matched-target harness and under the published task protocol. Record RTB training, sampling and candidate postprocessing separately when interpreting end-to-end wall time.
