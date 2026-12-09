# FlowDiBO

FlowDiBO benchmarks flow matching and sequential particle updates for online, batch black-box optimization. It includes sample-only CFM, importance resampling, tempered SMC with MH, corrected invertible transport, and classical controls. The DiBO baseline runs the authors’ pinned ICML 2025 implementation. [DiBO paper](https://proceedings.mlr.press/v267/yun25a.html) · [Reference GitHub checkout](https://github.com/umkiyoung/DiBO/tree/31ff265563a01a13c34c3038cc13f84c60a9e5a0)

- [Architecture](docs/ARCHITECTURE.md)
- [Research specification](RESEARCH_SPEC.md)
- [Verification and status](STATUS.md)
- [Pilot results and decision memo](docs/DECISION_MEMO.md)

## Install and smoke test

Use Python 3.11 or 3.12. For a new CPU environment, run from the repository root.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c requirements-lock.txt -e '.[dev]'
pytest -q
bash scripts/smoke.sh
~~~

The smoke suite runs all eight core methods on 2D and 10D Rastrigin, with 44 queries per run. It writes a checkpoint, oracle ledger, plots, and an analytic importance-sampling check. The script resumes its existing output. Pass a new directory as its first argument for a fresh run. The synthetic objectives require no dataset or login.

## Where the data comes from

For the synthetic benchmarks you can install the environment on a login node and run offline on the compute node. Each trial starts with a seeded Sobol design. The objective evaluates those points locally, and each subsequent batch of evaluations adds observations for the next optimizer round. Each independent trial writes its own `oracle_calls.csv` and `checkpoints/latest.pt` under its output directory. Put that directory on persistent storage if you want to resume across jobs.

For RoverPlanning, clone the pinned DiBO revision shown below, install `.[rover]` in the FlowDiBO environment, and set `FLOWDIBO_DIBO_CHECKOUT` to the checkout’s absolute path. The upstream simulator scores proposed trajectories locally. Running the official diffusion baseline also requires its separate environment described below.

## Launch on eight A100s

In a fresh cluster environment, install the CUDA wheel in place of the CPU wheel. CUDA 11.8 and 12.6 builds are available for the tested PyTorch release. Pick the wheel supported by the node’s NVIDIA driver. [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/#v271)

~~~bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -c requirements-lock.txt -e '.[dev]'
python -c 'import torch; print(torch.__version__, torch.cuda.device_count())'
pytest -q -m cuda
~~~

Create a paired trial manifest on the shared filesystem. A100 defaults use a 5-member, width-256 surrogate, width-256 flow with 4 residual blocks, 2,048 particles, and 8,192 prior proposals. Each trial occupies one GPU. Eight worker processes consume the manifest independently.

~~~bash
mkdir -p logs
flowdibo sweep --config configs/pilot.yaml \
  --methods random,sobol,prior_only,prior_is,fm_fresh,fm_warm,seq_resample,seq_fm \
  --tasks rastrigin:20,rosenbrock:50 --seeds 0:4 --device cuda --output runs/pilot
~~~

Inside an existing eight-GPU allocation, launch the node workers directly.

~~~bash
flowdibo launch-node --manifest runs/pilot/manifest.json --gpus 8 --resume
~~~

To request the node with Slurm, activate the environment before submitting and supply your cluster’s account, partition, and any site-specific GRES options. The included node job requests eight GPUs and 32 CPU cores. An array template is also included for one GPU per allocation. [Slurm GRES documentation](https://slurm.schedmd.com/gres.html)

~~~bash
sbatch --account YOUR_ACCOUNT --partition YOUR_PARTITION \
  scripts/slurm_node.sbatch runs/pilot/manifest.json

# Alternative allocation pattern for the same 64-trial manifest
sbatch --account YOUR_ACCOUNT --partition YOUR_PARTITION --array=0-63%8 \
  scripts/slurm_array.sbatch runs/pilot/manifest.json
~~~

Use a different output root for each ablation. This manifest switches to an adaptive density prior and includes corrected samplers.

~~~bash
flowdibo sweep --config configs/pilot_density.yaml \
  --methods prior_is,fm_fresh,fm_warm,seq_smc,seq_transport_smc \
  --tasks rastrigin:20,rosenbrock:50 --seeds 0:4 --output runs/density
~~~

## Run one trial

~~~bash
flowdibo run --config configs/pilot.yaml --method seq_fm --seed 0 \
  --set task.dim=50 --set flow.steps=4 --output runs/seq-example
~~~

Add `--dry-run` to see the resolved settings without an evaluation. Add `--resume` with the original settings and device to continue. `--stop-after-round 1` pauses after one post-initial batch and can be used to verify resume. [Run artifacts and recovery](docs/REPRODUCIBILITY.md)

| Method | Algorithm |
|---|---|
| `random`, `sobol` | Uniform random proposals or continuation of the initial Sobol stream |
| `prior_only`, `prior_is` | Prior draws or acquisition-weighted resampling |
| `fm_fresh`, `fm_warm` | Gaussian-source flow matching with fresh or reused velocity parameters |
| `seq_resample`, `seq_resample_jitter`, `seq_fm` | Fixed-prior particle reuse via resampling, jittered resampling, or a CFM map |
| `seq_smc`, `seq_transport_smc` | Density-aware SMC, with an optional corrected invertible map |
| `surrogate_multistart` | Surrogate ascent, requiring `--set selection.local_steps=10` or another positive count |
| `cem`, `cmaes`, `turbo` | Classical search controls. TuRBO uses the `bo` extra. |

## Run the official diffusion baseline

Clone the pinned source separately and set up its isolated interpreter. The adapter can use that interpreter while FlowDiBO stays in the main environment. [Upstream settings and version differences](docs/BASELINE_DEVIATIONS.md)

~~~bash
git clone https://github.com/umkiyoung/DiBO.git ../DiBO
git -C ../DiBO checkout 31ff265563a01a13c34c3038cc13f84c60a9e5a0
python -m venv .dibo-venv
.dibo-venv/bin/python -m pip install torch==2.7.1 \
  --index-url https://download.pytorch.org/whl/cpu
.dibo-venv/bin/python -m pip install -r configs/paper_dibo/requirements.txt

flowdibo dibo-run --config configs/paper_dibo/smoke.yaml --checkout ../DiBO \
  --python .dibo-venv/bin/python --device cpu --threads 1 --output runs/dibo-smoke
~~~

Install the appropriate CUDA wheel in the DiBO environment for its GPU trials. To launch several seeds via the same Slurm template, create a DiBO manifest.

~~~bash
flowdibo dibo-sweep --config configs/paper_dibo/ackley_200.yaml \
  --checkout ../DiBO --python .dibo-venv/bin/python --seeds 0:8 \
  --manifest runs/paper/dibo-manifest.json --output runs/paper --device cuda
~~~

Add `--warm proxy,prior,posterior` to a DiBO sweep to include an explicit warm-start ablation for the same seeds. For FlowDiBO on the matched 200D Ackley task, use `configs/paper_dibo/flow_matched.yaml`. The shared task protocol matches bounds, initial Sobol designs, reward direction, and total query budget. For the **same acquisition target**, the separate `matched-dibo` diagnostic uses one frozen upstream diffusion prior and one energy for RTB, CFM and importance resampling.

~~~bash
python -m pip install torchdiffeq==0.2.5
flowdibo matched-dibo --config configs/analytic.yaml --checkout ../DiBO \
  --case gaussian_tilt --output results/shared_target.json
~~~

## Aggregate and inspect

~~~bash
flowdibo sample-test --config configs/analytic.yaml --case mixture_reversal \
  --method seq_transport_smc --seed 0 --output results/mixture
flowdibo aggregate --runs-dir runs/pilot --output results/current_pilot
flowdibo plot --input results/current_pilot --output results/current_pilot/figures
~~~

The run snapshots record original objective values, pre-query predictions, timing phases, fit-update counts and inference diagnostics. The aggregate command writes seed-level data and paired bootstrap comparisons. Use `configs/main.yaml` for a larger synthetic budget, `configs/paper_dibo/flow_rover_100.yaml` for the optional pinned RoverPlanning objective, and `scripts/run_colab.py` for a single Colab trial.
