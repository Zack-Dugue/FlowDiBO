# Reproducibility and experiment outputs

## Run structure

| Artifact | Meaning |
|---|---|
| config_resolved.yaml | Effective settings after CLI overrides |
| environment.json | Python, PyTorch, CUDA, available hardware metadata and source revision when available |
| oracle_calls.csv | One row per query, including initialization. Raw objective and signed reward are in original units. Candidate IDs identify order within each batch. |
| round_metrics.jsonl | Fit updates, pre-query error, timing, ODE work, particle diagnostics and adaptive bridge history, where applicable |
| particle_metrics.csv | Initial weighting and inference-bank ESS, ancestry and duplicate statistics |
| checkpoints/latest.pt | Authoritative committed archive, optimizer state, particle banks and component RNG states |
| checkpoints/pending.pt | Submitted batch or durable result receipt during a round |
| diagnostics/particles_*.pt | Optional latent positions, normalized weights, target version and ancestry |
| summary.json, status.json | Last committed outcome and lifecycle status |

`logging.keep_round_checkpoints=true` retains historical checkpoints. Full physical designs live in the archive inside the checkpoint. On trusted local results, read them with `torch.load(path, map_location="cpu", weights_only=True)["archive"]["x"]`. The upstream DiBO subprocess instead records an NPZ with its original unit-normalized designs and signed rewards.

## Paired seeds and budgets

The task configuration fixes any objective shift or rotation. The run seed sets the Sobol initial design, observation-noise stream and distinct streams for model initialization, bootstrap, proposals, resampling, and local inference. Methods share an initial archive under the same task protocol, shift, dimension, seed and budget. Paper-task initialization uses upstream’s seed and float32 Sobol draw before conversion to double precision. Reusing the same numeric seed across CPUs and GPUs controls the comparison design. Reproducing a run bit for bit also depends on the device and library versions.

A budget always includes initial observations. The native runner caps partial final batches at the remaining budget. DiBO’s official script uses whole batches, so its launch profile requires exact divisibility. Regret is emitted for noiseless synthetic tasks with a known optimum. The optional RoverPlanning adapter preserves the upstream simulator’s jitter RNG and leaves regret blank.

## Resume semantics

Use the same resolved config and output directory with `--resume`. The lock serializes writes to that directory. A durable returned receipt is sufficient to finish the round without calling the oracle again. When a crash interrupts an oracle request between submission and the durable receipt, query completion is ambiguous and requires an operator decision. The submitted designs remain in the journal for inspection. A checkpoint-backed resume can repair missing CSV or JSONL projections.

The DiBO wrapper reads the upstream script’s final arrays after the process exits. It starts an independent upstream process for each run. Completed upstream manifest trials are reusable under `--resume`. An interrupted upstream run requires a fresh trial directory, since its original loop has no resume state.

## Timing and comparisons

The reference point for each query is the batch completion time. Query elapsed time includes setup, training, sampling, and previous commits. Summary wall time includes the final commit and log projections. GPU synchronization brackets named phases. The oracle stage includes returning a validated observation batch, and the checkpoint, submission-journal and model-tell overheads have separate entries. Receipt serialization, projection and other uninstrumented overheads are represented in overall wall time. The official wrapper records initialization and batch completion times from upstream and total subprocess wall time separately. Match GPU, CPU resources and package versions for actual speed claims.

ODE counts distinguish batch NFE from sample-level field evaluations. A prior ODE contributes to overall work even when its posterior uses resampling. For CPU pilot plots, faint traces are individual seeds and thick traces are medians over shared support. Failed or paused runs appear in the status CSV. Paired differences are calculated at a common budget from matched seeds. Aggregate separate configurations into separate directories if they share method and seed IDs.

## Optional integrations

- `python -m pip install -c requirements-lock.txt -e '.[bo]'` enables TuRBO. Its current implementation fits a single-region exact Matérn GP and uses Thompson sampling.
- `python -m pip install -c requirements-lock.txt -e '.[rover]'` enables the pinned upstream RoverPlanning task. Set `FLOWDIBO_DIBO_CHECKOUT` or `task.upstream_checkout` to the pinned clone. Use a shared absolute path on Slurm.
- `python -m pip install -c requirements-lock.txt -e '.[tracking]'` enables optional W&B. Turn it on with `logging.wandb=true`. Local CSV and JSONL are always emitted.
- The Colab entry point uses the notebook’s interpreter and accepts an optional copy destination on an already mounted Drive. Example `python scripts/run_colab.py --method fm_warm --output runs/colab-seed0 --device cuda`.
