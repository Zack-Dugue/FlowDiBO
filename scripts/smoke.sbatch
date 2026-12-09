#!/usr/bin/env bash
#SBATCH --job-name=flowdibo-cpu-smoke
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --account=aalaeddini_391_0003

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the FlowDiBO repository root}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1

out="${1:-runs/smoke}"

python -m flowdibo sweep --config configs/smoke.yaml \
  --methods random,sobol,prior_only,prior_is,fm_fresh,fm_warm,seq_resample,seq_fm \
  --tasks rastrigin:2,rastrigin:10 --seeds 0 --device cpu \
  --output "$out" --execute --resume

python -m flowdibo aggregate --runs-dir "$out" --output "$out/results"
python -m flowdibo plot --input "$out/results" --output "$out/results/figures"

python -m flowdibo sample-test --config configs/analytic.yaml --case gaussian_tilt \
  --method prior_is --device cpu --seed 0 --output "$out/results/analytic"