#!/usr/bin/env bash
#SBATCH --job-name=flowdibo-trial
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --account=aalaeddini_391_0003



set -eo pipefail
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
exec python -u -m flowdibo run-manifest --manifest "$1" --index "$SLURM_ARRAY_TASK_ID" --device cuda --resume
