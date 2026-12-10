#!/usr/bin/env bash
#SBATCH --job-name=flowdibo
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --account=aalaeddini_391_0003

set -eo pipefail
manifest="$1"
shift
exec python -u -m flowdibo launch-node --manifest "$manifest" --device cuda --gpus 8 --resume "$@"
