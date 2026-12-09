#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-runs/smoke}"
python -m flowdibo sweep --config configs/smoke.yaml \
  --methods random,sobol,prior_only,prior_is,fm_fresh,fm_warm,seq_resample,seq_fm \
  --tasks rastrigin:2,rastrigin:10 --seeds 0 --device cpu --output "$out" --execute --resume
python -m flowdibo aggregate --runs-dir "$out" --output "$out/results"
python -m flowdibo plot --input "$out/results" --output "$out/results/figures"
python -m flowdibo sample-test --config configs/analytic.yaml --case gaussian_tilt \
  --method prior_is --device cpu --seed 0 --output "$out/results/analytic"
