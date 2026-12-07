#!/bin/bash
# Compute job: reproduce the reference end to end on the IPIP banks, then run
# the iteration-11 hardening audit (variants, brute-force checks, shortcuts)
# through the same evaluators.

set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

nvidia-smi || true

if [ ! -e checkpoints/aligns_lora/training_metrics.json ] || [ ! -x outputs/aligns/predict ]; then
  bash scripts/reproduce.sh
else
  bash scripts/evaluate.sh
  bash scripts/evaluate_train.sh
  bash scripts/evaluate_test.sh
fi
mkdir -p redteam/hardening/results/training
cp checkpoints/aligns_lora/training_metrics.json redteam/hardening/results/training/reference_s42.metrics.json
cp outputs/aligns_triplets/data_effect.json redteam/hardening/results/training/reference_s42.data_effect.json

bash redteam/hardening/run_hardening.sh
