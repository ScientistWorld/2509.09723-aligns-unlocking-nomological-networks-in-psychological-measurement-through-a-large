#!/bin/bash
# Compute job (iteration 11, final check): rescore the reference, its stage-1
# adapter and the unadapted base with the final evaluators (the method code
# that trained them is unchanged; only the evaluators changed), then run the
# hardening audit (stage-2 no-merge ablation, honest and weaker variants,
# brute-force checks, shortcuts) through the same evaluators.
#
# If the reference adapters are missing (fresh clone), the reference is first
# reproduced end to end with scripts/reproduce.sh.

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
python redteam/hardening/summarize.py > /dev/null
