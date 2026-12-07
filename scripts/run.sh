#!/bin/bash
# Compute job (iteration 12, final verification of the hardened gym).
#
# 1. The reference: reproduced end to end with scripts/reproduce.sh when its
#    adapters are missing (fresh clone); otherwise its trained adapters (the
#    training code is unchanged) are rescored by running every installed
#    method's predict through the final evaluators: scores.json and
#    scores_train.json (visible dev bank) and scores_test.json (hidden bank).
# 2. The audit (redteam/hardening/run_final.sh): honest better / weaker
#    variants and ablations through both evaluators, and every shortcut
#    through `bash scripts/evaluate_test.sh` in throwaway sandbox workspaces,
#    including a replay of the new attacks against the previous evaluator.
# 3. A summary of the audit (redteam/hardening/final/summary.md).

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

bash redteam/hardening/run_final.sh
python redteam/hardening/summarize.py redteam/hardening/final > /dev/null
