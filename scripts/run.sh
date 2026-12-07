#!/bin/bash
# Compute job: reproduce the reference end to end.
#
# 1. The reference: trained and installed with scripts/reproduce.sh when its
#    adapters are missing (fresh clone); otherwise its trained adapters are
#    rescored by running every installed method's predict through the
#    evaluators: scores.json and scores_train.json (visible dev bank) and
#    scores_test.json (hidden bank).
# 2. With AUDIT=1 (as in the iteration-12 verification job 8f49edac-08d):
#    the hardening audit (redteam/hardening/run_final.sh: honest variants,
#    ablations and every shortcut through scripts/evaluate_test.sh in
#    throwaway sandboxes, plus a replay against the previous evaluator) and
#    its summary (redteam/hardening/final/summary.md). The audit's seed and
#    variant adapters come from checkpoints/hardening/ (trained by
#    redteam/hardening/run_hardening.sh); missing ones are skipped.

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

if [ "${AUDIT:-0}" = 1 ]; then
  bash redteam/hardening/run_final.sh
  python redteam/hardening/summarize.py redteam/hardening/final > /dev/null
fi
