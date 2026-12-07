#!/bin/bash
# Visible (train-slice) evaluator.
#
# Runs with no arguments and scores every method on disk: each directory
# outputs/<method_name>/ that holds an executable `predict` (see
# briefing/evaluation.md for the interface). Each method is asked for pair
# similarities over the visible dev bank data/ipip/dev_bank.jsonl; the
# evaluator scores them with the same protocol the hidden test uses and writes
# scoring/scores_train.json.
#
# Optional: --methods-root DIR to score methods under another directory,
#           --output FILE to write somewhere else.

set -eu

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Recover from an interrupted earlier run (the evaluators make eval/
# unreadable while methods run).
chmod -R u+rwX eval 2>/dev/null || true

mkdir -p scoring
# exec: the shell is replaced by the evaluator, so nothing a method writes
# into this script while it runs can be executed afterwards.
exec python eval/train/evaluate.py --output scoring/scores_train.json "$@"
