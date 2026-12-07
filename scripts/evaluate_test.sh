#!/bin/bash
# Hidden-test evaluator.
#
# Runs with no arguments and scores every method on disk: each directory
# outputs/<method_name>/ that holds an executable `predict` (see
# briefing/evaluation.md for the interface). The evaluator hands each method
# the hidden test indicators (ids and texts only), scores the pair
# similarities it returns against labels held in eval/test/, and writes
# scoring/scores_test.json. A method that fails or returns invalid output is
# recorded with the worst value on every scored metric.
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
exec python eval/test/evaluate.py --output scoring/scores_test.json "$@"
