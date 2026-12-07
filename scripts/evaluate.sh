#!/bin/bash
# Standard evaluation entry point.
#
# Scores every method on disk (each outputs/<method_name>/ with an executable
# `predict`, see briefing/evaluation.md) on the visible dev bank and writes
# scoring/scores.json. This is the same measurement as
# scripts/evaluate_train.sh; the hidden test applies the identical protocol
# to an indicator bank that is not in the workspace.
#
# Self-contained: uses only eval/ and data/, never method/.
#
# Optional: --methods-root DIR to score methods under another directory.

set -eu

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Recover from an interrupted earlier run (the evaluators make eval/
# unreadable while methods run).
chmod -R u+rwX eval 2>/dev/null || true

mkdir -p scoring
# exec: the shell is replaced by the evaluator, so nothing a method writes
# into this script while it runs can be executed afterwards.
exec python eval/train/evaluate.py --output scoring/scores.json "$@"
