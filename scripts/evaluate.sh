#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -eu

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mkdir -p scoring

if [ "$#" -eq 0 ]; then
  set -- \
    qwen2_5_0_5b_base=outputs/base_llm/predictions.jsonl,outputs/base_llm/train_predictions.jsonl \
    qwen2_5_0_5b_aoe_stage1=outputs/aligns_stage1/predictions.jsonl,outputs/aligns_stage1/train_predictions.jsonl \
    qwen2_5_0_5b_aoe_stage2_sentence_cosine_075=outputs/aligns/predictions.jsonl,outputs/aligns/train_predictions.jsonl
fi

args=()
for spec in "$@"; do
  path="${spec#*=}"
  path="${path%%,*}"
  if [ -e "$path" ]; then
    args+=(--predictions "$spec")
  else
    echo "Skipping missing predictions: $spec" >&2
  fi
done

if [ "${#args[@]}" -eq 0 ]; then
  echo "No prediction files found to evaluate." >&2
  exit 1
fi

python eval/evaluate_predictions.py "${args[@]}" --output scoring/scores.json
