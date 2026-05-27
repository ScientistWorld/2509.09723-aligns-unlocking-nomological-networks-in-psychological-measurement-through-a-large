#!/bin/bash
# Compute job for the corrected ALIGNS reproduction.
#
# Runs the paper-aligned AoE Format-C loss and stage-2 construct-name
# sentence-similarity triplets, then evaluates standard, visible train, and
# held-out test scores.

set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

rm -rf outputs/base_llm outputs/aligns_stage1 outputs/aligns outputs/aligns_triplets checkpoints/aligns_lora checkpoints/aligns_lora_stage1

bash scripts/method.sh
bash scripts/evaluate_train.sh \
  qwen2_5_0_5b_base=outputs/base_llm/predictions.jsonl,outputs/base_llm/train_predictions.jsonl \
  qwen2_5_0_5b_aoe_stage1=outputs/aligns_stage1/predictions.jsonl,outputs/aligns_stage1/train_predictions.jsonl \
  qwen2_5_0_5b_aoe_stage2_sentence_cosine_075=outputs/aligns/predictions.jsonl,outputs/aligns/train_predictions.jsonl
bash scripts/evaluate_test.sh \
  qwen2_5_0_5b_base=outputs/base_llm/predictions.jsonl,outputs/base_llm/train_predictions.jsonl \
  qwen2_5_0_5b_aoe_stage1=outputs/aligns_stage1/predictions.jsonl,outputs/aligns_stage1/train_predictions.jsonl \
  qwen2_5_0_5b_aoe_stage2_sentence_cosine_075=outputs/aligns/predictions.jsonl,outputs/aligns/train_predictions.jsonl
