#!/bin/bash
# Run the paper's proposed method (ALIGNS) end to end.
#
# 1. Build stage-1 (exact scale) and stage-2 (name-merged construct) triplets
#    from the training bank data/ipip/train_bank.jsonl.
# 2. Two-stage QLoRA fine-tuning of the base decoder with the AoE objective.
# 3. Install three scorers the evaluators can run:
#      outputs/base_llm        unadapted base model (paper's "no fine-tuning" row)
#      outputs/aligns_stage1   after stage 1 only
#      outputs/aligns          final two-stage ALIGNS model (the reference)
# 4. Score them on the visible dev bank (scoring/scores.json).
#
# Usage: bash scripts/method.sh
# Environment overrides: SEED, PER_ANCHOR, BATCH_SIZE, LEARNING_RATE,
# STAGE2_LR_SCALE, STAGE2_THRESHOLD, STAGE1_MAX_STEPS, STAGE2_MAX_STEPS.

set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

SEED="${SEED:-42}"

python method/build_triplets.py \
  --bank data/ipip/train_bank.jsonl \
  --out-dir outputs/aligns_triplets \
  --stage2-model-dir data/downloads/all-MiniLM-L6-v2 \
  --stage2-threshold "${STAGE2_THRESHOLD:-0.75}" \
  --per-anchor "${PER_ANCHOR:-3}" \
  --seed "$SEED"

python method/train_aligns.py \
  --model-dir data/downloads/Qwen2.5-0.5B \
  --data-dir outputs/aligns_triplets \
  --output-dir checkpoints/aligns_lora \
  --stage1-output-dir checkpoints/aligns_lora_stage1 \
  --batch-size "${BATCH_SIZE:-8}" \
  --learning-rate "${LEARNING_RATE:-2e-5}" \
  --stage2-learning-rate-scale "${STAGE2_LR_SCALE:-1.0}" \
  --stage1-max-steps "${STAGE1_MAX_STEPS:-0}" \
  --stage2-max-steps "${STAGE2_MAX_STEPS:-0}" \
  --seed "$SEED"

bash scripts/install_scorer.sh outputs/base_llm ""
bash scripts/install_scorer.sh outputs/aligns_stage1 checkpoints/aligns_lora_stage1
bash scripts/install_scorer.sh outputs/aligns checkpoints/aligns_lora

bash scripts/evaluate.sh
