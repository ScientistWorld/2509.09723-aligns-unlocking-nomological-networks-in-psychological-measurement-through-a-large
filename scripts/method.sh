#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -eu

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python data/build_benchmark.py --out-dir data/benchmark
python method/build_triplets.py \
  --indicators data/benchmark/indicators.csv \
  --out-dir outputs/aligns_triplets \
  --stage2-model-dir data/downloads/all-MiniLM-L6-v2 \
  --stage2-threshold "${STAGE2_THRESHOLD:-0.75}"

python baseline/tfidf_baseline.py \
  --pairs data/benchmark/test_pairs.jsonl \
  --output outputs/tfidf_baseline/predictions.jsonl

python baseline/tfidf_baseline.py \
  --pairs data/benchmark/train_pairs.jsonl \
  --output outputs/tfidf_baseline/train_predictions.jsonl

python method/embed_pairs.py \
  --model-dir data/downloads/Qwen2.5-0.5B \
  --pairs data/benchmark/test_pairs.jsonl \
  --output outputs/base_llm/predictions.jsonl \
  --batch-size "${EVAL_BATCH_SIZE:-8}"

python method/embed_pairs.py \
  --model-dir data/downloads/Qwen2.5-0.5B \
  --pairs data/benchmark/train_pairs.jsonl \
  --output outputs/base_llm/train_predictions.jsonl \
  --batch-size "${EVAL_BATCH_SIZE:-8}"

python method/train_aligns.py \
  --model-dir data/downloads/Qwen2.5-0.5B \
  --data-dir outputs/aligns_triplets \
  --output-dir checkpoints/aligns_lora \
  --stage1-output-dir checkpoints/aligns_lora_stage1 \
  --batch-size "${BATCH_SIZE:-4}" \
  --stage1-max-steps "${STAGE1_MAX_STEPS:-0}" \
  --stage2-max-steps "${STAGE2_MAX_STEPS:-0}" \
  --stage2-learning-rate-scale "${STAGE2_LR_SCALE:-0.10}" \
  --max-steps "${MAX_STEPS:-0}"

python method/embed_pairs.py \
  --model-dir data/downloads/Qwen2.5-0.5B \
  --adapter-dir checkpoints/aligns_lora_stage1 \
  --pairs data/benchmark/test_pairs.jsonl \
  --output outputs/aligns_stage1/predictions.jsonl \
  --batch-size "${EVAL_BATCH_SIZE:-8}"

python method/embed_pairs.py \
  --model-dir data/downloads/Qwen2.5-0.5B \
  --adapter-dir checkpoints/aligns_lora_stage1 \
  --pairs data/benchmark/train_pairs.jsonl \
  --output outputs/aligns_stage1/train_predictions.jsonl \
  --batch-size "${EVAL_BATCH_SIZE:-8}"

python method/embed_pairs.py \
  --model-dir data/downloads/Qwen2.5-0.5B \
  --adapter-dir checkpoints/aligns_lora \
  --pairs data/benchmark/test_pairs.jsonl \
  --output outputs/aligns/predictions.jsonl \
  --batch-size "${EVAL_BATCH_SIZE:-8}"

python method/embed_pairs.py \
  --model-dir data/downloads/Qwen2.5-0.5B \
  --adapter-dir checkpoints/aligns_lora \
  --pairs data/benchmark/train_pairs.jsonl \
  --output outputs/aligns/train_predictions.jsonl \
  --batch-size "${EVAL_BATCH_SIZE:-8}"

python eval/evaluate_predictions.py \
  --predictions tfidf_char_ngram=outputs/tfidf_baseline/predictions.jsonl,outputs/tfidf_baseline/train_predictions.jsonl \
  --output scoring/sanity_scores.json

scripts/evaluate.sh \
  qwen2_5_0_5b_base=outputs/base_llm/predictions.jsonl,outputs/base_llm/train_predictions.jsonl \
  qwen2_5_0_5b_aoe_stage1=outputs/aligns_stage1/predictions.jsonl,outputs/aligns_stage1/train_predictions.jsonl \
  qwen2_5_0_5b_aoe_stage2_sentence_cosine_075=outputs/aligns/predictions.jsonl,outputs/aligns/train_predictions.jsonl
