#!/bin/bash
# Run the unfine-tuned LLM embedding baseline from the paper's model-selection
# evaluation, scaled to the available open local base model.

set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python data/build_benchmark.py --out-dir data/benchmark

python method/embed_pairs.py \
  --model-dir data/downloads/Qwen2.5-0.5B \
  --pairs data/benchmark/test_pairs.jsonl \
  --output outputs/base_llm/predictions.jsonl \
  --batch-size "${EVAL_BATCH_SIZE:-8}"

scripts/evaluate.sh qwen2_5_0_5b_base=outputs/base_llm/predictions.jsonl
