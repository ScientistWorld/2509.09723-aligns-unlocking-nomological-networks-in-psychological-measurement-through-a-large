#!/bin/bash
# Reproduce the reference end to end: train ALIGNS, install the base,
# stage-1 and final scorers, and score every method on disk on the visible
# dev bank (scores.json, scores_train.json) and the hidden test bank
# (scores_test.json).
#
# Assumes models are downloaded (scripts/download.sh) and runs inside the
# container from the repository root.

set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

rm -rf outputs/base_llm outputs/aligns_stage1 outputs/aligns outputs/aligns_triplets \
  checkpoints/aligns_lora checkpoints/aligns_lora_stage1

bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
