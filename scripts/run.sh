#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

python data/build_benchmark.py --out-dir data/benchmark

# Test-node smoke run: enough steps to verify QLoRA + AoE-style triplet
# training, adapter saving, embedding export, and evaluation.
MAX_STEPS="${MAX_STEPS:-40}" BATCH_SIZE="${BATCH_SIZE:-2}" EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4}" scripts/method.sh
