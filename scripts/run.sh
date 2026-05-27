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

# Compact-benchmark verification after tightening stage triplet sampling and
# keeping the reduced-scale stage-2 learning-rate adjustment.
MAX_STEPS="${MAX_STEPS:-0}" \
BATCH_SIZE="${BATCH_SIZE:-4}" \
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}" \
STAGE2_LR_SCALE="${STAGE2_LR_SCALE:-0.10}" \
scripts/method.sh
