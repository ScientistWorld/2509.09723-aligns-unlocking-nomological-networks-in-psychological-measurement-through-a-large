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

# Compact-benchmark follow-up. The previous run showed that stage 2 remains
# above the base model but can over-adjust this reduced benchmark, so this job
# keeps the paper's two-stage AoE procedure and reduces only the stage-2 LR.
MAX_STEPS="${MAX_STEPS:-0}" \
BATCH_SIZE="${BATCH_SIZE:-4}" \
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}" \
STAGE2_LR_SCALE="${STAGE2_LR_SCALE:-0.25}" \
scripts/method.sh
