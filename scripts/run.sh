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

# Full compact-benchmark run. This fits comfortably on a test GPU node and
# evaluates the unfine-tuned base, first-stage adapter, and final two-stage
# adapter.
MAX_STEPS="${MAX_STEPS:-0}" BATCH_SIZE="${BATCH_SIZE:-4}" EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}" scripts/method.sh
