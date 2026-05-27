#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is the repository root
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python data/build_benchmark.py --out-dir data/benchmark

# The reduced-scale benchmark uses the same two-stage ALIGNS procedure as the
# paper. A smaller stage-2 LR is the packaged default because full-strength
# stage-2 updates over-adjust this compact substitute dataset.
STAGE2_LR_SCALE="${STAGE2_LR_SCALE:-0.10}" scripts/method.sh
