#!/bin/bash
# Compute job for the ResearchGym train/test evaluation split.
#
# The prediction artifacts already exist under outputs/*; this job only scores
# them on the visible train slice and held-out test slice.

set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
