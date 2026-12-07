#!/bin/bash
# Weaker variant (less training): the same pipeline stopped after 10 steps per
# stage instead of 60. 3 seeds.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
for seed in 42 1 2; do
  S1_STEPS=10 S2_STEPS=10 variant_seed_run weaker_less_training "$seed"
done
