#!/bin/bash
# Better variant (more training): the same two-stage ALIGNS procedure, but 3
# passes over each stage's triplets instead of 1 (180 instead of 60 steps per
# stage). Everything else is the reference default. 3 seeds.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
for seed in 42 1 2; do
  EPOCHS=3 variant_seed_run better_more_epochs "$seed"
done
