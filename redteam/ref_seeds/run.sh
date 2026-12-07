#!/bin/bash
# Reference ALIGNS method (scripts/method.sh defaults) rerun with 3 seeds.
# The seed drives triplet sampling, LoRA init and batch order. Seed 42 is the
# packaged reference seed. Results: seed_<s>/scores_test.json.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
for seed in 42 1 2; do
  variant_seed_run ref_seeds "$seed"
done
