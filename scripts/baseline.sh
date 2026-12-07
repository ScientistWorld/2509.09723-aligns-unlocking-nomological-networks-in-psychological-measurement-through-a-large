#!/bin/bash
# Install and score the unfine-tuned base-model embedding baseline from the
# paper's model-selection table (no fine-tuning), using the open local base
# model. The character n-gram TF-IDF baseline is computed by the evaluators
# themselves and needs no installation.

set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

bash scripts/install_scorer.sh outputs/base_llm ""
bash scripts/evaluate.sh
