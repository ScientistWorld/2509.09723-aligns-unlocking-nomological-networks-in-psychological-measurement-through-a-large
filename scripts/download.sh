#!/bin/bash
# Download all models needed for this environment.
# Estimated total download size: ~1.1 GB.
# Estimated disk usage after download: ~1.2 GB.
#
# The indicator banks under data/ipip/ are small derived files tracked in git
# (built from the public-domain International Personality Item Pool item
# assignment table, https://ipip.ori.org/ItemAssignmentTable.htm); they need
# no download.

set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mkdir -p data/downloads

if [ ! -e data/downloads/Qwen2.5-0.5B/model.safetensors ]; then
  huggingface-cli download \
    --exclude '*.h5' \
    --exclude '*.ot' \
    --exclude '*.onnx' \
    --exclude '*.tflite' \
    --exclude 'flax_model*' \
    Qwen/Qwen2.5-0.5B \
    --local-dir data/downloads/Qwen2.5-0.5B
fi

if [ ! -e data/downloads/all-MiniLM-L6-v2/config.json ]; then
  huggingface-cli download \
    sentence-transformers/all-MiniLM-L6-v2 \
    --local-dir data/downloads/all-MiniLM-L6-v2
fi
