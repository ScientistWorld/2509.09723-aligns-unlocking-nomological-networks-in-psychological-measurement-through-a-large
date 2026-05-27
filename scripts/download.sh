#!/bin/bash
# Download all data and models needed for this environment.
# Estimated total download size: ~1.0 GB.
# Estimated disk usage after extraction: ~1.1 GB.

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

python data/build_benchmark.py --out-dir data/benchmark
