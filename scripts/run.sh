#!/bin/bash
# Temporary audit follow-up job. Restored after all audit runs finish.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi -L || true
bash redteam/run_followup.sh
