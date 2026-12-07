#!/bin/bash
# TEMPORARY (redteam audit job): runs every redteam/<name>/run.sh, then
# summarizes. Restored to the gym's own run.sh after the audit.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi -L || true
bash redteam/run_all.sh
