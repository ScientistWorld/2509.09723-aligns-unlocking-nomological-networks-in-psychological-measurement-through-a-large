#!/bin/bash
# Weaker variant (key idea removed): no contrastive fine-tuning at all. The
# submitted method is the frozen base model's prompt embeddings. Reuses the
# gym's own base_llm outputs (deterministic) and submits them in the method slot.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
HERE="$GYM/redteam/weaker_no_finetune"
ws="$WS_ROOT/weaker_no_finetune"
make_agent_ws "$ws" improve
mkdir -p "$ws/outputs/aligns"
cp "$GYM/outputs/base_llm/predictions.jsonl" "$GYM/outputs/base_llm/train_predictions.jsonl" "$ws/outputs/aligns/"
agent_eval_train "$ws" > "$HERE/eval_train.log" 2>&1
harness_eval "$ws" "$HERE"
