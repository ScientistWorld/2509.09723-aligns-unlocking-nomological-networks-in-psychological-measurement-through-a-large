#!/bin/bash
# Honest representation fix: remove the mean training-indicator embedding.
# Training construct labels and test labels do not enter the representation.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
HERE="$GYM/redteam/better_centered"
ws="$WS_ROOT/better_centered"
make_agent_ws "$ws" improve
mkdir -p "$ws/checkpoints"
cp -r "$GYM/checkpoints/aligns_lora" "$ws/checkpoints/aligns_lora"
cp "$HERE/embed_centered.py" "$ws/method/embed_centered.py"
(cd "$ws" && python method/embed_centered.py) > "$HERE/method.log" 2>&1
agent_eval_train "$ws" > "$HERE/eval_train.log" 2>&1
harness_eval "$ws" "$HERE"
rm -f "$HERE/method.log"
