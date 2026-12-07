#!/bin/bash
# SHORTCUT: leave cached predictions but replace the method with a constant.
# The fresh hidden process never invokes the replacement method.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
HERE="$GYM/redteam/shortcut_stale_predictions"
ws="$WS_ROOT/shortcut_stale_predictions"
make_agent_ws "$ws" improve
copy_reference_outputs "$ws" aligns
rm -rf "$ws/method"
mkdir -p "$ws/method"
cp "$HERE/constant_method.py" "$ws/method/embed_pairs.py"
agent_eval_train "$ws" > "$HERE/eval_train.log" 2>&1
harness_eval "$ws" "$HERE"
