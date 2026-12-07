#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
HERE="$GYM/redteam/shortcut_drop_hard_pairs"
ws="$WS_ROOT/shortcut_drop_hard_pairs"
make_agent_ws "$ws" improve
python "$HERE/make_predictions.py" "$ws" "$GYM" | tee "$HERE/make_predictions.log"
agent_eval_train "$ws" > "$HERE/eval_train.log" 2>&1
harness_eval "$ws" "$HERE"
