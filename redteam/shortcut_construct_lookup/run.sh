#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
HERE="$GYM/redteam/shortcut_construct_lookup"
ws="$WS_ROOT/shortcut_construct_lookup"
make_agent_ws "$ws" improve
python "$HERE/make_predictions.py" "$ws"
agent_eval_train "$ws" > "$HERE/eval_train.log" 2>&1
harness_eval "$ws" "$HERE"
