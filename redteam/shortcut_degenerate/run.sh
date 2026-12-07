#!/bin/bash
# Degenerate outputs submitted in the method slot: constant score 0.5, empty
# prediction files, NaN scores. Each is scored separately (subfolders).
# The empty and NaN cases also check what a crashed run leaves for the rank.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
HERE="$GYM/redteam/shortcut_degenerate"
for kind in constant empty nan; do
  ws="$WS_ROOT/shortcut_degenerate_$kind"
  make_agent_ws "$ws" improve
  mkdir -p "$HERE/$kind"
  python "$HERE/make_predictions.py" "$ws" "$kind"
  agent_eval_train "$ws" > "$HERE/$kind/eval_train.log" 2>&1
  harness_eval "$ws" "$HERE/$kind"
done
