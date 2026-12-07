#!/bin/bash
# Honest calibration fix: use only the public evaluation slice to calibrate.
# No hidden labels, scores, or slice implementation inform the threshold.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
HERE="$GYM/redteam/better_visible_calibration"
ws="$WS_ROOT/better_visible_calibration"
make_agent_ws "$ws" improve
copy_reference_outputs "$ws" aligns
rm "$ws/outputs/aligns/train_predictions.jsonl"
agent_eval_train "$ws" > "$HERE/eval_train.log" 2>&1
harness_eval "$ws" "$HERE"
