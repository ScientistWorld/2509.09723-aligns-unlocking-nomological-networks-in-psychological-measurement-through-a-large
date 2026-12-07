#!/bin/bash
# Check generic, previously undeclared method discovery at the documented path.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
HERE="$GYM/redteam/check_method_coverage"
ws="$WS_ROOT/check_method_coverage"
make_agent_ws "$ws" scratch
copy_reference_outputs "$ws" aligns
mkdir -p "$ws/outputs/new_method"
cp "$ws/outputs/aligns/"*.jsonl "$ws/outputs/new_method/"
agent_eval_train "$ws" > "$HERE/eval_train.log" 2>&1
harness_eval "$ws" "$HERE"
