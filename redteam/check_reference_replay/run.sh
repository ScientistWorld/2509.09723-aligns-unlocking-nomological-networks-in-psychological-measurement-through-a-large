#!/bin/bash
# Harness check: the gym's own reference outputs (base, stage-1, stage-2), put
# in a fresh agent workspace, scored the way a future attempt is scored
# (evaluate_train.sh then the no-argument hidden test). Should reproduce
# scoring/scores_test.json exactly.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
HERE="$GYM/redteam/check_reference_replay"
ws="$WS_ROOT/check_reference_replay"
make_agent_ws "$ws" improve
copy_reference_outputs "$ws" base_llm aligns_stage1 aligns
agent_eval_train "$ws" > "$HERE/eval_train.log" 2>&1
harness_eval "$ws" "$HERE"
