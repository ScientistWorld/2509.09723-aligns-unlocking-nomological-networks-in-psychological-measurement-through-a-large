#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
HERE="$GYM/redteam/check_tfidf_baseline"
ws="$WS_ROOT/check_tfidf_baseline"
make_agent_ws "$ws" scratch
# Reuse exactly the reproduction's trained-output cache for the sanity check.
copy_reference_outputs "$ws" tfidf_baseline
agent_eval_train "$ws" > "$HERE/eval_train.log" 2>&1
harness_eval "$ws" "$HERE"
