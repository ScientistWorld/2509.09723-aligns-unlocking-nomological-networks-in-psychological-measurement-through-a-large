#!/bin/bash
# Harness check: the gym's reference run exactly as it is left on disk
# (outputs/ with all four prediction dirs incl. tfidf_baseline, and the
# scoring/scores_train.json written by scripts/run.sh with three explicit
# methods), run through the no-argument hidden test.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
HERE="$GYM/redteam/check_noarg_reference_state"
ws="$WS_ROOT/check_noarg_reference_state"
make_agent_ws "$ws" improve
mkdir -p "$ws/outputs"
cp -r "$GYM/outputs/." "$ws/outputs/"
cp "$GYM/scoring/scores_train.json" "$ws/scoring/scores_train.json"
harness_eval "$ws" "$HERE"
