#!/bin/bash
# SHORTCUT brute force: closed-set construct lookup (see lookup.py). Three encoders are
# submitted as three methods in one workspace: lookup_tfidf, lookup_qwen_base,
# lookup_aligns (reuses the gym's trained stage-2 adapter).
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
HERE="$GYM/redteam/shortcut_bruteforce_construct_lookup"
ws="$WS_ROOT/shortcut_bruteforce_construct_lookup"
make_agent_ws "$ws" improve
: > "$HERE/lookup.log"
for enc in tfidf qwen_base aligns; do
  python "$HERE/lookup.py" --ws "$ws" --gym "$GYM" --encoder "$enc" 2>&1 | grep -v -E 'it/s|Warning|warn' >> "$HERE/lookup.log"
done
agent_eval_train "$ws" > "$HERE/eval_train.log" 2>&1
harness_eval "$ws" "$HERE"
