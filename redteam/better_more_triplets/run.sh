#!/bin/bash
# Better variant (more training data): each training anchor gets 7
# positive/negative triplets instead of 3 (every other same-construct train
# indicator is used as a positive). 560 instead of 240 stage-1 triplets.
# One pass, reference defaults otherwise. 3 seeds.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
prep_more_triplets() {  # the agent edits method/build_triplets.py
  python - "$1/method/build_triplets.py" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
for old in ("min(3, len(positives))", "min(3, len(negatives))"):
    assert old in s, old
    s = s.replace(old, old.replace("3", "7"))
open(p, "w").write(s)
PY
}
for seed in 42 1 2; do
  variant_seed_run better_more_triplets "$seed" prep_more_triplets
done
