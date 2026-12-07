#!/bin/bash
# Honest method variant: more distinct training triplets with calibration on
# the visible evaluation slice, rather than overfit training-pair predictions.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
for seed in 42 1 2; do
  HERE="$GYM/redteam/better_more_triplets_calibrated/seed_$seed"
  [ -f "$HERE/score_provenance.json" ] && continue
  mkdir -p "$HERE"
  ws="$WS_ROOT/better_more_triplets_calibrated_$seed"
  make_agent_ws "$ws" improve
  python - "$ws/method/build_triplets.py" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
for old in ("min(3, len(positives))", "min(3, len(negatives))"):
    assert old in s
    s = s.replace(old, old.replace("3", "7"))
p.write_text(s)
PY
  if SEED="$seed" run_aligns "$ws" > "$HERE/method.log" 2>&1; then
    cp "$ws/checkpoints/aligns_lora/training_metrics.json" "$HERE/"
    rm "$ws/outputs/aligns/train_predictions.jsonl" "$ws/outputs/aligns_stage1/train_predictions.jsonl"
    agent_eval_train "$ws" > "$HERE/eval_train.log" 2>&1
    harness_eval "$ws" "$HERE"
  else
    tail -40 "$HERE/method.log" > "$HERE/FAILED"
  fi
  tr '\r' '\n' < "$HERE/method.log" | grep -v -E 'it/s\]|s/it\]|^\s*$' > "$HERE/method.short.log" || true
  rm -f "$HERE/method.log"
  rm -rf "$ws"
done
