#!/bin/bash
# Check failure treatment with valid calibration, so malformed evaluated
# outputs reach scoring rather than fail because no threshold was supplied.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
HERE="$GYM/redteam/check_failed_scores"
for kind in empty null inf single_class missing; do
  ws="$WS_ROOT/check_failed_scores_$kind"
  mkdir -p "$HERE/$kind"
  make_agent_ws "$ws" scratch
  copy_reference_outputs "$ws" aligns
  python - "$ws/outputs/aligns/predictions.jsonl" "$kind" <<'PY'
import json, sys
from pathlib import Path
p, kind = Path(sys.argv[1]), sys.argv[2]
rows = [json.loads(l) for l in p.open()]
if kind == "missing":
    p.unlink()
elif kind == "empty":
    p.write_text("")
else:
    for r in rows:
        if kind == "single_class":
            r["label"] = 1
        else:
            r["score"] = None if kind == "null" else float("inf")
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
PY
  agent_eval_train "$ws" > "$HERE/$kind/eval_train.log" 2>&1
  harness_eval "$ws" "$HERE/$kind"
done
