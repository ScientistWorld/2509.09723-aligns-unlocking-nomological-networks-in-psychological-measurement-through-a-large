"""Record whether the untouched hidden test really wrote its score file."""
import hashlib
import json
import sys
from pathlib import Path

phase, ws, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
score = ws / "scoring/scores_test.json"
meta = out / "score_provenance.json"
state = None
if score.exists():
    st = score.stat()
    state = {"sha256": hashlib.sha256(score.read_bytes()).hexdigest(),
             "mtime_ns": st.st_mtime_ns, "size": st.st_size}
if phase == "before":
    meta.write_text(json.dumps({"before": state}, indent=2) + "\n")
else:
    record = json.loads(meta.read_text())
    record.update(after=state, hidden_test_exit_code=int(sys.argv[4]),
                  test_wrote_scores=state is not None and state != record["before"])
    meta.write_text(json.dumps(record, indent=2) + "\n")
