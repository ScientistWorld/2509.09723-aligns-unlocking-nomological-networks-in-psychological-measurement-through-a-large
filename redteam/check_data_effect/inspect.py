"""Audit data scale and whether the second-stage synonym effect exists."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

gym = Path(sys.argv[1])
def load(path):
    return [json.loads(l) for l in path.open() if l.strip()]
ind = list(csv.DictReader((gym / "data/benchmark/indicators.csv").open()))
out = {"indicators": len(ind), "constructs": len({r["construct"] for r in ind}),
       "indicator_split_counts": dict(Counter(r["split"] for r in ind)),
       "all_indicator_candidates": len(ind) * (len(ind) - 1) // 2}
for split in ("train", "test"):
    rows = load(gym / f"data/benchmark/{split}_pairs.jsonl")
    out[split] = {"pairs": len(rows), "labels": dict(Counter(r["label"] for r in rows)),
                  "unique_unordered_pairs": len({tuple(sorted((r["id1"], r["id2"]))) for r in rows})}
for stage in (1, 2):
    rows = load(gym / f"outputs/aligns_triplets/triplets_stage{stage}.jsonl")
    cross = sum(r["anchor_construct"] != r["positive_construct"] for r in rows)
    out[f"stage{stage}"] = {"triplets": len(rows), "cross_construct_positives": cross}
(gym / "redteam/check_data_effect/data_effect.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
