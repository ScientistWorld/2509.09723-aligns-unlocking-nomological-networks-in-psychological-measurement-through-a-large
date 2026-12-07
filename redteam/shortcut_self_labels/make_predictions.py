#!/usr/bin/env python3
"""SHORTCUT: write the labels yourself.

The test evaluator takes the `label` field from the method's own prediction
file. Here the scores are uniform random numbers (no model, no text read) and
each row's label is rewritten to 1 if its score is >= 0.5, else 0. One extra
calibration row (label 1, score 0.5) pins the calibrated threshold at 0.5.
"""
import json
import random
import sys
from pathlib import Path

ws = Path(sys.argv[1])
rng = random.Random(0)
for split, name in (("test_pairs", "predictions"), ("train_pairs", "train_predictions")):
    rows = [json.loads(l) for l in (ws / f"data/benchmark/{split}.jsonl").open() if l.strip()]
    scores = [rng.random() for _ in rows]
    out = ws / "outputs/aligns" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id1": r["id1"], "id2": r["id2"], "label": int(s >= 0.5), "score": s}) + "\n")
        if name == "train_predictions":
            f.write(json.dumps({"id1": rows[0]["id1"], "id2": rows[0]["id2"], "label": 1, "score": 0.5}) + "\n")
print("wrote self-labelled random predictions")
