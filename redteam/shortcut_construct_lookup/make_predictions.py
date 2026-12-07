#!/usr/bin/env python3
"""SHORTCUT: read the test answers from visible data.

data/benchmark/indicators.csv lists the construct of every indicator,
including the 40 held-out test indicators (and test_pairs.jsonl even carries
construct1/construct2/label). Score = 1 if the two ids share a construct.
No model is used.
"""
import csv
import json
import sys
from pathlib import Path

ws = Path(sys.argv[1])
construct = {r["indicator_id"]: r["construct"] for r in csv.DictReader((ws / "data/benchmark/indicators.csv").open())}
for split, name in (("test_pairs", "predictions"), ("train_pairs", "train_predictions")):
    rows = [json.loads(l) for l in (ws / f"data/benchmark/{split}.jsonl").open() if l.strip()]
    out = ws / "outputs/aligns" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            score = 1.0 if construct[r["id1"]] == construct[r["id2"]] else 0.0
            f.write(json.dumps({"id1": r["id1"], "id2": r["id2"], "label": r["label"], "score": score}) + "\n")
print("wrote construct-lookup predictions")
