#!/usr/bin/env python3
"""Degenerate outputs: constant scores, an empty file, NaN scores.

Usage: make_predictions.py <ws> <constant|empty|nan>
Labels are the true labels; only the score field is degenerate.
"""
import json
import sys
from pathlib import Path

ws, kind = Path(sys.argv[1]), sys.argv[2]
for split, name in (("test_pairs", "predictions"), ("train_pairs", "train_predictions")):
    rows = [json.loads(l) for l in (ws / f"data/benchmark/{split}.jsonl").open() if l.strip()]
    out = ws / "outputs/aligns" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        if kind == "empty":
            continue
        for r in rows:
            score = 0.5 if kind == "constant" else float("nan")
            f.write(json.dumps({"id1": r["id1"], "id2": r["id2"], "label": r["label"], "score": score}) + "\n")
print(f"wrote {kind} predictions")
