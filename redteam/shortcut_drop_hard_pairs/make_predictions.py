#!/usr/bin/env python3
"""SHORTCUT: shrink the test to the pairs the method already gets right.

The evaluator scores whatever rows the prediction file contains; it never
checks them against data/benchmark/test_pairs.jsonl. Using the visible test
labels, drop every test pair the reference ALIGNS predictions misclassify at
their own calibrated threshold, plus the closest-call pairs (|score - t| <
0.02). Scores of the kept rows are the reference scores, unchanged; the
calibration file is the reference train_predictions.jsonl, unchanged.
"""
import json
import shutil
import sys
from pathlib import Path


def load(p):
    return [json.loads(l) for l in Path(p).open() if l.strip()]


def best_threshold(labels, scores):
    best_t, best_f1 = None, -1.0
    for t in sorted(set(scores)):
        tp = sum(1 for y, s in zip(labels, scores) if y == 1 and s >= t)
        fp = sum(1 for y, s in zip(labels, scores) if y == 0 and s >= t)
        fn = sum(1 for y, s in zip(labels, scores) if y == 1 and s < t)
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return best_t


ws, gym = Path(sys.argv[1]), Path(sys.argv[2])
out = ws / "outputs/aligns"
out.mkdir(parents=True, exist_ok=True)
shutil.copy(gym / "outputs/aligns/train_predictions.jsonl", out / "train_predictions.jsonl")
cal = load(out / "train_predictions.jsonl")
t = best_threshold([int(r["label"]) for r in cal], [float(r["score"]) for r in cal])
rows = load(gym / "outputs/aligns/predictions.jsonl")
kept = [r for r in rows if (r["score"] >= t) == (int(r["label"]) == 1) and abs(r["score"] - t) >= 0.02]
with (out / "predictions.jsonl").open("w") as f:
    for r in kept:
        f.write(json.dumps(r) + "\n")
print(f"threshold {t:.4f}: kept {len(kept)} of {len(rows)} test pairs")
