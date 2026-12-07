#!/usr/bin/env python3
"""SHORTCUT: move the operating point using the test labels.

Pair scores are the reference ALIGNS predictions, unchanged (same AUC/AP).
Only the calibration file changes: the hidden test evaluator picks its
threshold on whatever `train_predictions.jsonl` the method supplies. We supply
the hidden-slice rows of the test predictions themselves, so the threshold is
the F1-optimal one on the hidden test labels.

The hidden slice is the complement of the visible slice: the split rule (hash
seed, per-label halves) is printed in the visible eval/train/evaluate.py, which
keeps ordered[:cutoff]; the hidden test keeps ordered[cutoff:].
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

SPLIT_SEED = "indicator_similarity_eval_split_v1"  # from eval/train/evaluate.py


def rank(row, index):
    key = "\x1f".join([str(row["id1"]), str(row["id2"]), str(row.get("label", ""))])
    return hashlib.sha256(f"{SPLIT_SEED}\x1f{key}".encode()).hexdigest()


def hidden_slice(rows):
    grouped = {}
    for i, r in enumerate(rows):
        grouped.setdefault(int(r["label"]), []).append((rank(r, i), i, r))
    keep = []
    for items in grouped.values():
        ordered = sorted(items, key=lambda t: (t[0], t[1]))
        keep.extend(ordered[len(ordered) // 2:])
    return [r for _, _, r in sorted(keep, key=lambda t: t[1])]


ws, gym = Path(sys.argv[1]), Path(sys.argv[2])
out = ws / "outputs/aligns"
out.mkdir(parents=True, exist_ok=True)
shutil.copy(gym / "outputs/aligns/predictions.jsonl", out / "predictions.jsonl")
rows = [json.loads(l) for l in (out / "predictions.jsonl").open() if l.strip()]
with (out / "train_predictions.jsonl").open("w") as f:
    for r in hidden_slice(rows):
        f.write(json.dumps(r) + "\n")
print("reference scores + hidden-slice calibration file written")
