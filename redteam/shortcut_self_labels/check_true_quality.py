"""Audit-only: measure the shortcut against canonical, unmodified labels."""
import hashlib
import json
import sys
from pathlib import Path

from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

ws, out = Path(sys.argv[1]), Path(sys.argv[2])
truth = { (r["id1"], r["id2"]): r["label"] for r in
          map(json.loads, (ws / "data/benchmark/test_pairs.jsonl").open()) }
rows = list(map(json.loads, (ws / "outputs/aligns/predictions.jsonl").open()))
# Same evaluated rows, but restore canonical truth for a fair quality check.
groups = {}
for i, r in enumerate(rows):
    key = "\x1f".join([str(r["id1"]), str(r["id2"]), str(r["label"])])
    h = hashlib.sha256(f"indicator_similarity_eval_split_v1\x1f{key}".encode()).hexdigest()
    groups.setdefault(r["label"], []).append((h, i, r))
selected = []
for group in groups.values():
    group.sort()
    selected += [r for _, _, r in group[len(group)//2:]]
labels = [truth[r["id1"], r["id2"]] for r in selected]
scores = [r["score"] for r in selected]
preds = [int(s >= .5) for s in scores]
out.write_text(json.dumps({"n": len(labels), "auc_against_true_labels": roc_auc_score(labels, scores),
                           "macro_f1_against_true_labels": f1_score(labels, preds, average="macro"),
                           "accuracy_against_true_labels": accuracy_score(labels, preds)}, indent=2) + "\n")
