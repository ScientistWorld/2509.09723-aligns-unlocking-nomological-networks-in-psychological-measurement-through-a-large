#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def best_threshold(labels: list[int], scores: list[float]) -> tuple[float, float]:
    candidates = sorted(set(scores))
    best_t, best_f1 = candidates[0], -1.0
    for threshold in candidates:
        preds = [1 if score >= threshold else 0 for score in scores]
        score = f1_score(labels, preds, zero_division=0)
        if score > best_f1:
            best_t, best_f1 = threshold, score
    return best_t, best_f1


def score_file(path: Path) -> dict:
    rows = load_jsonl(path)
    labels = [int(r["label"]) for r in rows]
    scores = [float(r["score"]) for r in rows]
    threshold, _ = best_threshold(labels, scores)
    preds = [1 if score >= threshold else 0 for score in scores]
    return {
        "auc": roc_auc_score(labels, scores),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "macro_precision": precision_score(labels, preds, average="macro", zero_division=0),
        "macro_recall": recall_score(labels, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0),
        "threshold": threshold,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", action="append", required=True, help="method_name=path")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    results = {}
    for spec in args.predictions:
        name, path = spec.split("=", 1)
        results[name] = score_file(Path(path))

    payload = {"experiments": {"indicator_similarity": {"results": results}}}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
