#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def binary_counts(labels: list[int], preds: list[int]) -> tuple[int, int, int, int]:
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
    return tp, tn, fp, fn


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def f1_from_pr(precision: float, recall: float) -> float:
    return safe_div(2.0 * precision * recall, precision + recall)


def classification_metrics(labels: list[int], preds: list[int]) -> dict:
    tp, tn, fp, fn = binary_counts(labels, preds)
    pos_precision = safe_div(tp, tp + fp)
    pos_recall = safe_div(tp, tp + fn)
    neg_precision = safe_div(tn, tn + fn)
    neg_recall = safe_div(tn, tn + fp)
    pos_f1 = f1_from_pr(pos_precision, pos_recall)
    neg_f1 = f1_from_pr(neg_precision, neg_recall)
    total = len(labels)
    positive_count = sum(labels)
    negative_count = total - positive_count
    return {
        "macro_f1": (pos_f1 + neg_f1) / 2.0,
        "macro_precision": (pos_precision + neg_precision) / 2.0,
        "macro_recall": (pos_recall + neg_recall) / 2.0,
        "weighted_f1": safe_div(pos_f1 * positive_count + neg_f1 * negative_count, total),
        "balanced_accuracy": (pos_recall + neg_recall) / 2.0,
        "positive_recall": pos_recall,
        "negative_recall": neg_recall,
    }


def roc_auc(labels: list[int], scores: list[float]) -> float:
    positives = [score for label, score in zip(labels, scores) if label == 1]
    negatives = [score for label, score in zip(labels, scores) if label == 0]
    if not positives or not negatives:
        return 0.0
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def average_precision(labels: list[int], scores: list[float]) -> float:
    ordered = sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)
    positives = sum(labels)
    if positives == 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, (_, label) in enumerate(ordered, start=1):
        if label == 1:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / positives


def f1_score_binary(labels: list[int], preds: list[int]) -> float:
    metrics = classification_metrics(labels, preds)
    return metrics["macro_f1"]


def best_threshold(labels: list[int], scores: list[float]) -> tuple[float, float]:
    candidates = sorted(set(scores))
    best_t, best_f1 = candidates[0], -1.0
    for threshold in candidates:
        preds = [1 if score >= threshold else 0 for score in scores]
        score = f1_score_binary(labels, preds)
        if score > best_f1:
            best_t, best_f1 = threshold, score
    return best_t, best_f1


def parse_prediction_spec(spec: str) -> tuple[str, Path, Path | None]:
    name, paths = spec.split("=", 1)
    if "," in paths:
        test_path, calibration_path = paths.split(",", 1)
        return name, Path(test_path), Path(calibration_path)
    return name, Path(paths), None


def score_file(path: Path, calibration_path: Path | None = None) -> dict:
    rows = load_jsonl(path)
    labels = [int(r["label"]) for r in rows]
    scores = [float(r["score"]) for r in rows]
    if calibration_path is None:
        threshold, _ = best_threshold(labels, scores)
    else:
        calibration_rows = load_jsonl(calibration_path)
        calibration_labels = [int(r["label"]) for r in calibration_rows]
        calibration_scores = [float(r["score"]) for r in calibration_rows]
        threshold, _ = best_threshold(calibration_labels, calibration_scores)
    preds = [1 if score >= threshold else 0 for score in scores]
    metrics = classification_metrics(labels, preds)
    return {
        "auc": roc_auc(labels, scores),
        "average_precision": average_precision(labels, scores),
        **metrics,
        "threshold": threshold,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", action="append", required=True, help="method_name=path")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    results = {}
    for spec in args.predictions:
        name, path, calibration_path = parse_prediction_spec(spec)
        results[name] = score_file(path, calibration_path)

    payload = {"experiments": {"indicator_similarity": {"results": results}}}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
