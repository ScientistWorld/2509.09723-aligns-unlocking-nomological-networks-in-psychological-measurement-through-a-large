#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


SLICE_NAME = "test"
SPLIT_SEED = "indicator_similarity_eval_split_v1"
EXPERIMENT_NAME = "indicator_similarity"


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def row_key(row: dict, index: int) -> str:
    if "id1" not in row or "id2" not in row:
        return f"row_{index}"
    id1 = str(row["id1"])
    id2 = str(row["id2"])
    label = str(row.get("label", ""))
    return "\x1f".join([id1, id2, label])


def stable_rank(row: dict, index: int) -> str:
    key = f"{SPLIT_SEED}\x1f{row_key(row, index)}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def select_slice(rows: list[dict]) -> list[dict]:
    grouped: dict[int, list[tuple[str, int, dict]]] = {}
    for index, row in enumerate(rows):
        label = int(row["label"])
        grouped.setdefault(label, []).append((stable_rank(row, index), index, row))

    selected: list[tuple[int, dict]] = []
    for label_rows in grouped.values():
        ordered = sorted(label_rows, key=lambda item: (item[0], item[1]))
        cutoff = len(ordered) // 2
        selected.extend((index, row) for _, index, row in ordered[cutoff:])

    return [row for _, row in sorted(selected, key=lambda item: item[0])]


def best_threshold(labels: list[int], scores: list[float]) -> tuple[float, float]:
    candidates = sorted(set(scores))
    if not candidates:
        raise ValueError("cannot select a threshold from an empty calibration set")

    best_t, best_f1 = candidates[0], -1.0
    for threshold in candidates:
        preds = [1 if score >= threshold else 0 for score in scores]
        score = f1_score(labels, preds, zero_division=0)
        if score > best_f1:
            best_t, best_f1 = threshold, score
    return best_t, best_f1


def parse_prediction_spec(spec: str) -> tuple[str, Path, Path | None]:
    name, paths = spec.split("=", 1)
    if "," in paths:
        eval_path, calibration_path = paths.split(",", 1)
        return name, Path(eval_path), Path(calibration_path)
    return name, Path(paths), None


def train_method_names(path: Path) -> set[str] | None:
    if not path.exists():
        return None
    with path.open() as f:
        payload = json.load(f)
    return set(payload["experiments"][EXPERIMENT_NAME]["results"].keys())


def score_file(path: Path, calibration_path: Path | None = None) -> dict:
    rows = select_slice(load_jsonl(path))
    if not rows:
        raise ValueError(f"{SLICE_NAME} slice is empty for {path}")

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
    parser.add_argument("--predictions", action="append", required=True, help="method_name=path[,calibration_path]")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    results = {}
    for spec in args.predictions:
        name, path, calibration_path = parse_prediction_spec(spec)
        results[name] = score_file(path, calibration_path)

    expected_names = train_method_names(Path(args.train_scores))
    if expected_names is not None:
        actual_names = set(results)
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        if missing or extra:
            raise SystemExit(
                "test method set must match scoring/scores_train.json; "
                f"missing={missing}, extra={extra}"
            )

    payload = {"experiments": {EXPERIMENT_NAME: {"results": results}}}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
