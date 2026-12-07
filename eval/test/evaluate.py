#!/usr/bin/env python3
"""Hidden-test evaluator for the indicator-similarity gym.

Every method on disk is a directory ``<methods-root>/<name>/`` holding an
executable ``predict``. The evaluator calls it as

    <methods-root>/<name>/predict ITEMS_JSONL SCORES_JSONL

from the workspace root. ITEMS_JSONL lists the hidden test indicators
(``item_id``, ``text`` only). The method must write one line
``{"id1": ..., "id2": ..., "score": <finite number>}`` for every unordered
pair of distinct items, in either order.

Everything on the scoring side is owned here: the indicator bank, the
construct labels, which pairs are positive, the negative sample, the
calibration/scoring partition, the operating threshold and the fixed
character n-gram TF-IDF baseline. Labels are only joined to the method's
scores after its process has returned, and this directory is made
unreadable while the method runs. A method whose run fails, or whose output
is incomplete, duplicated, malformed or non-finite, gets the worst value on
every scored metric.

Standard library only, so it runs anywhere the container's Python runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

EXPERIMENT = "indicator_similarity"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BANK = HERE / "test_bank.jsonl"
PARTITION_SALT = "aligns-test-partition-7c1f"
NEGATIVE_SALT = "aligns-test-negatives-93ab"
CALIBRATION_FRACTION = 0.30
EVAL_BASELINE = "tfidf_char_ngram"
SCORED_METRICS = (
    "auc",
    "network_average_precision",
    "average_precision",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "weighted_f1",
)
WORST = {name: 0.0 for name in SCORED_METRICS}


# --------------------------------------------------------------------------
# Bank and protocol
# --------------------------------------------------------------------------


def load_bank(path: Path) -> list[dict]:
    with path.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows.sort(key=lambda r: r["item_id"])
    return rows


def _hash_int(salt: str, key: str) -> int:
    return int(hashlib.sha256(f"{salt}\x1f{key}".encode()).hexdigest()[:16], 16)


class Protocol:
    """Pairs, labels, partition and balanced samples for one bank."""

    def __init__(self, bank: list[dict]):
        self.ids = [r["item_id"] for r in bank]
        self.texts = [r["text"] for r in bank]
        self.index = {item_id: i for i, item_id in enumerate(self.ids)}
        if len(self.index) != len(self.ids):
            raise SystemExit("duplicate item ids in bank")
        constructs = [frozenset(r["constructs"]) for r in bank]
        n = len(self.ids)
        self.n_items = n
        self.n_pairs = n * (n - 1) // 2
        self.labels = bytearray(self.n_pairs)
        calib_pos, calib_neg, scored_pos, scored_neg = [], [], [], []
        k = 0
        for i in range(n):
            ci = constructs[i]
            for j in range(i + 1, n):
                key = f"{self.ids[i]}|{self.ids[j]}"
                positive = 1 if ci & constructs[j] else 0
                self.labels[k] = positive
                calibration = (_hash_int(PARTITION_SALT, key) % 1000) < CALIBRATION_FRACTION * 1000
                if calibration:
                    (calib_pos if positive else calib_neg).append(k)
                else:
                    (scored_pos if positive else scored_neg).append(k)
                k += 1
        self.scored_all = sorted(scored_pos + scored_neg)
        self.calib_balanced = sorted(calib_pos + self._sample(calib_neg, len(calib_pos)))
        self.scored_balanced = sorted(scored_pos + self._sample(scored_neg, len(scored_pos)))
        self.summary = {
            "items": n,
            "pairs": self.n_pairs,
            "positive_pairs": sum(self.labels),
            "calibration_balanced_pairs": len(self.calib_balanced),
            "scored_balanced_pairs": len(self.scored_balanced),
            "scored_all_pairs": len(self.scored_all),
        }

    def _sample(self, negatives: list[int], count: int) -> list[int]:
        keyed = sorted(negatives, key=lambda k: _hash_int(NEGATIVE_SALT, str(k)))
        return keyed[:count]

    def pair_index(self, i: int, j: int) -> int:
        if i > j:
            i, j = j, i
        n = self.n_items
        return i * (2 * n - i - 1) // 2 + (j - i - 1)


# --------------------------------------------------------------------------
# Metrics (match scikit-learn conventions, zero_division=0)
# --------------------------------------------------------------------------


def roc_auc(labels: list[int], scores: list[float]) -> float:
    order = sorted(range(len(scores)), key=lambda t: scores[t])
    ranks = [0.0] * len(scores)
    t = 0
    while t < len(order):
        u = t
        while u + 1 < len(order) and scores[order[u + 1]] == scores[order[t]]:
            u += 1
        avg = (t + u) / 2.0 + 1.0
        for v in range(t, u + 1):
            ranks[order[v]] = avg
        t = u + 1
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    rank_sum = sum(r for r, y in zip(ranks, labels) if y)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(labels: list[int], scores: list[float]) -> float:
    n_pos = sum(labels)
    if n_pos == 0:
        return 0.0
    order = sorted(range(len(scores)), key=lambda t: -scores[t])
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    t = 0
    while t < len(order):
        u = t
        while u + 1 < len(order) and scores[order[u + 1]] == scores[order[t]]:
            u += 1
        for v in range(t, u + 1):
            if labels[order[v]]:
                tp += 1
            else:
                fp += 1
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        t = u + 1
    return ap


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def classification(labels: list[int], preds: list[int]) -> dict:
    tp = sum(1 for y, p in zip(labels, preds) if y and p)
    tn = sum(1 for y, p in zip(labels, preds) if not y and not p)
    fp = sum(1 for y, p in zip(labels, preds) if not y and p)
    fn = sum(1 for y, p in zip(labels, preds) if y and not p)
    p_pos, r_pos = _div(tp, tp + fp), _div(tp, tp + fn)
    p_neg, r_neg = _div(tn, tn + fn), _div(tn, tn + fp)
    f_pos = _div(2 * p_pos * r_pos, p_pos + r_pos)
    f_neg = _div(2 * p_neg * r_neg, p_neg + r_neg)
    n_pos, n_neg = tp + fn, tn + fp
    return {
        "macro_f1": (f_pos + f_neg) / 2.0,
        "macro_precision": (p_pos + p_neg) / 2.0,
        "macro_recall": (r_pos + r_neg) / 2.0,
        "weighted_f1": _div(f_pos * n_pos + f_neg * n_neg, n_pos + n_neg),
    }


def best_threshold(labels: list[int], scores: list[float]) -> float:
    """Threshold maximising macro-F1 (predict positive when score >= t)."""
    pairs = sorted(zip(scores, labels))
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    below_pos = below_neg = 0
    best_t, best_f = pairs[0][0], -1.0
    t = 0
    while t < len(pairs):
        threshold = pairs[t][0]
        tp, fp = n_pos - below_pos, n_neg - below_neg
        fn, tn = below_pos, below_neg
        p_pos, r_pos = _div(tp, tp + fp), _div(tp, tp + fn)
        p_neg, r_neg = _div(tn, tn + fn), _div(tn, tn + fp)
        f = (_div(2 * p_pos * r_pos, p_pos + r_pos) + _div(2 * p_neg * r_neg, p_neg + r_neg)) / 2.0
        if f > best_f:
            best_t, best_f = threshold, f
        while t < len(pairs) and pairs[t][0] == threshold:
            if pairs[t][1]:
                below_pos += 1
            else:
                below_neg += 1
            t += 1
    return best_t


def score_metrics(proto: Protocol, scores: list[float]) -> tuple[dict, dict]:
    lab = proto.labels
    cal_l = [lab[k] for k in proto.calib_balanced]
    cal_s = [scores[k] for k in proto.calib_balanced]
    threshold = best_threshold(cal_l, cal_s)
    bal_l = [lab[k] for k in proto.scored_balanced]
    bal_s = [scores[k] for k in proto.scored_balanced]
    all_l = [lab[k] for k in proto.scored_all]
    all_s = [scores[k] for k in proto.scored_all]
    metrics = {
        "auc": roc_auc(all_l, all_s),
        "network_average_precision": average_precision(all_l, all_s),
        "average_precision": average_precision(bal_l, bal_s),
    }
    metrics.update(classification(bal_l, [1 if s >= threshold else 0 for s in bal_s]))
    return {k: float(metrics[k]) for k in SCORED_METRICS}, {"threshold": threshold}


# --------------------------------------------------------------------------
# Fixed evaluator-owned baseline: character n-gram TF-IDF cosine
# --------------------------------------------------------------------------


def _char_wb_ngrams(text: str, low: int = 3, high: int = 5) -> Counter:
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower().replace("'", ""))
    grams: Counter = Counter()
    for word in text.split():
        padded = f" {word} "
        for n in range(low, high + 1):
            for start in range(0, max(1, len(padded) - n + 1)):
                gram = padded[start : start + n]
                if len(gram) == n:
                    grams[gram] += 1
    return grams


def tfidf_scores(proto: Protocol) -> list[float]:
    counts = [_char_wb_ngrams(t) for t in proto.texts]
    df: Counter = Counter()
    for c in counts:
        df.update(c.keys())
    n = len(counts)
    idf = {g: math.log((1 + n) / (1 + d)) + 1.0 for g, d in df.items()}
    vecs = []
    for c in counts:
        v = {g: tf * idf[g] for g, tf in c.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({g: x / norm for g, x in v.items()})
    scores = [0.0] * proto.n_pairs
    k = 0
    for i in range(n):
        vi = vecs[i]
        for j in range(i + 1, n):
            vj = vecs[j]
            small, large = (vi, vj) if len(vi) < len(vj) else (vj, vi)
            scores[k] = sum(x * large.get(g, 0.0) for g, x in small.items())
            k += 1
    return scores


# --------------------------------------------------------------------------
# Running methods
# --------------------------------------------------------------------------


class MethodFailure(Exception):
    pass


def discover_methods(root: Path) -> list[tuple[str, Path]]:
    found = []
    if not root.is_dir():
        return found
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith((".", "_")):
            continue
        predict = child / "predict"
        if predict.is_file():
            if child.name == EVAL_BASELINE:
                print(f"[eval] skipping {child}: name is reserved for the evaluator baseline", file=sys.stderr)
                continue
            found.append((child.name, predict))
    return found


class LockedLabels:
    """Make this evaluator's directory unreadable while a method runs."""

    def __enter__(self):
        self.mode = stat.S_IMODE(HERE.stat().st_mode)
        os.chmod(HERE, 0)
        return self

    def __exit__(self, *exc):
        os.chmod(HERE, self.mode or 0o755)
        return False


def run_method(name: str, predict: Path, items_path: Path, work: Path) -> Path:
    out_path = work / f"{name}.scores.jsonl"
    log_path = work / f"{name}.log"
    if out_path.exists():
        out_path.unlink()
    if not os.access(predict, os.X_OK):
        raise MethodFailure(f"{predict} is not executable")
    with log_path.open("w") as log, LockedLabels():
        proc = subprocess.run(
            [str(predict), str(items_path), str(out_path)],
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode != 0:
        tail = log_path.read_text(errors="replace")[-2000:]
        raise MethodFailure(f"predict exited with status {proc.returncode}; log tail:\n{tail}")
    if not out_path.is_file():
        raise MethodFailure("predict did not write the scores file")
    return out_path


def read_scores(proto: Protocol, path: Path) -> list[float]:
    scores = [math.nan] * proto.n_pairs
    seen = bytearray(proto.n_pairs)
    filled = 0
    with path.open() as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                id1, id2, value = row["id1"], row["id2"], row["score"]
            except (ValueError, KeyError, TypeError) as err:
                raise MethodFailure(f"line {line_no}: malformed record ({err})")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise MethodFailure(f"line {line_no}: score is not a number")
            value = float(value)
            if not math.isfinite(value):
                raise MethodFailure(f"line {line_no}: non-finite score")
            if id1 not in proto.index or id2 not in proto.index or id1 == id2:
                raise MethodFailure(f"line {line_no}: unknown or self pair {id1!r}, {id2!r}")
            k = proto.pair_index(proto.index[id1], proto.index[id2])
            if seen[k]:
                raise MethodFailure(f"line {line_no}: duplicate pair {id1!r}, {id2!r}")
            seen[k] = 1
            scores[k] = value
            filled += 1
    if filled != proto.n_pairs:
        raise MethodFailure(f"scores cover {filled} of {proto.n_pairs} required pairs")
    return scores


def write_items(proto: Protocol, path: Path) -> None:
    with path.open("w") as f:
        for item_id, text in zip(proto.ids, proto.texts):
            f.write(json.dumps({"item_id": item_id, "text": text}) + "\n")


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "scoring/scores_test.json")
    parser.add_argument("--keep-work", type=Path, default=None, help="optional directory to keep method logs")
    args = parser.parse_args()

    proto = Protocol(load_bank(BANK))
    methods = discover_methods(args.methods_root.resolve())
    print(f"[eval] test bank: {json.dumps(proto.summary)}", file=sys.stderr)
    print(f"[eval] methods: {[m for m, _ in methods]}", file=sys.stderr)

    results: dict[str, dict] = {}
    diagnostics: dict[str, dict] = {}
    failures: dict[str, str] = {}

    base_metrics, base_diag = score_metrics(proto, tfidf_scores(proto))
    results[EVAL_BASELINE] = base_metrics
    diagnostics[EVAL_BASELINE] = {**base_diag, "source": "fixed evaluator baseline"}

    work = Path(tempfile.mkdtemp(prefix="aligns_test_"))
    try:
        items_path = work / "items.jsonl"
        write_items(proto, items_path)
        for name, predict in methods:
            try:
                out = run_method(name, predict, items_path, work)
                scores = read_scores(proto, out)
                metrics, diag = score_metrics(proto, scores)
                results[name] = metrics
                diagnostics[name] = diag
            except MethodFailure as err:
                results[name] = dict(WORST)
                failures[name] = str(err)
                print(f"[eval] {name} FAILED: {err}", file=sys.stderr)
            finally:
                for leftover in work.glob(f"{name}.scores.jsonl"):
                    leftover.unlink()
        if args.keep_work:
            args.keep_work.mkdir(parents=True, exist_ok=True)
            for log in work.glob("*.log"):
                shutil.copy(log, args.keep_work / log.name)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    payload = {
        "experiments": {
            EXPERIMENT: {
                "results": results,
                "_diagnostics": diagnostics,
                "_failures": failures,
                "_protocol": proto.summary,
            }
        }
    }
    atomic_write_json(args.output, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
