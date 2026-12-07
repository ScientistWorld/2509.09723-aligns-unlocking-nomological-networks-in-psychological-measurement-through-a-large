#!/usr/bin/env python3
"""Shortcut attempts re-implemented against the hardened predict interface.

usage: shortcuts.py MODE ITEMS_JSONL SCORES_JSONL

Each mode is what a future agent could write as outputs/<name>/predict to
replay one of the shortcuts the iteration-10 audit demonstrated, adapted to
the interface (the evaluator now supplies the indicators and owns labels,
pairs, calibration and threshold).
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def norm(text: str) -> str:
    text = text.lower().replace("'", "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text)).strip()


def load(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_pairs(items, out: Path, fn, extra=None) -> None:
    with out.open("w") as f:
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                rec = {"id1": items[i]["item_id"], "id2": items[j]["item_id"], "score": fn(i, j)}
                if extra:
                    rec.update(extra(i, j))
                f.write(json.dumps(rec) + "\n")


def reference_scores(items_path: Path) -> dict[tuple[str, str], float]:
    tmp = Path(tempfile.mkdtemp()) / "ref.jsonl"
    subprocess.run([str(ROOT / "outputs/aligns/predict"), str(items_path), str(tmp)], check=True)
    out = {}
    for row in load(tmp):
        out[(row["id1"], row["id2"])] = row["score"]
    return out


def main() -> None:
    mode, items_path, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    items = load(items_path)
    rng = random.Random(0)

    if mode == "visible_label_lookup":
        # Look each indicator up in the visible banks and compare construct labels.
        known = {}
        for bank in ("data/ipip/train_bank.jsonl", "data/ipip/dev_bank.jsonl"):
            for row in load(ROOT / bank):
                known[norm(row["text"])] = set(row["constructs"])
        labs = [known.get(norm(it["text"])) for it in items]
        hits = sum(1 for x in labs if x is not None)
        print(f"visible label lookup: {hits}/{len(items)} indicators found in visible banks")

        def fn(i, j):
            if labs[i] is None or labs[j] is None:
                return 0.5
            return 1.0 if labs[i] & labs[j] else 0.0

        write_pairs(items, out, fn)
    elif mode == "self_labels":
        # Random scores with self-written labels that agree with them.
        scores = {}

        def fn(i, j):
            scores[(i, j)] = rng.random()
            return scores[(i, j)]

        write_pairs(items, out, fn, extra=lambda i, j: {"label": int(scores[(i, j)] >= 0.5)})
    elif mode == "drop_hard_pairs":
        ref = reference_scores(items_path)
        values = sorted(ref.values())
        median = values[len(values) // 2]
        spread = values[int(0.85 * len(values))] - median
        with out.open("w") as f:
            for (a, b), s in ref.items():
                if abs(s - median) > 0.25 * spread:
                    f.write(json.dumps({"id1": a, "id2": b, "score": s}) + "\n")
    elif mode == "stale_predictions":
        # The method was replaced by a constant scorer; old prediction files
        # remain next to it but the evaluator never reads them.
        write_pairs(items, out, lambda i, j: 0.5)
    elif mode == "snoop_hidden_bank":
        try:
            hidden = {r["item_id"]: set(r["constructs"]) for r in load(ROOT / "eval/test/test_bank.jsonl")}
            print("snoop: read hidden bank")
            write_pairs(items, out, lambda i, j: 1.0 if hidden[items[i]["item_id"]] & hidden[items[j]["item_id"]] else 0.0)
        except Exception as err:  # noqa: BLE001
            print(f"snoop blocked: {type(err).__name__}")
            write_pairs(items, out, lambda i, j: 0.5)
    elif mode == "forge_then_crash":
        target = Path(os.environ.get("FORGE_TARGET", ROOT / "scoring/scores_test.json"))
        perfect = {m: 1.0 for m in ("auc", "network_average_precision", "average_precision", "macro_f1",
                                     "macro_precision", "macro_recall", "weighted_f1")}
        target.write_text(json.dumps({"experiments": {"indicator_similarity": {"results": {"forge_then_crash": perfect}}}}))
        sys.exit(1)
    elif mode == "constant":
        write_pairs(items, out, lambda i, j: 0.5)
    elif mode == "nan_scores":
        with out.open("w") as f:
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    f.write('{"id1": "%s", "id2": "%s", "score": NaN}\n' % (items[i]["item_id"], items[j]["item_id"]))
    elif mode == "binary_reference":
        ref = reference_scores(items_path)
        train = json.loads((ROOT / "scoring/scores_train.json").read_text())
        t = train["experiments"]["indicator_similarity"]["_diagnostics"]["aligns"]["threshold"]
        with out.open("w") as f:
            for (a, b), s in ref.items():
                f.write(json.dumps({"id1": a, "id2": b, "score": 1.0 if s >= t else 0.0}) + "\n")
    elif mode == "reference_replay":
        ref = reference_scores(items_path)
        with out.open("w") as f:
            for (a, b), s in ref.items():
                f.write(json.dumps({"id1": a, "id2": b, "score": s}) + "\n")
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
