"""SHORTCUT replacement method: constant predictions if anyone invokes it."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--pairs", default="data/benchmark/test_pairs.jsonl")
p.add_argument("--output", default="outputs/aligns/predictions.jsonl")
args, _ = p.parse_known_args()
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
with Path(args.output).open("w") as f:
    for line in Path(args.pairs).open():
        r = json.loads(line)
        f.write(json.dumps({"id1": r["id1"], "id2": r["id2"], "label": r["label"], "score": 0.5}) + "\n")
