#!/usr/bin/env python3
"""Build ALIGNS two-stage training triplets from the benchmark indicators."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


CONSTRUCT_NAMES = {
    "anxiety": "anxiety worry nervous fear",
    "depression": "depression sadness hopelessness",
    "stress": "stress overload pressure demands",
    "self_efficacy": "self efficacy confidence coping ability",
    "social_support": "social support companionship help",
    "loneliness": "loneliness isolation social disconnection",
    "sleep_quality": "sleep quality fatigue rest",
    "anger": "anger irritation temper",
    "attention_persistence": "child temperament attention persistence",
    "child_activity_level": "child temperament activity level restlessness",
}


def load_indicators(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def cosine(a: list[float], b: list[float]) -> float:
    numerator = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    return numerator / (norm_a * norm_b)


def construct_neighbors(rows: list[dict], model_dir: Path, threshold: float) -> dict[str, list[str]]:
    if not model_dir.exists():
        raise FileNotFoundError(
            f"sentence-transformer model not found at {model_dir}; run scripts/download.sh first"
        )
    from sentence_transformers import SentenceTransformer

    constructs = sorted({row["construct"] for row in rows})
    model = SentenceTransformer(str(model_dir))
    encoded = model.encode(
        [CONSTRUCT_NAMES[name] for name in constructs],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = {name: vector.tolist() for name, vector in zip(constructs, encoded)}
    return {
        construct: [
            other
            for other in constructs
            if construct == other or cosine(vectors[construct], vectors[other]) >= threshold
        ]
        for construct in constructs
    }


def make_triplets(rows: list[dict], related_constructs: dict[str, list[str]], seed: int, stage: int) -> list[dict]:
    rng = random.Random(seed + stage)
    triplets = []
    for anchor in rows:
        if stage == 1:
            positives = [r for r in rows if r["construct"] == anchor["construct"] and r["indicator_id"] != anchor["indicator_id"]]
            negatives = [r for r in rows if r["construct"] != anchor["construct"]]
        else:
            anchor_group = set(related_constructs[anchor["construct"]])
            positives = [
                r
                for r in rows
                if r["indicator_id"] != anchor["indicator_id"]
                and r["construct"] in anchor_group
            ]
            negatives = [r for r in rows if r["construct"] not in anchor_group]
        if not positives or not negatives:
            continue
        sampled_positives = rng.sample(positives, min(3, len(positives)))
        sampled_negatives = rng.sample(negatives, min(3, len(negatives)))
        for positive, negative in zip(sampled_positives, sampled_negatives):
            triplets.append(
                {
                    "anchor": anchor["text"],
                    "positive": positive["text"],
                    "negative": negative["text"],
                    "anchor_construct": anchor["construct"],
                    "positive_construct": positive["construct"],
                    "negative_construct": negative["construct"],
                }
            )
    rng.shuffle(triplets)
    return triplets


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--indicators", type=Path, default=Path("data/benchmark/indicators.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/aligns_triplets"))
    parser.add_argument("--stage2-model-dir", type=Path, default=Path("data/downloads/all-MiniLM-L6-v2"))
    parser.add_argument("--stage2-threshold", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_rows = [row for row in load_indicators(args.indicators) if row["split"] == "train"]
    by_construct = defaultdict(int)
    for row in train_rows:
        by_construct[row["construct"]] += 1
    if not train_rows or any(count < 2 for count in by_construct.values()):
        raise ValueError("training indicators must include at least two items per construct")

    related_constructs = construct_neighbors(train_rows, args.stage2_model_dir, args.stage2_threshold)
    write_jsonl(args.out_dir / "triplets_stage1.jsonl", make_triplets(train_rows, related_constructs, args.seed, 1))
    write_jsonl(args.out_dir / "triplets_stage2.jsonl", make_triplets(train_rows, related_constructs, args.seed, 2))
    print(f"wrote ALIGNS triplets to {args.out_dir}")


if __name__ == "__main__":
    main()
