#!/usr/bin/env python3
"""Build a compact psychometric-indicator benchmark for ALIGNS reproduction.

The paper's raw OSF data was not released with the preprint. This script creates
validated-style indicator groups covering overlapping psychological constructs.
It is a resource-scale substitution only: the method still trains on labeled
indicator triplets and is evaluated on held-out same-construct classification.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path


RAW_GROUPS = {
    "anxiety": [
        "I felt nervous even when nothing dangerous was happening.",
        "I worried that something bad might happen.",
        "My thoughts raced and I could not relax.",
        "I felt tense in ordinary situations.",
        "I had trouble controlling my worry.",
        "I felt frightened for reasons I could not explain.",
        "I avoided activities because I might become anxious.",
        "My heart pounded when I felt nervous.",
        "I found it hard to focus on anything other than my anxiety.",
        "I worried about embarrassing myself in front of other people.",
        "I felt uneasy when plans were uncertain.",
        "I became alarmed when I noticed anxious feelings.",
    ],
    "depression": [
        "I felt that my life was empty.",
        "I had nothing to look forward to.",
        "I felt sad for much of the day.",
        "I felt hopeless about the future.",
        "I felt that I was not as good as other people.",
        "I lost interest in things I usually enjoy.",
        "I had trouble making decisions.",
        "I felt worthless.",
        "I felt upset for no reason.",
        "I found that things in my life were overwhelming.",
        "I felt emotionally exhausted.",
        "I felt that nothing could cheer me up.",
    ],
    "stress": [
        "I felt unable to handle all the demands placed on me.",
        "I had too many things to do at once.",
        "I felt pressured by responsibilities.",
        "I could not keep up with my daily tasks.",
        "I felt overloaded by problems.",
        "I felt there was not enough time to get everything done.",
        "I became irritated when demands kept increasing.",
        "I felt stretched beyond my limits.",
        "I felt my workload was unmanageable.",
        "I struggled to recover after a demanding day.",
        "I felt tense because of competing obligations.",
        "I felt drained by constant pressure.",
    ],
    "self_efficacy": [
        "I can solve difficult problems if I try hard enough.",
        "I am confident that I can handle unexpected events.",
        "I can find a way to get what I need.",
        "I can remain calm because I trust my coping abilities.",
        "I can meet important goals through my own effort.",
        "I can learn the skills needed for a difficult task.",
        "I can recover when something goes wrong.",
        "I can manage setbacks without giving up.",
        "I can make effective plans for challenging situations.",
        "I can influence important outcomes in my life.",
        "I can complete demanding work when I persist.",
        "I can adapt when a task becomes more difficult.",
    ],
    "social_support": [
        "There is someone I can talk to about my problems.",
        "My friends make me feel cared for.",
        "I can count on my family when I need help.",
        "People close to me listen when I am upset.",
        "I have someone who understands how I feel.",
        "I receive practical help from people around me.",
        "Someone would check on me if I were struggling.",
        "I feel supported by the people in my life.",
        "I have someone to share good news with.",
        "People I trust are available when I need advice.",
        "I feel included by people who matter to me.",
        "I can ask others for help without feeling like a burden.",
    ],
    "loneliness": [
        "I felt left out by other people.",
        "I lacked companionship.",
        "I felt isolated from those around me.",
        "I wanted more close relationships.",
        "I felt that no one really knew me.",
        "I had nobody to turn to.",
        "I felt disconnected even when people were nearby.",
        "I spent too much time alone.",
        "I felt excluded from social activities.",
        "I wished I had someone to confide in.",
        "I felt unseen by people in my community.",
        "I felt alone with my problems.",
    ],
    "sleep_quality": [
        "I slept well through the night.",
        "I woke up feeling rested.",
        "I had trouble falling asleep.",
        "I woke up many times during the night.",
        "My sleep felt refreshing.",
        "I had difficulty staying asleep.",
        "I felt sleepy during the day because of poor sleep.",
        "I got enough sleep to function well.",
        "I tossed and turned at night.",
        "My sleep was interrupted by worries.",
        "I had trouble waking up in the morning.",
        "I felt fatigued after a night of poor sleep.",
    ],
    "anger": [
        "I became angry more quickly than usual.",
        "I felt irritated by small problems.",
        "I wanted to shout when people frustrated me.",
        "I had trouble controlling my temper.",
        "I felt resentful toward others.",
        "I reacted strongly when I felt criticized.",
        "I stayed upset after an argument.",
        "I felt like breaking something when angry.",
        "I was impatient with people around me.",
        "I felt provoked by minor inconveniences.",
        "I snapped at people who did not deserve it.",
        "I had angry thoughts that were hard to let go.",
    ],
    "attention_persistence": [
        "My child stayed focused on a task until it was finished.",
        "My child kept trying even when an activity was hard.",
        "My child paid attention during quiet activities.",
        "My child returned to a task after being interrupted.",
        "My child worked carefully on puzzles or schoolwork.",
        "My child gave up quickly when something was difficult.",
        "My child could concentrate without frequent reminders.",
        "My child finished chores before starting something else.",
        "My child stayed with an activity for a long time.",
        "My child persisted when learning a new skill.",
        "My child was easily distracted from instructions.",
        "My child followed through on multi-step tasks.",
    ],
    "child_activity_level": [
        "My child was constantly on the move.",
        "My child preferred active games to quiet play.",
        "My child ran or climbed whenever possible.",
        "My child had trouble sitting still.",
        "My child moved quickly from one activity to another.",
        "My child seemed full of physical energy.",
        "My child fidgeted during calm activities.",
        "My child enjoyed vigorous outdoor play.",
        "My child needed frequent chances to move around.",
        "My child was restless during meals.",
        "My child talked and moved at a fast pace.",
        "My child became uncomfortable when asked to stay still.",
    ],
}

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


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def cosine(a: list[float], b: list[float]) -> float:
    numerator = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    return numerator / (norm_a * norm_b)


def construct_neighbors(model_dir: Path, threshold: float) -> dict[str, list[str]]:
    """Replicate the paper's stage-2 construct-name sentence-similarity step."""

    if not model_dir.exists():
        raise FileNotFoundError(
            f"stage-2 sentence-transformer model not found at {model_dir}; "
            "run scripts/download.sh before building the benchmark"
        )
    from sentence_transformers import SentenceTransformer

    constructs = sorted(RAW_GROUPS)
    model = SentenceTransformer(str(model_dir))
    encoded = model.encode(
        [CONSTRUCT_NAMES[name] for name in constructs],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = {name: vector.tolist() for name, vector in zip(constructs, encoded)}
    neighbors: dict[str, list[str]] = {}
    for construct in constructs:
        close = [
            other
            for other in constructs
            if construct == other or cosine(vectors[construct], vectors[other]) >= threshold
        ]
        neighbors[construct] = close
    return neighbors


def write_indicators(path: Path, stage2_model_dir: Path, stage2_threshold: float) -> list[dict]:
    related_constructs = construct_neighbors(stage2_model_dir, stage2_threshold)
    rows = []
    for construct, items in RAW_GROUPS.items():
        for idx, item in enumerate(items):
            rows.append(
                {
                    "indicator_id": f"{construct}_{idx:02d}",
                    "construct": construct,
                    "related_groups": related_constructs[construct],
                    "text": normalize(item),
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["indicator_id", "construct", "related_groups", "text"])
        writer.writeheader()
        writer.writerows(
            {
                **row,
                "related_groups": ";".join(row["related_groups"]),
            }
            for row in rows
        )
    return rows


def split_indicators(rows: list[dict], seed: int, test_per_construct: int = 4) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    by_construct = defaultdict(list)
    for row in rows:
        by_construct[row["construct"]].append(row)

    train_rows, test_rows = [], []
    for group in by_construct.values():
        group = list(group)
        rng.shuffle(group)
        test_rows.extend(group[:test_per_construct])
        train_rows.extend(group[test_per_construct:])
    return train_rows, test_rows


def make_pairs(rows: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_construct = defaultdict(list)
    for row in rows:
        by_construct[row["construct"]].append(row)

    positives = []
    for construct, group in by_construct.items():
        pairs = list(combinations(group, 2))
        rng.shuffle(pairs)
        for a, b in pairs:
            positives.append((a, b, 1))

    negatives = []
    all_rows = list(rows)
    positive_count = len(positives)
    while len(negatives) < positive_count:
        a, b = rng.sample(all_rows, 2)
        if a["construct"] != b["construct"]:
            negatives.append((a, b, 0))

    pairs = positives + negatives
    rng.shuffle(pairs)

    return [
        {
            "id1": a["indicator_id"],
            "id2": b["indicator_id"],
            "text1": a["text"],
            "text2": b["text"],
            "construct1": a["construct"],
            "construct2": b["construct"],
            "label": label,
        }
        for a, b, label in pairs
    ]


def make_triplets(rows: list[dict], seed: int, stage: int) -> list[dict]:
    rng = random.Random(seed + stage)
    triplets = []
    for anchor in rows:
        if stage == 1:
            positives = [r for r in rows if r["construct"] == anchor["construct"] and r["indicator_id"] != anchor["indicator_id"]]
            negatives = [r for r in rows if r["construct"] != anchor["construct"]]
        else:
            anchor_groups = set(anchor["related_groups"])
            positives = [
                r
                for r in rows
                if r["indicator_id"] != anchor["indicator_id"]
                and (set(r["related_groups"]) & anchor_groups)
            ]
            negatives = [r for r in rows if not (set(r["related_groups"]) & anchor_groups)]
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
    parser.add_argument("--out-dir", type=Path, default=Path("data/benchmark"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage2-model-dir", type=Path, default=Path("data/downloads/all-MiniLM-L6-v2"))
    parser.add_argument("--stage2-threshold", type=float, default=0.75)
    args = parser.parse_args()

    rows = write_indicators(args.out_dir / "indicators.csv", args.stage2_model_dir, args.stage2_threshold)
    train_rows, test_rows = split_indicators(rows, args.seed)
    train_pairs = make_pairs(train_rows, args.seed)
    test_pairs = make_pairs(test_rows, args.seed + 1000)
    write_jsonl(args.out_dir / "train_pairs.jsonl", train_pairs)
    write_jsonl(args.out_dir / "test_pairs.jsonl", test_pairs)
    write_jsonl(args.out_dir / "triplets_stage1.jsonl", make_triplets(train_rows, args.seed, 1))
    write_jsonl(args.out_dir / "triplets_stage2.jsonl", make_triplets(train_rows, args.seed, 2))
    print(
        f"wrote {len(rows)} indicators, {len(train_rows)} train indicators, "
        f"{len(test_rows)} test indicators, {len(train_pairs)} train pairs, {len(test_pairs)} test pairs"
    )


if __name__ == "__main__":
    main()
