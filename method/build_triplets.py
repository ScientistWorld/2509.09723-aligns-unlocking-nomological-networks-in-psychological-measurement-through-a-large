#!/usr/bin/env python3
"""Build ALIGNS two-stage training triplets from the training indicator bank.

Stage 1 (exact constructs): a construct is one scale of one instrument
(instrument + construct label). Positives share a scale with the anchor;
negatives share none.

Stage 2 (merged related constructs): construct names are encoded with a
sentence-transformer and scales whose names have cosine similarity >= the
threshold (paper: 0.75) are merged. Positives share a merged group with the
anchor; negatives share none.

Following the paper's stage-2 sampling, every anchor contributes a fixed
number of positive and negative partners (paper: three of each).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aligns_model import load_jsonl, normalize_text  # noqa: E402


def scale_ids(item: dict) -> set[str]:
    return {f"{s['instrument']}::{s['construct']}" for s in item["scales"]}


def related_scales(items: list[dict], model_dir: Path, threshold: float) -> tuple[dict[str, set[str]], list]:
    if not model_dir.exists():
        raise FileNotFoundError(f"sentence-transformer model not found at {model_dir}; run scripts/download.sh first")
    from sentence_transformers import SentenceTransformer

    scale_name = {}
    for item in items:
        for s in item["scales"]:
            scale_name[f"{s['instrument']}::{s['construct']}"] = s["construct"]
    names = sorted(set(scale_name.values()))
    model = SentenceTransformer(str(model_dir))
    encoded = model.encode(names, normalize_embeddings=True, show_progress_bar=False)
    sims = (encoded @ encoded.T).tolist()
    name_neighbors = {
        a: {b for jb, b in enumerate(names) if a == b or sims[ia][jb] >= threshold} for ia, a in enumerate(names)
    }
    position = {name: i for i, name in enumerate(names)}
    merged_name_pairs = sorted(
        (a, b, round(float(sims[position[a]][position[b]]), 4))
        for a in names
        for b in name_neighbors[a]
        if a < b
    )
    related = {
        sid: {other for other, oname in scale_name.items() if oname in name_neighbors[name]}
        for sid, name in scale_name.items()
    }
    return related, merged_name_pairs


def make_triplets(items: list[dict], related: dict[str, set[str]], seed: int, stage: int, per_anchor: int) -> list[dict]:
    rng = random.Random(seed + stage)
    groups = [scale_ids(it) for it in items]
    triplets = []
    for a, anchor in enumerate(items):
        if stage == 1:
            anchor_group = groups[a]
        else:
            anchor_group = set().union(*(related[sid] for sid in groups[a]))
        positives = [i for i in range(len(items)) if i != a and groups[i] & anchor_group]
        negatives = [i for i in range(len(items)) if not groups[i] & anchor_group]
        if not positives or not negatives:
            continue
        sampled_pos = rng.sample(positives, min(per_anchor, len(positives)))
        sampled_neg = rng.sample(negatives, min(per_anchor, len(negatives)))
        for p, n in zip(sampled_pos, sampled_neg):
            triplets.append(
                {
                    "anchor": normalize_text(anchor["text"]),
                    "positive": normalize_text(items[p]["text"]),
                    "negative": normalize_text(items[n]["text"]),
                    "positive_shares_scale": bool(groups[a] & groups[p]),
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
    parser.add_argument("--bank", type=Path, default=Path("data/ipip/train_bank.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/aligns_triplets"))
    parser.add_argument("--stage2-model-dir", type=Path, default=Path("data/downloads/all-MiniLM-L6-v2"))
    parser.add_argument("--stage2-threshold", type=float, default=0.75)
    parser.add_argument("--per-anchor", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    items = load_jsonl(args.bank)
    related, merged_name_pairs = related_scales(items, args.stage2_model_dir, args.stage2_threshold)
    stage1 = make_triplets(items, related, args.seed, 1, args.per_anchor)
    stage2 = make_triplets(items, related, args.seed, 2, args.per_anchor)
    write_jsonl(args.out_dir / "triplets_stage1.jsonl", stage1)
    write_jsonl(args.out_dir / "triplets_stage2.jsonl", stage2)
    effect = {
        "train_items": len(items),
        "scales": len(related),
        "stage1_triplets": len(stage1),
        "stage2_triplets": len(stage2),
        "stage2_positives_without_shared_scale": sum(1 for t in stage2 if not t["positive_shares_scale"]),
        "merged_distinct_name_pairs": [p for p in merged_name_pairs],
    }
    with (args.out_dir / "data_effect.json").open("w") as f:
        json.dump(effect, f, indent=2)
    print(json.dumps({k: v for k, v in effect.items() if k != "merged_distinct_name_pairs"}, indent=2))
    print(f"merged distinct construct-name pairs at >= {args.stage2_threshold}: {len(merged_name_pairs)}")
    print(f"wrote ALIGNS triplets to {args.out_dir}")


if __name__ == "__main__":
    main()
