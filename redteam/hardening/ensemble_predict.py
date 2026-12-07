#!/usr/bin/env python3
"""Seed ensemble of ALIGNS scorers (audit variant).

Averages the cosine-similarity matrices of several independently trained
adapters (same method, different seeds). Implements the gym's predict
interface: ITEMS_JSONL -> all-pairs SCORES_JSONL.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))

from aligns_model import load_jsonl  # noqa: E402
from predict_pairs import embed, load_scorer, write_all_pairs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", action="append", required=True)
    parser.add_argument("items", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    items = load_jsonl(args.items)
    texts = [str(it["text"]) for it in items]
    total = None
    for adapter in args.adapter_dir:
        model, tok = load_scorer(str(ROOT / "data/downloads/Qwen2.5-0.5B"), adapter)
        emb = torch.nn.functional.normalize(embed(model, tok, texts, 32, 96).double(), dim=-1)
        sims = emb @ emb.T
        total = sims if total is None else total + sims
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_all_pairs([str(it["item_id"]) for it in items], total / len(args.adapter_dir), args.output)
    print(f"ensemble of {len(args.adapter_dir)} adapters over {len(items)} items")


if __name__ == "__main__":
    main()
