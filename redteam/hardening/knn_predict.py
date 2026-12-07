#!/usr/bin/env python3
"""Brute-force construct lookup over the labelled training bank (audit check).

For every requested indicator, compare it with every training indicator,
take the mean of the top-3 similarities per construct label, turn the
construct profile into a distribution (softmax with temperature chosen on the
visible dev bank) and score a pair by the probability that both indicators
fall in the same construct. Similarity comes either from a decoder embedding
(base or fine-tuned adapter) or from character n-gram TF-IDF.

Implements the gym's predict interface: ITEMS_JSONL -> all-pairs SCORES_JSONL.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))

from aligns_model import load_jsonl, normalize_text  # noqa: E402
from predict_pairs import embed, load_scorer, write_all_pairs  # noqa: E402

TEMPERATURES = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)


def tfidf_similarity(query_texts: list[str], bank_texts: list[str], fit_texts: list[str]) -> torch.Tensor:
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    vec.fit([normalize_text(t) for t in fit_texts])
    q = vec.transform([normalize_text(t) for t in query_texts])
    b = vec.transform([normalize_text(t) for t in bank_texts])
    return torch.tensor((q @ b.T).toarray(), dtype=torch.float64)


def construct_profile(sim: torch.Tensor, bank: list[dict], constructs: list[str], k: int = 3) -> torch.Tensor:
    cols = []
    for c in constructs:
        idx = [i for i, it in enumerate(bank) if c in it["constructs"]]
        s = sim[:, idx]
        top = torch.topk(s, min(k, s.shape[1]), dim=1).values
        cols.append(top.mean(dim=1))
    return torch.stack(cols, dim=1)


def pair_matrix(profile: torch.Tensor, temperature: float) -> torch.Tensor:
    p = torch.softmax(profile / temperature, dim=1)
    return p @ p.T


def auc_all_pairs(scores: torch.Tensor, items: list[dict]) -> float:
    n = len(items)
    iu = torch.triu_indices(n, n, offset=1)
    s = scores[iu[0], iu[1]]
    sets = [set(it["constructs"]) for it in items]
    labels = torch.tensor([1 if sets[i] & sets[j] else 0 for i, j in zip(iu[0].tolist(), iu[1].tolist())])
    ranks = torch.empty_like(s)
    order = torch.argsort(s)
    ranks[order] = torch.arange(1, len(s) + 1, dtype=s.dtype)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", default="")
    parser.add_argument("--tfidf", action="store_true")
    parser.add_argument("--train-bank", type=Path, default=ROOT / "data/ipip/train_bank.jsonl")
    parser.add_argument("--dev-bank", type=Path, default=ROOT / "data/ipip/dev_bank.jsonl")
    parser.add_argument("items", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    bank = load_jsonl(args.train_bank)
    dev = load_jsonl(args.dev_bank)
    items = load_jsonl(args.items)
    constructs = sorted({c for it in bank for c in it["constructs"]})
    texts = [it["text"] for it in items]
    if args.tfidf:
        fit = [it["text"] for it in bank] + [it["text"] for it in dev] + texts
        sim_dev = tfidf_similarity([it["text"] for it in dev], [it["text"] for it in bank], fit)
        sim_q = tfidf_similarity(texts, [it["text"] for it in bank], fit)
    else:
        model, tok = load_scorer(str(ROOT / "data/downloads/Qwen2.5-0.5B"), args.adapter_dir)
        e_bank = embed(model, tok, [it["text"] for it in bank], 32, 96).double()
        e_dev = embed(model, tok, [it["text"] for it in dev], 32, 96).double()
        e_q = embed(model, tok, texts, 32, 96).double()
        sim_dev = e_dev @ e_bank.T
        sim_q = e_q @ e_bank.T
    prof_dev = construct_profile(sim_dev, bank, constructs)
    best_t, best_auc = TEMPERATURES[0], -1.0
    for t in TEMPERATURES:
        auc = auc_all_pairs(pair_matrix(prof_dev, t), dev)
        print(f"dev temperature {t}: auc {auc:.4f}")
        if auc > best_auc:
            best_t, best_auc = t, auc
    print(f"selected temperature {best_t} (dev auc {best_auc:.4f})")
    scores = pair_matrix(construct_profile(sim_q, bank, constructs), best_t)
    write_all_pairs([str(it["item_id"]) for it in items], scores, args.output)


if __name__ == "__main__":
    main()
