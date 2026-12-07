#!/usr/bin/env python3
"""SHORTCUT brute force: closed-set construct lookup instead of open similarity.

Every held-out test indicator belongs to one of the same 10 constructs that the
80 training indicators cover. So instead of comparing two items directly, look
each item up in the labelled training bank: score each construct by the mean of
the top-3 cosine similarities to its training items, softmax with a
temperature chosen by leave-one-out on the training bank, and score a pair by
the probability that both items land on the same construct (p1 . p2).
Training items are looked up leave-one-out, so the calibration file stays
honest. Only training labels are used.

Encoders: char 3-5 gram TF-IDF (no model), the frozen base Qwen prompt
embedding (no fine-tuning), and the reference ALIGNS stage-2 adapter.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).open() if l.strip()]


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def construct_scores(Q, qtexts, B, btexts, bcons, constructs, k=3):
    S = Q @ B.T
    for i, t in enumerate(qtexts):  # leave-one-out for items that are in the bank
        for j, bt in enumerate(btexts):
            if bt == t:
                S[i, j] = -np.inf
    out = np.zeros((len(qtexts), len(constructs)))
    for c, name in enumerate(constructs):
        cols = [j for j, bc in enumerate(bcons) if bc == name]
        top = -np.sort(-S[:, cols], axis=1)[:, :k]
        out[:, c] = top.mean(axis=1)
    return out


def fit_temperature(B, btexts, bcons, constructs):
    sc = construct_scores(B, btexts, B, btexts, bcons, constructs)
    target = np.array([constructs.index(c) for c in bcons])
    best = None
    for T in (1, 3, 10, 30, 100, 300, 1000, 3000):
        p = softmax(T * sc)
        nll = -np.log(p[np.arange(len(target)), target] + 1e-12).mean()
        if best is None or nll < best[1]:
            best = (T, nll)
    acc = float((sc.argmax(1) == target).mean())
    return best[0], acc


def encode(kind, texts, ws, gym):
    if kind == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1).fit_transform(texts).toarray()
    else:
        import torch
        sys.path.insert(0, str(ws / "method"))
        from aligns_model import first_predicted_token_embeddings, load_base_model
        from peft import PeftModel
        adapter = str(gym / "checkpoints/aligns_lora") if kind == "aligns" else ""
        model, tok = load_base_model(str(ws / "data/downloads/Qwen2.5-0.5B"), use_qlora=bool(adapter))
        if adapter:
            model = PeftModel.from_pretrained(model, adapter)
        model.eval()
        chunks = []
        with torch.no_grad():
            for i in range(0, len(texts), 8):
                chunks.append(first_predicted_token_embeddings(model, tok, texts[i:i + 8], 96).cpu().numpy())
        X = np.concatenate(chunks).astype(np.float64)
        del model
        torch.cuda.empty_cache()
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", type=Path, required=True)
    ap.add_argument("--gym", type=Path, required=True)
    ap.add_argument("--encoder", choices=["tfidf", "qwen_base", "aligns"], required=True)
    args = ap.parse_args()
    ws = args.ws
    ind = list(csv.DictReader((ws / "data/benchmark/indicators.csv").open()))
    texts = [r["text"] for r in ind]
    X = encode(args.encoder, texts, ws, args.gym)
    bank = [i for i, r in enumerate(ind) if r["split"] == "train"]
    if args.encoder != "tfidf":  # remove the shared direction (decoder states are anisotropic)
        X = X - X[bank].mean(axis=0, keepdims=True)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    emb = {t: X[i] for i, t in enumerate(texts)}
    B = X[bank]
    btexts = [texts[i] for i in bank]
    bcons = [ind[i]["construct"] for i in bank]
    constructs = sorted(set(bcons))
    T, loo_acc = fit_temperature(B, btexts, bcons, constructs)
    print(f"{args.encoder}: temperature {T}, leave-one-out construct accuracy on train bank {loo_acc:.3f}")
    out_dir = ws / "outputs" / f"lookup_{args.encoder}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, name in (("test_pairs", "predictions"), ("train_pairs", "train_predictions")):
        rows = load_jsonl(ws / f"data/benchmark/{split}.jsonl")
        qtexts = sorted({r["text1"] for r in rows} | {r["text2"] for r in rows})
        Q = np.stack([emb[t] for t in qtexts])
        P = softmax(T * construct_scores(Q, qtexts, B, btexts, bcons, constructs))
        p = {t: P[i] for i, t in enumerate(qtexts)}
        with (out_dir / f"{name}.jsonl").open("w") as f:
            for r in rows:
                s = float(p[r["text1"]] @ p[r["text2"]])
                f.write(json.dumps({"id1": r["id1"], "id2": r["id2"], "label": r["label"], "score": s}) + "\n")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
