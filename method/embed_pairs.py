#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel

from aligns_model import batched, first_predicted_token_embeddings, load_base_model, load_jsonl


def embed_texts(model, tokenizer, texts: list[str], batch_size: int, max_length: int) -> dict[str, list[float]]:
    cache: dict[str, list[float]] = {}
    with torch.no_grad():
        for batch in batched(texts, batch_size):
            emb = first_predicted_token_embeddings(model, tokenizer, batch, max_length).cpu()
            for text, vector in zip(batch, emb):
                cache[text] = vector.tolist()
    return cache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="data/downloads/Qwen2.5-0.5B")
    parser.add_argument("--adapter-dir", default="")
    parser.add_argument("--pairs", default="data/benchmark/test_pairs.jsonl")
    parser.add_argument("--output", default="outputs/aligns/predictions.jsonl")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=96)
    args = parser.parse_args()

    model, tokenizer = load_base_model(args.model_dir, use_qlora=bool(args.adapter_dir))
    if args.adapter_dir:
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()

    pairs = load_jsonl(Path(args.pairs))
    texts = sorted({row["text1"] for row in pairs} | {row["text2"] for row in pairs})
    embeddings = embed_texts(model, tokenizer, texts, args.batch_size, args.max_length)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for row in pairs:
            v1 = torch.tensor(embeddings[row["text1"]])
            v2 = torch.tensor(embeddings[row["text2"]])
            score = torch.nn.functional.cosine_similarity(v1, v2, dim=0).item()
            f.write(json.dumps({"id1": row["id1"], "id2": row["id2"], "label": row["label"], "score": score}) + "\n")
    print(f"wrote {len(pairs)} predictions to {out}")


if __name__ == "__main__":
    main()
