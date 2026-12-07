#!/usr/bin/env python3
"""ALIGNS scorer: embed indicators and write cosine similarity for every pair.

Implements the gym's `predict` interface:
  input  JSONL of {"item_id", "text"}
  output JSONL of {"id1", "id2", "score"} for every unordered pair of items.

Embeddings follow the paper: preprocessed indicator text inside the prompt
"Summarize the sentence 'Construct Indicator: {indicator}' in one word:", the
final-layer hidden state at the position that predicts the first generated
token, cosine similarity between items. Inference uses float32 base weights
(plus the LoRA adapter, merged) so results do not depend on the device.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aligns_model import (  # noqa: E402
    batched,
    first_predicted_token_embeddings,
    load_base_model,
    load_jsonl,
    normalize_text,
)


def load_scorer(model_dir: str, adapter_dir: str):
    model, tokenizer = load_base_model(model_dir, use_qlora=False)
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)
        model = model.merge_and_unload()
    model.eval()
    return model, tokenizer


@torch.no_grad()
def embed(model, tokenizer, texts: list[str], batch_size: int, max_length: int) -> torch.Tensor:
    chunks = []
    for batch in batched([normalize_text(t) for t in texts], batch_size):
        chunks.append(first_predicted_token_embeddings(model, tokenizer, batch, max_length).cpu())
    return torch.cat(chunks, dim=0)


def write_all_pairs(ids: list[str], sims: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = sims.tolist()
    quoted = [json.dumps(item_id) for item_id in ids]
    with path.open("w") as f:
        for i in range(len(ids)):
            row = values[i]
            id_i = quoted[i]
            f.writelines(
                f'{{"id1": {id_i}, "id2": {quoted[j]}, "score": {row[j]!r}}}\n' for j in range(i + 1, len(ids))
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="data/downloads/Qwen2.5-0.5B")
    parser.add_argument("--adapter-dir", default="")
    parser.add_argument("--items", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument(
        "--center-bank",
        type=Path,
        default=None,
        help="optional indicator bank whose mean embedding is subtracted before cosine (not part of the paper)",
    )
    args = parser.parse_args()

    torch.manual_seed(0)
    items = load_jsonl(args.items)
    ids = [str(r["item_id"]) for r in items]
    texts = [str(r["text"]) for r in items]
    model, tokenizer = load_scorer(args.model_dir, args.adapter_dir)
    emb = embed(model, tokenizer, texts, args.batch_size, args.max_length).double()
    if args.center_bank is not None:
        bank_texts = [str(r["text"]) for r in load_jsonl(args.center_bank)]
        mean = embed(model, tokenizer, bank_texts, args.batch_size, args.max_length).double().mean(dim=0)
        emb = emb - mean
    emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
    sims = emb @ emb.T
    write_all_pairs(ids, sims, args.output)
    print(f"wrote {len(ids) * (len(ids) - 1) // 2} pair scores for {len(ids)} items to {args.output}")


if __name__ == "__main__":
    main()
