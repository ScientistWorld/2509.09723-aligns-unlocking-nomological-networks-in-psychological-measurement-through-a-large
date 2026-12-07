#!/usr/bin/env python3
"""ALIGNS scorer: embed indicators and write cosine similarity for every pair.

Implements the gym's `predict` interface:
  input  JSONL of {"item_id", "text"}
  output JSONL of {"id1", "id2", "score"} for every unordered pair of items.

Embeddings follow the paper: preprocessed indicator text inside the prompt
"Summarize the sentence 'Construct Indicator: {indicator}' in one word:", the
final-layer hidden state at the position that predicts the first generated
token, cosine similarity between items. Inference uses float32 base weights
(plus the LoRA adapter, merged) so results do not depend on the device; if
the GPU is unavailable or out of memory (for example when it is shared), the
same computation runs on the CPU.
"""

from __future__ import annotations

import argparse
import gc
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

# Plain float32 matrix products on the GPU as well (no TF32), so GPU and CPU
# embeddings agree.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def load_scorer(model_dir: str, adapter_dir: str, device: str | None = None):
    model, tokenizer = load_base_model(model_dir, use_qlora=False, device=device)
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
        chunks.append(first_predicted_token_embeddings(model, tokenizer, batch, max_length, logits_to_keep=1).cpu())
    return torch.cat(chunks, dim=0)


def embed_texts(
    model_dir: str, adapter_dir: str, text_lists: list[list[str]], batch_size: int = 32, max_length: int = 96
) -> list[torch.Tensor]:
    """Embed several lists of texts with one model, on the GPU if it has room,
    otherwise on the CPU (identical float32 computation)."""
    devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    for device in devices:
        model = None
        try:
            model, tokenizer = load_scorer(model_dir, adapter_dir, device)
            return [embed(model, tokenizer, texts, batch_size, max_length) for texts in text_lists]
        except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
            if device == "cpu" or "CUDA" not in str(err) and "out of memory" not in str(err):
                raise
            print(f"[predict] GPU unavailable ({type(err).__name__}); computing on the CPU", file=sys.stderr)
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise RuntimeError("no device could compute the embeddings")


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
    text_lists = [texts]
    if args.center_bank is not None:
        text_lists.append([str(r["text"]) for r in load_jsonl(args.center_bank)])
    embedded = embed_texts(args.model_dir, args.adapter_dir, text_lists, args.batch_size, args.max_length)
    emb = embedded[0].double()
    if args.center_bank is not None:
        emb = emb - embedded[1].double().mean(dim=0)
    emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
    sims = emb @ emb.T
    write_all_pairs(ids, sims, args.output)
    print(f"wrote {len(ids) * (len(ids) - 1) // 2} pair scores for {len(ids)} items to {args.output}")


if __name__ == "__main__":
    main()
