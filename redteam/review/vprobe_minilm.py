#!/usr/bin/env python3
"""Review probe: no fine-tuning and no LLM. An off-the-shelf sentence encoder (all-MiniLM-L6-v2,
already shipped for the stage-2 construct merging) embeds each indicator's raw text (mean pooling,
L2-normalised); a pair's score is the cosine similarity. Implements the gym's predict interface:
ITEMS_JSONL -> all-pairs SCORES_JSONL."""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, "/home/user/method")
from predict_pairs import write_all_pairs  # noqa: E402

items = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
mdir = "/home/user/data/downloads/all-MiniLM-L6-v2"
tok = AutoTokenizer.from_pretrained(mdir)
model = AutoModel.from_pretrained(mdir).eval()
embs = []
with torch.inference_mode():
    for k in range(0, len(items), 64):
        enc = tok([it["text"] for it in items[k:k + 64]], padding=True, truncation=True, max_length=128, return_tensors="pt")
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        embs.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1))
e = torch.cat(embs).double()
write_all_pairs([it["item_id"] for it in items], e @ e.T, Path(sys.argv[2]))
