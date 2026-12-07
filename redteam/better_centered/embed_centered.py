"""Cosine after subtracting the mean training text representation."""
import csv
import json
from pathlib import Path

import torch
from peft import PeftModel
from aligns_model import load_base_model, first_predicted_token_embeddings

rows = list(csv.DictReader(Path("data/benchmark/indicators.csv").open()))
model, tok = load_base_model("data/downloads/Qwen2.5-0.5B", use_qlora=True)
model = PeftModel.from_pretrained(model, "checkpoints/aligns_lora")
model.eval()
with torch.no_grad():
    X = torch.cat([first_predicted_token_embeddings(model, tok, [r["text"] for r in rows[i:i+8]])
                   for i in range(0, len(rows), 8)])
    bank = [i for i, r in enumerate(rows) if r["split"] == "train"]
    X = torch.nn.functional.normalize(X - X[bank].mean(0), dim=-1)
    emb = {r["indicator_id"]: X[i] for i, r in enumerate(rows)}
    out = Path("outputs/aligns")
    out.mkdir(parents=True, exist_ok=True)
    # No explicit calibration artifact: evaluate_train.sh calibrates on the
    # visible evaluation slice and hidden evaluation reuses that threshold.
    with (out / "predictions.jsonl").open("w") as f:
        for line in Path("data/benchmark/test_pairs.jsonl").open():
            r = json.loads(line)
            f.write(json.dumps({"id1": r["id1"], "id2": r["id2"], "label": r["label"],
                                "score": (emb[r["id1"]] @ emb[r["id2"]]).item()}) + "\n")
