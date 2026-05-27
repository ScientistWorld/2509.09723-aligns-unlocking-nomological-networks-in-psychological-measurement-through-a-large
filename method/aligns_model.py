from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROMPT = "Summarize the sentence 'Construct Indicator: {indicator}' in one word:"


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def format_prompt(indicator: str) -> str:
    return PROMPT.format(indicator=indicator)


def load_base_model(model_dir: str, use_qlora: bool = True):
    quantization_config = None
    if use_qlora and torch.cuda.is_available():
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=True,
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


def first_predicted_token_embeddings(model, tokenizer, indicators: list[str], max_length: int = 96) -> torch.Tensor:
    prompts = [format_prompt(text) for text in indicators]
    batch = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    device = next(model.parameters()).device
    batch = {k: v.to(device) for k, v in batch.items()}
    outputs = model(**batch, output_hidden_states=True, use_cache=False)
    hidden = outputs.hidden_states[-1]
    # In a decoder-only LM, the final prompt position is the hidden state used
    # to predict the first generated token requested by the ALIGNS prompt.
    lengths = batch["attention_mask"].sum(dim=1) - 1
    embeddings = hidden[torch.arange(hidden.size(0), device=hidden.device), lengths]
    return F.normalize(embeddings.float(), p=2, dim=-1)


def batched(items: list[str], batch_size: int) -> Iterable[list[str]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]
