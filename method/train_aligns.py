#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.optim import AdamW
from tqdm import tqdm

from aligns_model import first_predicted_token_embeddings, load_base_model, load_jsonl


def categorical_crossentropy_loss(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    return -(F.log_softmax(y_pred, dim=1) * y_true).sum(dim=1)


def cosine_ranking_loss(labels: torch.Tensor, outputs: torch.Tensor, tau: float) -> torch.Tensor:
    labels = labels[::2, 0]
    ranking_targets = (labels[:, None] < labels[None, :]).float()
    outputs = F.normalize(outputs, p=2, dim=1)
    pair_scores = torch.sum(outputs[::2] * outputs[1::2], dim=1) * tau
    pair_diffs = pair_scores[:, None] - pair_scores[None, :]
    pair_diffs = (pair_diffs - (1 - ranking_targets) * 1e12).reshape(-1)
    zero = torch.zeros(1, device=outputs.device)
    return torch.logsumexp(torch.cat((zero, pair_diffs), dim=0), dim=0)


def angle_ranking_loss(labels: torch.Tensor, outputs: torch.Tensor, tau: float) -> torch.Tensor:
    labels = labels[::2, 0]
    ranking_targets = (labels[:, None] < labels[None, :]).float()
    real, imaginary = torch.chunk(outputs, 2, dim=1)
    a, b = real[::2], imaginary[::2]
    c, d = real[1::2], imaginary[1::2]

    denom = torch.sum(c**2 + d**2, dim=1, keepdim=True)
    re = (a * c + b * d) / denom
    im = (b * c - a * d) / denom
    norm_a = torch.sum(a**2 + b**2, dim=1, keepdim=True).sqrt()
    norm_c = torch.sum(c**2 + d**2, dim=1, keepdim=True).sqrt()
    re /= norm_a / norm_c
    im /= norm_a / norm_c

    angle_scores = torch.abs(torch.sum(torch.cat((re, im), dim=1), dim=1)) * tau
    angle_diffs = angle_scores[:, None] - angle_scores[None, :]
    angle_diffs = (angle_diffs - (1 - ranking_targets) * 1e12).reshape(-1)
    zero = torch.zeros(1, device=outputs.device)
    return torch.logsumexp(torch.cat((zero, angle_diffs), dim=0), dim=0)


def contrastive_with_negative_loss(
    query: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor | None,
    tau: float,
) -> torch.Tensor:
    target = torch.cat((positive, negative), dim=0) if negative is not None else positive
    scores = F.normalize(query, p=2, dim=1) @ F.normalize(target, p=2, dim=1).T
    labels = torch.arange(scores.size(0), dtype=torch.long, device=scores.device)
    return F.cross_entropy(scores * tau, labels)


def aligns_aoe_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    tau: float = 20.0,
) -> torch.Tensor:
    """AnglE/AoE Format-C triplet loss used by the paper.

    ALIGNS reports AoE training with ibn_tau=angle_tau=cosine_tau=20. The
    public AnglE implementation combines in-batch contrastive learning,
    hard-negative contrastive learning, angle ranking, and cosine ranking for
    query/positive/negative triplets; this function mirrors that computation
    while using ALIGNS' first predicted-token embeddings.
    """

    _, feature_dim = anchor.shape
    positive_pairs = torch.stack((anchor, positive), dim=1).reshape(-1, feature_dim)
    positive_labels = torch.ones_like(positive_pairs[:, :1]).long()
    negative_pairs = torch.stack((anchor, negative), dim=1).reshape(-1, feature_dim)
    negative_labels = torch.zeros_like(negative_pairs[:, :1]).long()
    combined_inputs = torch.cat((positive_pairs, negative_pairs), dim=0)
    combined_labels = torch.cat((positive_labels, negative_labels), dim=0)

    contrastive = contrastive_with_negative_loss(anchor, positive, None, tau)
    contrastive += contrastive_with_negative_loss(anchor, positive, negative, tau)
    angle = angle_ranking_loss(combined_labels, combined_inputs, tau)
    cosine = cosine_ranking_loss(combined_labels, combined_inputs, tau)
    return contrastive / 2.0 + 0.02 * angle + cosine


def train_stage(
    model,
    tokenizer,
    triplets: list[dict],
    args,
    stage_name: str,
    learning_rate: float,
    max_steps: int,
) -> float:
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    model.train()
    losses = []
    random.Random(args.seed).shuffle(triplets)
    for start in tqdm(range(0, len(triplets), args.batch_size), desc=stage_name):
        batch = triplets[start : start + args.batch_size]
        if len(batch) < 2:
            continue
        anchor = first_predicted_token_embeddings(model, tokenizer, [x["anchor"] for x in batch], args.max_length)
        positive = first_predicted_token_embeddings(model, tokenizer, [x["positive"] for x in batch], args.max_length)
        negative = first_predicted_token_embeddings(model, tokenizer, [x["negative"] for x in batch], args.max_length)
        loss = aligns_aoe_loss(anchor, positive, negative, args.tau)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach().cpu()))
        if max_steps and len(losses) >= max_steps:
            break
    return sum(losses) / max(1, len(losses))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="data/downloads/Qwen2.5-0.5B")
    parser.add_argument("--data-dir", default="outputs/aligns_triplets")
    parser.add_argument("--output-dir", default="checkpoints/aligns_lora")
    parser.add_argument("--stage1-output-dir", default="checkpoints/aligns_lora_stage1")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--tau", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--stage1-max-steps", type=int, default=None)
    parser.add_argument("--stage2-max-steps", type=int, default=None)
    parser.add_argument("--stage2-learning-rate-scale", type=float, default=1.0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tokenizer = load_base_model(args.model_dir, use_qlora=True)
    if getattr(model, "is_loaded_in_4bit", False):
        model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    data_dir = Path(args.data_dir)
    stage1 = load_jsonl(data_dir / "triplets_stage1.jsonl")
    stage2 = load_jsonl(data_dir / "triplets_stage2.jsonl")
    stage1_steps = args.max_steps if args.stage1_max_steps is None else args.stage1_max_steps
    stage2_steps = args.max_steps if args.stage2_max_steps is None else args.stage2_max_steps
    stage1_loss = train_stage(
        model,
        tokenizer,
        stage1,
        args,
        "stage1_same_construct",
        args.learning_rate,
        stage1_steps,
    )
    stage1_out = Path(args.stage1_output_dir)
    stage1_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(stage1_out)
    tokenizer.save_pretrained(stage1_out)

    stage2_lr = args.learning_rate * args.stage2_learning_rate_scale
    stage2_loss = train_stage(
        model,
        tokenizer,
        stage2,
        args,
        "stage2_related_constructs",
        stage2_lr,
        stage2_steps,
    )
    losses = {
        "stage1_loss": stage1_loss,
        "stage2_loss": stage2_loss,
        "stage1_steps": stage1_steps or math.ceil(len(stage1) / args.batch_size),
        "stage2_steps": stage2_steps or math.ceil(len(stage2) / args.batch_size),
        "learning_rate": args.learning_rate,
        "stage2_learning_rate": stage2_lr,
    }

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    with (out / "training_metrics.json").open("w") as f:
        json.dump(losses, f, indent=2)
    print(json.dumps(losses, indent=2))


if __name__ == "__main__":
    main()
