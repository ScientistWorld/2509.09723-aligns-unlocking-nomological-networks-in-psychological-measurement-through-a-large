# Paper Method (ALIGNS) and the Reference Implementation

ALIGNS fine-tunes a decoder-only language model so that its embeddings of
questionnaire indicators are close for indicators of the same construct.

## Paper

1. Preprocess indicator text: lower-case, remove punctuation and special
   characters.
2. Prompt the model with `Summarize the sentence 'Construct Indicator:
   {indicator}' in one word:` and take the final-layer hidden state that
   predicts the first generated token as the indicator embedding.
3. Score a pair of indicators by the cosine similarity of their embeddings.
4. Fine-tune with triplets (anchor, positive of the same construct, negative
   of a different construct) using the AoE (angle-optimised embedding) loss
   with temperatures 20, QLoRA (4-bit, rank 32, all linear layers), batch
   size 8, learning rate 2e-5, one epoch.
5. Two stages. Stage 1: positives share an identical construct label.
   Stage 2: construct names are embedded with a sentence transformer and
   constructs whose names have cosine similarity >= 0.75 are merged; every
   indicator then contributes three positive and three negative partners.
6. The paper's base model is Llama3-8B; it reports AUC 0.9052 without
   fine-tuning, 0.9497 after stage 1 and 0.9584 after stage 2 on its
   (non-public) PROMIS / information-systems / organizational-behavior banks.

## Reference implementation in this gym

| Step | Where |
|---|---|
| Prompt, preprocessing, first-predicted-token embedding | `method/aligns_model.py` |
| Stage-1 / stage-2 triplets from the training bank | `method/build_triplets.py` |
| AoE (AnglE Format-C) loss, QLoRA rank 32 all-linear, two stages | `method/train_aligns.py` |
| Cosine scorer implementing `predict` | `method/predict_pairs.py`, installed by `scripts/install_scorer.sh` |
| End to end | `scripts/method.sh` (`scripts/reproduce.sh` also runs both evaluators) |

Mapping onto the IPIP data: a stage-1 "construct" is one scale of one
instrument (instrument + construct name), the label a single source attaches
to its items, so the same construct named by two instruments is still two
labels. Stage 2 merges scales whose construct names have sentence-transformer
(all-MiniLM-L6-v2) cosine >= 0.75, which joins equally named scales across
instruments and similar names such as "Anxiety" / "Health Anxiety". Three
positives and three negatives per anchor in both stages (about 3,000
triplets per stage, one epoch each), batch 8, learning rate 2e-5 in both
stages, AoE temperatures 20, seed 42.

Scale-downs: the backbone is `Qwen/Qwen2.5-0.5B` instead of Llama3-8B (gated,
and 16x larger), and the training bank has 1,062 indicators instead of
136,954. Inference uses float32 weights with the adapter merged (no TF32),
on the GPU when it has room and otherwise on the CPU, so scores do not
depend on the device or on what else is using the GPU.

Installed methods: `outputs/base_llm` (no fine-tuning), `outputs/aligns_stage1`
(after stage 1) and `outputs/aligns` (final two-stage model, the reference).
