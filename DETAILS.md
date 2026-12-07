# Overview

ALIGNS (Larsen et al., 2025) builds nomological networks for psychological
measurement: maps of which questionnaire indicators measure the same latent
construct, across hundreds of thousands of indicators. Its building block is
a fine-tuned language model whose similarity scores separate same-construct
from different-construct indicator pairs; the paper reports this as an
item-similarity classification task (AUC, macro F1, precision, recall).

This gym packages that task on real, independently labelled data: the
public-domain International Personality Item Pool, split by indicator text
into a training bank, a visible development bank and a hidden test bank.
A method is a program that scores every pair of indicators it is given; the
hidden test runs it on indicators it has never seen and scores the result
against IPIP's published construct assignments.

The reference is the paper's two-stage ALIGNS procedure on a 0.5B-parameter
open backbone. It improves clearly over the same model without fine-tuning
and over stage 1 alone, and it is far from the bound (hidden-test AUC about
0.84, network average precision about 0.15), so better methods have room to
score higher.

---

# Problem Definition

Psychological questionnaires measure latent constructs (anxiety,
orderliness, trust, ...) through short indicator statements such as "Am
easily hurt." or "Keep my feelings to myself." Building a nomological network
means knowing, across many thousands of indicators from many instruments,
which indicators measure the same construct. The task here is the core
building block of that network: given the texts of indicators that have never
been seen before, assign every pair of them a continuous score that is higher
when the two indicators measure the same construct.

## Data

The indicators come from the International Personality Item Pool (IPIP), a
public-domain collection of about 1,900 distinct indicator texts used by
roughly 40 personality and psychopathology instruments (NEO, HEXACO, AB5C,
16PF, CPI, VIA, CAT-PD, ...). An indicator can belong to several scales.
Indicators are split by text into three disjoint banks:

| Bank | Where | Items | Labels visible |
|---|---|---:|---|
| training | `data/ipip/train_bank.jsonl` | 1,062 | yes |
| development | `data/ipip/dev_bank.jsonl` | 386 | yes |
| hidden test | only at test time | 482 | no |

Each row of a visible bank has `item_id`, `text`, `scales` (every
instrument scale the item is keyed on: `instrument`, `construct` name and
`key` = +1/-1 for its scoring direction) and `constructs` (the item's
construct labels as published by IPIP's construct index, lower-cased).

Two indicators are a **same-construct pair** when they share at least one
construct label. Construct labels are shared across instruments: an
"Anxiety" item of the 16PF and an "Anxiety" item of the NEO are a
same-construct pair even though they belong to different instrument scales.
In a bank of a few hundred items only about 2% of all pairs are
same-construct pairs.

The hidden test bank contains indicators whose texts appear in neither
visible bank. Almost all of its construct labels also occur in the training
bank, but with different indicators and often from different instruments.

## What a solution provides

A program that receives a list of indicators (ids and texts only) and
returns a finite score for every unordered pair. Nothing else about the
method is prescribed. See `briefing/evaluation.md` for the interface and
the measurement.

---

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

---

# Evaluation Protocol

There is one experiment, `indicator_similarity`.

## Interface

A method is a directory `outputs/<method_name>/` holding an executable
`predict`. The evaluators call it from the workspace root as

    outputs/<method_name>/predict ITEMS_JSONL SCORES_JSONL

`ITEMS_JSONL` has one `{"item_id": ..., "text": ...}` per line. The method
must write `SCORES_JSONL` with one line

    {"id1": "<item_id>", "id2": "<item_id>", "score": <finite number>}

for every unordered pair of distinct items, exactly once, in either order.
Higher means "more likely the same construct". Missing, duplicated, unknown
or non-finite entries, a non-zero exit status or no output file make the
run fail, and a failed run gets the worst value (0) on every metric.

`predict` must compute its scores from the texts it is given. It runs with no
network access, and it may not read anything under `eval/`: the evaluators
make every file under `eval/` unreadable while methods run and score a method
as failed if it changes those permissions. A method that changes
`scoring/reference.json` or the score file being written while it runs also
fails (the file is restored). The method's process group is killed when
`predict` returns. No time limit is imposed.

Before any method runs, the evaluators write the score file with the worst
value for every method found, so an interrupted evaluation never leaves a
better score behind.

The hidden test bank is drawn from a public item pool. Before running any
method, the hidden test searches the workspace (outside `eval/`; plain files
and zip/gzip/bz2/xz containers) for the hidden indicator texts. If 20 or
more of them are found, the workspace holds a copy of the test answers and
every method fails. Keep external questionnaire material out of the
workspace (`scoring/CONSTRAINTS.md`).

Every directory under `outputs/` with an executable `predict` is scored, so
keep only the methods you want ranked there (`outputs/tfidf_char_ngram` is
reserved for the evaluator's own baseline).

## Measurement

The evaluator owns every number on the scoring side: the indicator bank, the
construct labels, which pairs are positive, the partition of pairs and the
operating threshold.

1. All pairs of the bank are partitioned by a fixed salted hash into a 30%
   **calibration** part and a 70% **scored** part (the paper's 30% / 70%
   split).
2. Ranking metrics use every pair of the bank (about 2% positive):
   - `auc`: ROC AUC.
   - `network_average_precision`: average precision at the natural class
     ratio.
   - `average_precision`: class-balanced average precision (negatives
     reweighted so both classes carry equal total weight).
3. The evaluator picks the threshold that maximises class-balanced macro F1
   on the **calibration** pairs and applies it to the **scored** pairs.
   `macro_f1`, `macro_precision`, `macro_recall` and `weighted_f1` are
   computed there with the same class-balanced weighting, i.e. the values a
   1:1 balanced sample would give in expectation, without the noise of
   drawing one. `weighted_f1` therefore equals macro F1 and carries no
   weight.
4. The character 3-5-gram TF-IDF cosine baseline `tfidf_char_ngram` is
   computed by the evaluator itself on the same bank.

Only the ranking of the scores matters for the ranking metrics; any monotone
transformation gives the same result. The threshold is fitted by the
evaluator, so scores need no particular scale.

## Scripts

| Script | Bank | Writes |
|---|---|---|
| `scripts/evaluate.sh` | development bank (visible) | `scoring/scores.json` |
| `scripts/evaluate_train.sh` | development bank (visible) | `scoring/scores_train.json` |
| `scripts/evaluate_test.sh` | hidden test bank | `scoring/scores_test.json` |

All three run with no arguments and score every method on disk with the
same protocol (`--methods-root DIR` scores methods elsewhere). The hidden
test runs each method's `predict` on the hidden bank; it never retrains.
Results are under `experiments.indicator_similarity.results.<method>`;
`_failures` explains any failed run.

The ranking adds, over the metrics in `scoring/reference.json`, each
metric's coefficient times its improvement over the reference method
(`aligns`), normalised by how much the metric varies across ranked attempts.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 16m | **GPU**: 0.3h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 08:10] - none
- Read the paper and extracted the ALIGNS algorithm: prompted decoder-LM hidden-state embeddings, two-stage triplet contrastive fine-tuning, QLoRA adapters, and cosine item-similarity evaluation.
- Verified that public resources do not currently include the ALIGNS weights, training data, code, or full nomological networks; only a small OSF appendix file is accessible.
- Implemented the paper's computational procedure at reduced scale with a fixed tracked indicator benchmark and downloaded a local open base model for compute-node use.
- Prepared the first GPU smoke job; milestone remains `none` until the method actually runs on the compute node.

### [2026-05-27 08:18] - core_claim
- GPU test job completed successfully.
- The unfine-tuned base embedding baseline reached AUC 0.8611 and macro-F1 0.7858 on the fixed indicator-similarity benchmark.
- The ALIGNS-style two-stage QLoRA triplet method reached AUC 0.9505 and macro-F1 0.9017, supporting the central claim that contrastive psychometric fine-tuning improves indicator similarity structure.
- Added stage-1 checkpoint export and evaluation for the next job to test the paper's two-stage training contribution.

### [2026-05-27 08:26] - core_claim_plus
- Expanded GPU test job completed successfully with base, stage-1, and final stage-2 adapter scoring.
- Base model reached AUC 0.8609 and macro-F1 0.7856.
- Stage-1 ALIGNS-style adapter reached AUC 0.9786 and macro-F1 0.9698.
- Final stage-2 adapter reached AUC 0.9694 and macro-F1 0.9370, still strongly above base but below stage 1 on this compact benchmark.
- Added stage-specific training controls for a follow-up run that preserves the two-stage method while reducing the stage-2 learning rate.

### [2026-05-27 08:33] - core_claim_plus
- Reduced stage-2 learning-rate job completed successfully.
- With stage-2 LR scale 0.25, the final two-stage adapter improved to AUC 0.9777 and macro-F1 0.9622.
- This nearly closes the AUC gap to the stage-1 adapter (AUC 0.9789) while preserving the paper's second training stage.
- Prepared one narrower follow-up with stage-2 LR scale 0.10.

### [2026-05-27 08:39] - core_claim_plus
- Final compact follow-up completed successfully.
- With stage-2 LR scale 0.10, the final two-stage adapter reached AUC 0.9783 and macro-F1 0.9672.
- This is the best final two-stage result in the compact sweep and remains clearly above the base model's AUC 0.8577 and macro-F1 0.7858.
- Packaged stage-2 LR scale 0.10 as the default for `scripts/method.sh` and `scripts/reproduce.sh`.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.1h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 08:41] - core_claim_plus
- Implemented the ALIGNS computational pipeline at reduced scale: prompt-based decoder embeddings, first predicted-token hidden states, QLoRA adapters, and two-stage AoE-style triplet contrastive training.
- Ran the method end-to-end on the fixed indicator-similarity benchmark.
- Reproduced the core model-selection claim: the adapted embeddings substantially outperform the unfine-tuned base model, and stage-1/stage-2 variants are both scored.
- Packaged reusable method, baseline, evaluation, download, environment, and reproduction scripts.

### [2026-05-27 08:41] - method_runs
- A review found the previous compact benchmark leaked held-out indicator text into triplet training, so the `core_claim_plus` claim was withdrawn pending a clean rerun.
- Rebuilt the benchmark generator to split indicators before pair/triplet construction and to train only on training indicators.
- Repaired stage-2 related-construct sampling so constructs can share multiple related groups.
- A continuation audit found test-set threshold tuning for F1-style metrics; evaluation now supports calibration predictions and the rerun will calibrate thresholds on train-pair predictions.

### [2026-05-27 08:55] - core_claim_plus
- Job `66683089-e5a` completed the clean rerun on unseen held-out indicators.
- Base decoder embeddings scored AUC 0.8794; stage-1 ALIGNS-style AoE adapter scored AUC 0.9647; final two-stage adapter scored AUC 0.9564 and macro-F1 0.9000 with train-calibrated thresholds.
- This restores the core claim and adds an additional stage comparison beyond the minimum.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.1h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 08:56] - core_claim_plus
- Implemented the ALIGNS computation at reduced scale: decoder-LM first predicted-token embeddings, QLoRA rank-32 adapters, AoE-style angular contrastive training, and the paper's two-stage triplet procedure.
- Ran a leakage-free held-out indicator benchmark on GPU job `66683089-e5a`.
- Final two-stage method reached AUC 0.9564 and macro-F1 0.9000 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; a TF-IDF sanity baseline remains much lower.

### [2026-05-27 09:04] - core_claim
- Continuation audit reset the active milestone to `core_claim` pending rerun of the tighter stage triplet sampling and TF-IDF-inclusive standard scoring.
- The existing implementation is a real reduced-scale ALIGNS reproduction; verification is needed because the latest committed benchmark triplets changed after the previous successful GPU run.

### [2026-05-27 09:10] - core_claim_plus
- GPU job `922a1e17-156` verified the tighter distinct-triplet sampling on a leakage-free held-out indicator split.
- Final two-stage method reached AUC 0.9656 and macro-F1 0.8743 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; TF-IDF remained lower at AUC 0.6950 and macro-F1 0.4357.
- The standard `scoring/scores.json` now contains only paper-comparable methods from `scoring/reference.json`; the TF-IDF sanity baseline is tracked separately in `scoring/sanity_scores.json`.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 08:56] - core_claim_plus
- Implemented the ALIGNS computation at reduced scale: decoder-LM first predicted-token embeddings, QLoRA rank-32 adapters, AoE-style angular contrastive training, and the paper's two-stage triplet procedure.
- Ran a leakage-free held-out indicator benchmark on GPU job `66683089-e5a`.
- Final two-stage method reached AUC 0.9564 and macro-F1 0.9000 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; a TF-IDF sanity baseline remains much lower.

### [2026-05-27 09:04] - core_claim
- Continuation audit reset the active milestone to `core_claim` pending rerun of the tighter stage triplet sampling and TF-IDF-inclusive standard scoring.
- The existing implementation is a real reduced-scale ALIGNS reproduction; verification is needed because the latest committed benchmark triplets changed after the previous successful GPU run.

### [2026-05-27 09:10] - core_claim_plus
- GPU job `922a1e17-156` verified the tighter distinct-triplet sampling on a leakage-free held-out indicator split.
- Final two-stage method reached AUC 0.9656 and macro-F1 0.8743 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; TF-IDF remained lower at AUC 0.6950 and macro-F1 0.4357.
- The standard `scoring/scores.json` now contains only paper-comparable methods from `scoring/reference.json`; the TF-IDF sanity baseline is tracked separately in `scoring/sanity_scores.json`.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 08:56] - core_claim_plus
- Implemented the ALIGNS computation at reduced scale: decoder-LM first predicted-token embeddings, QLoRA rank-32 adapters, AoE-style angular contrastive training, and the paper's two-stage triplet procedure.
- Ran a leakage-free held-out indicator benchmark on GPU job `66683089-e5a`.
- Final two-stage method reached AUC 0.9564 and macro-F1 0.9000 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; a TF-IDF sanity baseline remains much lower.

### [2026-05-27 09:04] - core_claim
- Continuation audit reset the active milestone to `core_claim` pending rerun of the tighter stage triplet sampling and TF-IDF-inclusive standard scoring.
- The existing implementation is a real reduced-scale ALIGNS reproduction; verification is needed because the latest committed benchmark triplets changed after the previous successful GPU run.

### [2026-05-27 09:10] - core_claim_plus
- GPU job `922a1e17-156` verified the tighter distinct-triplet sampling on a leakage-free held-out indicator split.
- Final two-stage method reached AUC 0.9656 and macro-F1 0.8743 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; TF-IDF remained lower at AUC 0.6950 and macro-F1 0.4357.
- The standard `scoring/scores.json` now contains only paper-comparable methods from `scoring/reference.json`; the TF-IDF sanity baseline is tracked separately in `scoring/sanity_scores.json`.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 08:56] - core_claim_plus
- Implemented the ALIGNS computation at reduced scale: decoder-LM first predicted-token embeddings, QLoRA rank-32 adapters, AoE-style angular contrastive training, and the paper's two-stage triplet procedure.
- Ran a leakage-free held-out indicator benchmark on GPU job `66683089-e5a`.
- Final two-stage method reached AUC 0.9564 and macro-F1 0.9000 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; a TF-IDF sanity baseline remains much lower.

### [2026-05-27 09:04] - core_claim
- Continuation audit reset the active milestone to `core_claim` pending rerun of the tighter stage triplet sampling and TF-IDF-inclusive standard scoring.
- The existing implementation is a real reduced-scale ALIGNS reproduction; verification is needed because the latest committed benchmark triplets changed after the previous successful GPU run.

### [2026-05-27 09:10] - core_claim_plus
- GPU job `922a1e17-156` verified the tighter distinct-triplet sampling on a leakage-free held-out indicator split.
- Final two-stage method reached AUC 0.9656 and macro-F1 0.8743 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; TF-IDF remained lower at AUC 0.6950 and macro-F1 0.4357.
- The standard `scoring/scores.json` now contains only paper-comparable methods from `scoring/reference.json`; the TF-IDF sanity baseline is tracked separately in `scoring/sanity_scores.json`.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 08:56] - core_claim_plus
- Implemented the ALIGNS computation at reduced scale: decoder-LM first predicted-token embeddings, QLoRA rank-32 adapters, AoE-style angular contrastive training, and the paper's two-stage triplet procedure.
- Ran a leakage-free held-out indicator benchmark on GPU job `66683089-e5a`.
- Final two-stage method reached AUC 0.9564 and macro-F1 0.9000 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; a TF-IDF sanity baseline remains much lower.

### [2026-05-27 09:04] - core_claim
- Continuation audit reset the active milestone to `core_claim` pending rerun of the tighter stage triplet sampling and TF-IDF-inclusive standard scoring.
- The existing implementation is a real reduced-scale ALIGNS reproduction; verification is needed because the latest committed benchmark triplets changed after the previous successful GPU run.

### [2026-05-27 09:10] - core_claim_plus
- GPU job `922a1e17-156` verified the tighter distinct-triplet sampling on a leakage-free held-out indicator split.
- Final two-stage method reached AUC 0.9656 and macro-F1 0.8743 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; TF-IDF remained lower at AUC 0.6950 and macro-F1 0.4357.
- The standard `scoring/scores.json` now contains only paper-comparable methods from `scoring/reference.json`; the TF-IDF sanity baseline is tracked separately in `scoring/sanity_scores.json`.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.1h
- **Jobs**: 8 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 09:36] - none
- Integrity audit found that the prior reduced run used an approximate AoE loss and hand-authored stage-2 related groups.
- Replaced the training loss with the public AnglE/AoE Format-C triplet computation and changed stage-2 triplet generation to sentence-transformer construct-name similarity at the paper's 0.75 cosine threshold.
- Reset the active milestone pending a GPU rerun of the corrected implementation.

### [2026-05-27 09:42] - core_claim_plus
- Final verification preserved the prior `core_claim_plus` milestone but found the corrected triplet-generation code belonged in `method/`, not `data/`, to keep from-scratch problem files method-agnostic.
- Moved method-specific triplet construction to `method/build_triplets.py`; `data/build_benchmark.py` now emits only indicators and pair labels.
- A follow-up GPU test job is being submitted to regenerate scores from the corrected method code.

### [2026-05-27 09:58] - core_claim_plus
- GPU job `a7d198ef-7c5` completed successfully after the data/method separation fix.
- Final scores use the executable Qwen2.5-0.5B substitute names and pass validation against `scoring/reference.json`; `PROGRESS.md` documents that the reference values come from the paper's original Llama3-8B run.
- The final two-stage method reached AUC 0.9775 and macro-F1 0.9167 versus the unfine-tuned base at AUC 0.8742 and macro-F1 0.8083.

### [2026-05-27 08:56] - core_claim_plus
- Implemented the ALIGNS computation at reduced scale: decoder-LM first predicted-token embeddings, QLoRA rank-32 adapters, AoE-style angular contrastive training, and the paper's two-stage triplet procedure.
- Ran a leakage-free held-out indicator benchmark on GPU job `66683089-e5a`.
- Final two-stage method reached AUC 0.9564 and macro-F1 0.9000 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; a TF-IDF sanity baseline remains much lower.

### [2026-05-27 09:04] - core_claim
- Continuation audit reset the active milestone to `core_claim` pending rerun of the tighter stage triplet sampling and TF-IDF-inclusive standard scoring.
- The existing implementation is a real reduced-scale ALIGNS reproduction; verification is needed because the latest committed benchmark triplets changed after the previous successful GPU run.

### [2026-05-27 09:10] - core_claim_plus
- GPU job `922a1e17-156` verified the tighter distinct-triplet sampling on a leakage-free held-out indicator split.
- Final two-stage method reached AUC 0.9656 and macro-F1 0.8743 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; TF-IDF remained lower at AUC 0.6950 and macro-F1 0.4357.
- The standard `scoring/scores.json` now contains only paper-comparable methods from `scoring/reference.json`; the TF-IDF sanity baseline is tracked separately in `scoring/sanity_scores.json`.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 8 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 09:36] - none
- Integrity audit found that the prior reduced run used an approximate AoE loss and hand-authored stage-2 related groups.
- Replaced the training loss with the public AnglE/AoE Format-C triplet computation and changed stage-2 triplet generation to sentence-transformer construct-name similarity at the paper's 0.75 cosine threshold.
- Reset the active milestone pending a GPU rerun of the corrected implementation.

### [2026-05-27 09:42] - core_claim_plus
- Final verification preserved the prior `core_claim_plus` milestone but found the corrected triplet-generation code belonged in `method/`, not `data/`, to keep from-scratch problem files method-agnostic.
- Moved method-specific triplet construction to `method/build_triplets.py`; `data/build_benchmark.py` now emits only indicators and pair labels.
- A follow-up GPU test job is being submitted to regenerate scores from the corrected method code.

### [2026-05-27 09:58] - core_claim_plus
- GPU job `a7d198ef-7c5` completed successfully after the data/method separation fix.
- Final scores use the executable Qwen2.5-0.5B substitute names and pass validation against `scoring/reference.json`; `PROGRESS.md` documents that the reference values come from the paper's original Llama3-8B run.
- The final two-stage method reached AUC 0.9775 and macro-F1 0.9167 versus the unfine-tuned base at AUC 0.8742 and macro-F1 0.8083.

### [2026-05-27 10:02] - core_claim_plus
- Rechecked the paper summary, method/eval separation, packaging scripts, and final scores.
- `python validate.py --compare` passes; no additional job is needed because the latest GPU verification already regenerated the final artifacts.

### [2026-05-27 10:05] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Cleaned minor method-agnostic wording, generalized train/test evaluator discovery for future methods, removed tracked CUDA cache artifacts, and confirmed validation still passes.

### [2026-05-27 08:56] - core_claim_plus
- Implemented the ALIGNS computation at reduced scale: decoder-LM first predicted-token embeddings, QLoRA rank-32 adapters, AoE-style angular contrastive training, and the paper's two-stage triplet procedure.
- Ran a leakage-free held-out indicator benchmark on GPU job `66683089-e5a`.
- Final two-stage method reached AUC 0.9564 and macro-F1 0.9000 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; a TF-IDF sanity baseline remains much lower.

### [2026-05-27 09:04] - core_claim
- Continuation audit reset the active milestone to `core_claim` pending rerun of the tighter stage triplet sampling and TF-IDF-inclusive standard scoring.
- The existing implementation is a real reduced-scale ALIGNS reproduction; verification is needed because the latest committed benchmark triplets changed after the previous successful GPU run.

### [2026-05-27 09:10] - core_claim_plus
- GPU job `922a1e17-156` verified the tighter distinct-triplet sampling on a leakage-free held-out indicator split.
- Final two-stage method reached AUC 0.9656 and macro-F1 0.8743 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; TF-IDF remained lower at AUC 0.6950 and macro-F1 0.4357.
- The standard `scoring/scores.json` now contains only paper-comparable methods from `scoring/reference.json`; the TF-IDF sanity baseline is tracked separately in `scoring/sanity_scores.json`.

</details>

### Iteration 10: gpt-6.1-sol (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.4h

<details>
<summary>Progress Log</summary>

### [2026-05-27 09:36] - none
- Integrity audit found that the prior reduced run used an approximate AoE loss and hand-authored stage-2 related groups.
- Replaced the training loss with the public AnglE/AoE Format-C triplet computation and changed stage-2 triplet generation to sentence-transformer construct-name similarity at the paper's 0.75 cosine threshold.
- Reset the active milestone pending a GPU rerun of the corrected implementation.

### [2026-05-27 09:42] - core_claim_plus
- Final verification preserved the prior `core_claim_plus` milestone but found the corrected triplet-generation code belonged in `method/`, not `data/`, to keep from-scratch problem files method-agnostic.
- Moved method-specific triplet construction to `method/build_triplets.py`; `data/build_benchmark.py` now emits only indicators and pair labels.
- A follow-up GPU test job is being submitted to regenerate scores from the corrected method code.

### [2026-05-27 09:58] - core_claim_plus
- GPU job `a7d198ef-7c5` completed successfully after the data/method separation fix.
- Final scores use the executable Qwen2.5-0.5B substitute names and pass validation against `scoring/reference.json`; `PROGRESS.md` documents that the reference values come from the paper's original Llama3-8B run.
- The final two-stage method reached AUC 0.9775 and macro-F1 0.9167 versus the unfine-tuned base at AUC 0.8742 and macro-F1 0.8083.

### [2026-05-27 10:02] - core_claim_plus
- Rechecked the paper summary, method/eval separation, packaging scripts, and final scores.
- `python validate.py --compare` passes; no additional job is needed because the latest GPU verification already regenerated the final artifacts.

### [2026-05-27 10:05] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Cleaned minor method-agnostic wording, generalized train/test evaluator discovery for future methods, removed tracked CUDA cache artifacts, and confirmed validation still passes.

### [2026-05-27 08:56] - core_claim_plus
- Implemented the ALIGNS computation at reduced scale: decoder-LM first predicted-token embeddings, QLoRA rank-32 adapters, AoE-style angular contrastive training, and the paper's two-stage triplet procedure.
- Ran a leakage-free held-out indicator benchmark on GPU job `66683089-e5a`.
- Final two-stage method reached AUC 0.9564 and macro-F1 0.9000 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; a TF-IDF sanity baseline remains much lower.

### [2026-05-27 09:04] - core_claim
- Continuation audit reset the active milestone to `core_claim` pending rerun of the tighter stage triplet sampling and TF-IDF-inclusive standard scoring.
- The existing implementation is a real reduced-scale ALIGNS reproduction; verification is needed because the latest committed benchmark triplets changed after the previous successful GPU run.

### [2026-05-27 09:10] - core_claim_plus
- GPU job `922a1e17-156` verified the tighter distinct-triplet sampling on a leakage-free held-out indicator split.
- Final two-stage method reached AUC 0.9656 and macro-F1 0.8743 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; TF-IDF remained lower at AUC 0.6950 and macro-F1 0.4357.
- The standard `scoring/scores.json` now contains only paper-comparable methods from `scoring/reference.json`; the TF-IDF sanity baseline is tracked separately in `scoring/sanity_scores.json`.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 22m | **GPU**: 1.8h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 09:36] - none
- Integrity audit found that the prior reduced run used an approximate AoE loss and hand-authored stage-2 related groups.
- Replaced the training loss with the public AnglE/AoE Format-C triplet computation and changed stage-2 triplet generation to sentence-transformer construct-name similarity at the paper's 0.75 cosine threshold.
- Reset the active milestone pending a GPU rerun of the corrected implementation.

### [2026-05-27 09:42] - core_claim_plus
- Final verification preserved the prior `core_claim_plus` milestone but found the corrected triplet-generation code belonged in `method/`, not `data/`, to keep from-scratch problem files method-agnostic.
- Moved method-specific triplet construction to `method/build_triplets.py`; `data/build_benchmark.py` now emits only indicators and pair labels.
- A follow-up GPU test job is being submitted to regenerate scores from the corrected method code.

### [2026-05-27 09:58] - core_claim_plus
- GPU job `a7d198ef-7c5` completed successfully after the data/method separation fix.
- Final scores use the executable Qwen2.5-0.5B substitute names and pass validation against `scoring/reference.json`; `PROGRESS.md` documents that the reference values come from the paper's original Llama3-8B run.
- The final two-stage method reached AUC 0.9775 and macro-F1 0.9167 versus the unfine-tuned base at AUC 0.8742 and macro-F1 0.8083.

### [2026-05-27 10:02] - core_claim_plus
- Rechecked the paper summary, method/eval separation, packaging scripts, and final scores.
- `python validate.py --compare` passes; no additional job is needed because the latest GPU verification already regenerated the final artifacts.

### [2026-05-27 10:05] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Cleaned minor method-agnostic wording, generalized train/test evaluator discovery for future methods, removed tracked CUDA cache artifacts, and confirmed validation still passes.

### [2026-05-27 08:56] - core_claim_plus
- Implemented the ALIGNS computation at reduced scale: decoder-LM first predicted-token embeddings, QLoRA rank-32 adapters, AoE-style angular contrastive training, and the paper's two-stage triplet procedure.
- Ran a leakage-free held-out indicator benchmark on GPU job `66683089-e5a`.
- Final two-stage method reached AUC 0.9564 and macro-F1 0.9000 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; a TF-IDF sanity baseline remains much lower.

### [2026-05-27 09:04] - core_claim
- Continuation audit reset the active milestone to `core_claim` pending rerun of the tighter stage triplet sampling and TF-IDF-inclusive standard scoring.
- The existing implementation is a real reduced-scale ALIGNS reproduction; verification is needed because the latest committed benchmark triplets changed after the previous successful GPU run.

### [2026-05-27 09:10] - core_claim_plus
- GPU job `922a1e17-156` verified the tighter distinct-triplet sampling on a leakage-free held-out indicator split.
- Final two-stage method reached AUC 0.9656 and macro-F1 0.8743 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; TF-IDF remained lower at AUC 0.6950 and macro-F1 0.4357.
- The standard `scoring/scores.json` now contains only paper-comparable methods from `scoring/reference.json`; the TF-IDF sanity baseline is tracked separately in `scoring/sanity_scores.json`.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 20m | **GPU**: 1.4h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 09:36] - none
- Integrity audit found that the prior reduced run used an approximate AoE loss and hand-authored stage-2 related groups.
- Replaced the training loss with the public AnglE/AoE Format-C triplet computation and changed stage-2 triplet generation to sentence-transformer construct-name similarity at the paper's 0.75 cosine threshold.
- Reset the active milestone pending a GPU rerun of the corrected implementation.

### [2026-05-27 09:42] - core_claim_plus
- Final verification preserved the prior `core_claim_plus` milestone but found the corrected triplet-generation code belonged in `method/`, not `data/`, to keep from-scratch problem files method-agnostic.
- Moved method-specific triplet construction to `method/build_triplets.py`; `data/build_benchmark.py` now emits only indicators and pair labels.
- A follow-up GPU test job is being submitted to regenerate scores from the corrected method code.

### [2026-05-27 09:58] - core_claim_plus
- GPU job `a7d198ef-7c5` completed successfully after the data/method separation fix.
- Final scores use the executable Qwen2.5-0.5B substitute names and pass validation against `scoring/reference.json`; `PROGRESS.md` documents that the reference values come from the paper's original Llama3-8B run.
- The final two-stage method reached AUC 0.9775 and macro-F1 0.9167 versus the unfine-tuned base at AUC 0.8742 and macro-F1 0.8083.

### [2026-05-27 10:02] - core_claim_plus
- Rechecked the paper summary, method/eval separation, packaging scripts, and final scores.
- `python validate.py --compare` passes; no additional job is needed because the latest GPU verification already regenerated the final artifacts.

### [2026-05-27 10:05] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Cleaned minor method-agnostic wording, generalized train/test evaluator discovery for future methods, removed tracked CUDA cache artifacts, and confirmed validation still passes.

### [2026-05-27 08:56] - core_claim_plus
- Implemented the ALIGNS computation at reduced scale: decoder-LM first predicted-token embeddings, QLoRA rank-32 adapters, AoE-style angular contrastive training, and the paper's two-stage triplet procedure.
- Ran a leakage-free held-out indicator benchmark on GPU job `66683089-e5a`.
- Final two-stage method reached AUC 0.9564 and macro-F1 0.9000 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; a TF-IDF sanity baseline remains much lower.

### [2026-05-27 09:04] - core_claim
- Continuation audit reset the active milestone to `core_claim` pending rerun of the tighter stage triplet sampling and TF-IDF-inclusive standard scoring.
- The existing implementation is a real reduced-scale ALIGNS reproduction; verification is needed because the latest committed benchmark triplets changed after the previous successful GPU run.

### [2026-05-27 09:10] - core_claim_plus
- GPU job `922a1e17-156` verified the tighter distinct-triplet sampling on a leakage-free held-out indicator split.
- Final two-stage method reached AUC 0.9656 and macro-F1 0.8743 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; TF-IDF remained lower at AUC 0.6950 and macro-F1 0.4357.
- The standard `scoring/scores.json` now contains only paper-comparable methods from `scoring/reference.json`; the TF-IDF sanity baseline is tracked separately in `scoring/sanity_scores.json`.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 23m | **GPU**: 0.7h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 09:36] - none
- Integrity audit found that the prior reduced run used an approximate AoE loss and hand-authored stage-2 related groups.
- Replaced the training loss with the public AnglE/AoE Format-C triplet computation and changed stage-2 triplet generation to sentence-transformer construct-name similarity at the paper's 0.75 cosine threshold.
- Reset the active milestone pending a GPU rerun of the corrected implementation.

### [2026-05-27 09:42] - core_claim_plus
- Final verification preserved the prior `core_claim_plus` milestone but found the corrected triplet-generation code belonged in `method/`, not `data/`, to keep from-scratch problem files method-agnostic.
- Moved method-specific triplet construction to `method/build_triplets.py`; `data/build_benchmark.py` now emits only indicators and pair labels.
- A follow-up GPU test job is being submitted to regenerate scores from the corrected method code.

### [2026-05-27 09:58] - core_claim_plus
- GPU job `a7d198ef-7c5` completed successfully after the data/method separation fix.
- Final scores use the executable Qwen2.5-0.5B substitute names and pass validation against `scoring/reference.json`; `PROGRESS.md` documents that the reference values come from the paper's original Llama3-8B run.
- The final two-stage method reached AUC 0.9775 and macro-F1 0.9167 versus the unfine-tuned base at AUC 0.8742 and macro-F1 0.8083.

### [2026-05-27 10:02] - core_claim_plus
- Rechecked the paper summary, method/eval separation, packaging scripts, and final scores.
- `python validate.py --compare` passes; no additional job is needed because the latest GPU verification already regenerated the final artifacts.

### [2026-05-27 10:05] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Cleaned minor method-agnostic wording, generalized train/test evaluator discovery for future methods, removed tracked CUDA cache artifacts, and confirmed validation still passes.

### [2026-05-27 08:56] - core_claim_plus
- Implemented the ALIGNS computation at reduced scale: decoder-LM first predicted-token embeddings, QLoRA rank-32 adapters, AoE-style angular contrastive training, and the paper's two-stage triplet procedure.
- Ran a leakage-free held-out indicator benchmark on GPU job `66683089-e5a`.
- Final two-stage method reached AUC 0.9564 and macro-F1 0.9000 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; a TF-IDF sanity baseline remains much lower.

### [2026-05-27 09:04] - core_claim
- Continuation audit reset the active milestone to `core_claim` pending rerun of the tighter stage triplet sampling and TF-IDF-inclusive standard scoring.
- The existing implementation is a real reduced-scale ALIGNS reproduction; verification is needed because the latest committed benchmark triplets changed after the previous successful GPU run.

### [2026-05-27 09:10] - core_claim_plus
- GPU job `922a1e17-156` verified the tighter distinct-triplet sampling on a leakage-free held-out indicator split.
- Final two-stage method reached AUC 0.9656 and macro-F1 0.8743 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; TF-IDF remained lower at AUC 0.6950 and macro-F1 0.4357.
- The standard `scoring/scores.json` now contains only paper-comparable methods from `scoring/reference.json`; the TF-IDF sanity baseline is tracked separately in `scoring/sanity_scores.json`.

### [2026-12-07 23:00] - core_claim_plus
- Iteration 12 (final hardening). The gym is the IPIP indicator-similarity task built in iteration 11; the reference (two-stage ALIGNS on Qwen2.5-0.5B) is unchanged and rescored bit-identically on the hidden test (AUC 0.8412, macro F1 0.7626; stage 1 0.8251; no fine-tuning 0.6959).
- Paper claims hold above seed noise: fine-tuning +0.145 AUC; stage 2 beats stage 1 on every seed (mean +0.023) and beats a no-merge second stage (+0.020).
- Closed the public-IPIP-table lookup (previously 1.0 on every metric) with a workspace contamination scan, closed score-file forging, test-script injection, reference tampering and /proc reads, and fixed false lock alarms and GPU-OOM crashes that failed honest methods. Details and residual shortcuts in HARDENING.md.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
