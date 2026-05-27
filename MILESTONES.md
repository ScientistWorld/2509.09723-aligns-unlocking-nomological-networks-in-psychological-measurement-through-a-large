# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Clean leakage-free rerun completed. The adapted embeddings improve held-out
  indicator-similarity AUC from 0.8794 for the base model to 0.9564 for the
  final two-stage adapter, with both stage-1 and stage-2 variants evaluated.
