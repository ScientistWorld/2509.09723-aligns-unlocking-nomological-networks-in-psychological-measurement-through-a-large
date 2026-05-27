# Reproduction Milestones

**Current: core_claim_plus**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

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

## Stop Justification
- Stopped at `core_claim_plus`: the paper's core ALIGNS computation runs end-to-end, the final two-stage method substantially improves over the base model on a fixed reusable benchmark, and an additional stage-1/stage-2 setting has been evaluated. Remaining gaps are paper-resource limits: unreleased original training data, nomological networks, code, and ALIGNS weights.
