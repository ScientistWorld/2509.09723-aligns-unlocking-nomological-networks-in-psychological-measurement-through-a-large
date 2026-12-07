# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
