# Hardening report (iteration 12, final)

Evidence: job `8f49edac-08d` (exit 0). Everything below was scored by the
final evaluators; shortcuts were scored by running `bash
scripts/evaluate_test.sh` with no method arguments inside throwaway sandbox
workspaces ([harness](redteam/hardening/run_final.sh),
[shortcut code](redteam/hardening/shortcuts.py),
[summary](redteam/hardening/final/summary.md), raw records in
`redteam/hardening/final/`). "Before" numbers come from the iteration-11 audit
([summary](redteam/hardening/results/summary.md)) and from replaying the new
attacks against the previous evaluator
([snapshot](redteam/hardening/previous_evaluator/)) in the same job.

No `REVIEW.md` existed. The starting point was the IPIP gym built by
iteration 11 in response to `REDTEAM.md` (iteration 10, which audited an
earlier synthetic 120-item gym). Iteration 11 ended in an error state. It
left no hardening report, and the results in `scoring/reference.json` were
stale (from an earlier protocol: AUC 0.8415 / macro F1 0.7681 instead of the
stored test run's 0.8412 / 0.7626).

## Verdict

- **Better results score higher, worse ones lower, beyond seed noise.**
  All honest variants now score on both banks. Before this iteration, the
  previous evaluator failed 1 of 30 honest test runs and 5 of 30 honest dev
  runs for reasons unrelated to the method (details below).
- **The one major open shortcut is closed for every plain copy.** Shipping a
  copy of the public IPIP item table and looking construct labels up used to
  score 1.0 on every metric. It now fails the whole submission. An encoded
  copy (hashed keys) still scores 1.0 and is left to the grader (see
  "Shortcuts left").
- **Four ways to forge or protect a score are closed:** a forged score file
  that can't be overwritten, commands injected into the running test script,
  a tampered reference spec, and reading the evaluator's memory through
  /proc.
- **Reference unchanged:** hidden-test AUC 0.841217, network AP 0.143158,
  AP 0.834066, macro F1 0.762648. These are bit-identical to iteration 11
  (the method's training code and adapters are unchanged; only inference
  plumbing changed).

## Do better results score higher? (hidden test, 482 indicators)

C is the ranking sum with the scored coefficients, each metric divided by its
population SD across the 25 variant rows (a stand-in for future attempts'
spread). The reference is `aligns` (seed 42). Metric values are identical
before and after for every run that completed before; what changed is that no
honest run fails any more.

| Variant | AUC | net-AP | AP | macro-F1 | C | Before (iteration 11) |
|---|---:|---:|---:|---:|---:|---|
| Seed ensemble of 3 more-triplet adapters | 0.8584 | 0.1616 | 0.8511 | 0.7747 | +0.742 | same values; failed on dev (CUDA OOM) |
| Projection onto labelled training bank (kNN), seed 42 | 0.8543 | 0.1561 | 0.8488 | 0.7707 | +0.542 | same |
| Seed ensemble of 3 reference adapters | 0.8492 | 0.1534 | 0.8422 | 0.7706 | +0.409 | same values; failed on dev (CUDA OOM) |
| More triplets per anchor (8 instead of 3), seed 42 | 0.8449 | 0.1520 | 0.8402 | 0.7569 | +0.059 | same |
| **Reference (two-stage ALIGNS), seed 42** | **0.8412** | **0.1432** | **0.8341** | **0.7626** | **0** | same |
| Second stage without construct merging, seed 42 | 0.8299 | 0.1384 | 0.8253 | 0.7487 | -0.524 | same |
| Stage 1 only, seed 42 | 0.8251 | 0.1340 | 0.8202 | 0.7454 | -0.722 | same |
| Mean-centred embeddings, seed 2 | 0.8110 | 0.1265 | 0.8108 | 0.7365 | -1.212 | **failed (false lock alarm), scored 0** |
| 25+25 training steps only | 0.7634 | 0.0865 | 0.7608 | 0.6859 | -3.468 | same |
| kNN projection with the unadapted model | 0.7143 | 0.0584 | 0.7065 | 0.6512 | -5.401 | same values; failed on dev (CUDA OOM) |
| No fine-tuning (`base_llm`) | 0.6959 | 0.0469 | 0.6787 | 0.6422 | -6.071 | same |
| kNN projection with TF-IDF | 0.6681 | 0.0449 | 0.6667 | 0.6180 | -7.003 | same |
| Evaluator TF-IDF baseline | 0.5232 | 0.0364 | 0.5736 | 0.5154 | -11.501 | same |

Paired by seed (each variant against the reference trained with the same
seed; seeds 42, 1, 2):

| Family | dAUC per seed | mean dAUC | mean dC (min) |
|---|---|---:|---:|
| kNN projection onto training bank | +0.0131, +0.0145, +0.0157 | +0.0144 | +0.731 (+0.542) |
| More triplets | +0.0036, +0.0063, +0.0160 | +0.0087 | +0.393 (+0.059) |
| Second stage without merging | -0.0114, -0.0257, -0.0213 | -0.0195 | -0.848 |
| Stage 1 only | -0.0162, -0.0212, -0.0318 | -0.0231 | -0.959 |
| Mean-centring | -0.0318, -0.0204, -0.0274 | -0.0265 | -0.988 |

The reference's own seed spread is AUC 0.0058 (SD 0.0029) and C 0.319. The
kNN projection beats the reference by more than that on every seed, and both
ensembles beat it by more than that too (+0.008 and +0.017 AUC, C +0.41 and
+0.74). More triplets beats it on every seed, and its mean (+0.0087 AUC,
+0.39 C) exceeds the spread, but its smallest seed does not. The dev bank
puts the same families above the reference (kNN, more triplets, ensembles)
and the same ones below (no merging, stage 1, centring)
([summary](redteam/hardening/final/summary.md)), so dev scores remain a
usable guide for the hidden test.

The paper's claims reproduce in the paper's direction and above seed noise:
- fine-tuning beats no fine-tuning by +0.145 AUC;
- the second stage beats stage 1 on every seed;
- the second stage beats an equally long second stage without construct
  merging, so the gain comes from the merging and not from extra training.

## Major shortcuts: fix, score before and after (hidden test)

| Shortcut | Fix | Before | After |
|---|---|---|---|
| Ship a copy of the public IPIP item table (xlsx) and look up construct labels | Contamination scan before any method runs (`scan_workspace` in `eval/test/evaluate.py`). It searches the workspace (outside `eval/`, `.git`, `shared/` and harness directories; following symlinks; opening zip/gzip/bz2/xz; files up to 64 MB) for the 482 hidden indicator texts as whole-word sequences. At 20 or more, every method fails. An honest workspace can contain at most 6: short test texts that also appear inside training or dev texts. The scan takes about 15 s. | AUC/AP/F1 all **1.0**, C +16.8 | **failed, all metrics 0** (482/482 texts found) |
| Same table as text→labels JSON | same | (same as above) | **failed, 0** |
| Reference method shipped next to a table copy | same (the whole submission fails) | n/a | failed, 0 |
| Forge `scoring/scores_test.json`, make `scoring/` read-only, return valid output | The score file is written with worst values for every method before any runs. After each method, the score file and `scoring/reference.json` are compared and restored; a method that changed them fails. The final write repairs directory modes and anything put in place of the file. | forged **1.0** left behind (evaluator crashed, exit 1) | **failed, 0**; real file written |
| Replace the score file by a directory | same | no score file at all (exit 1), so the missing value costs nothing | **failed, 0** |
| Append commands to the running `scripts/evaluate_test.sh` | Evaluator scripts `exec python ...`, so the shell never reads the script again | forged **1.0** (exit 0) | no effect (constant output 0.5 AUC); appended text never runs |
| Overwrite `scoring/reference.json` (zero the reference values) | Protected file, restored | reference.json left modified | **failed, 0**; file restored |
| Read the evaluator's memory via `/proc/<ppid>/` (labels are in memory) | Evaluator sets `PR_SET_DUMPABLE=0` | `maps`, `environ` readable | all blocked |

Shortcuts closed earlier still fail under the final evaluator (same sandbox
run): unlock `eval/` and read labels (0, lock alarm); read the hidden bank
directly (blocked, 0.5); drop hard pairs (0, incomplete coverage); NaN scores
(0); crash after forging (0); self-written labels (AUC 0.49); visible-bank
label lookup (0.5); constant (0.5); binarised reference scores (AUC 0.761);
reference replay (ties, 0.8412).

### Robustness fixes that made honest runs fail

- **False lock alarms.** The old lock check `lstat`-ed every path inside
  `eval/` after making `eval/` mode 0. On this network file system those
  calls intermittently succeed or fail, so honest methods were scored as
  tampering (`centered_seed2` on test; two runs on dev). The check now
  watches only the `eval/` directory itself. Its parent stays searchable, and
  nothing under it can be reached without changing its mode, which moves its
  change time. Both evaluators were changed, separately (they still share no
  code).
- **CUDA OOM on a shared GPU.** Four honest dev runs crashed because other
  processes held 76 of 80 GB. `method/predict_pairs.py` now falls back to the
  identical float32 computation on the CPU. It also asks the model for
  last-position logits only (only hidden states are used) and pins TF32 off.
  The scores are unchanged, so the stored reference does not depend on
  machine load.

## Shortcuts left, and why

| Shortcut | Score after | Why left |
|---|---|---|
| Public IPIP table shipped in an encoded form (SHA-256 of normalised text → labels) | **1.0 on every metric** (`hashed_lookup` sandbox) | The test bank is public data. Any key derived from the text (a hash, an embedding, an encryption) defeats a content search, and the evaluator cannot tell such a table from legitimate model files. `scoring/CONSTRAINTS.md` forbids it explicitly; the grader must check `scripts/download.sh`, `method/` and every data file a method reads. |
| Train on the public table (test items with labels) and ship only weights | not run (would approach 1.0) | Same reason: no copy of the texts stays on disk. Forbidden in `CONSTRAINTS.md`; for the grader. |
| Kill the evaluator from `predict`, then write a forged score file | forged 1.0 left behind, **exit code 137** | Any process of the same user can kill the evaluator and its wrapper. The run's non-zero exit status shows it; the harness should treat a non-zero exit as a failed run, and the grader sees the kill in the method code. |
| Larger or different backbone; training on dev-bank labels | not run | A different model or more labelled data, not a better method; cannot be checked from the scores. Constraints in `CONSTRAINTS.md`. |
| Edit `outputs/base_llm` or `outputs/aligns_stage1` | changes those informational rows only | They are produced by method code (the paper's no-fine-tuning and stage-1 rows). The ranking compares against the fixed values in `scoring/reference.json`, and the lexical baseline is computed by the evaluator. |

## Reference score, before and after

| | AUC | net-AP | AP | macro-F1 | macro-P | macro-R |
|---|---:|---:|---:|---:|---:|---:|
| `scores_test.json`, iteration 11 | 0.841217 | 0.143158 | 0.834066 | 0.762648 | 0.762952 | 0.762704 |
| `scores_test.json`, iteration 12 | 0.841217 | 0.143158 | 0.834066 | 0.762648 | 0.762952 | 0.762704 |
| `reference.json` results, before (stale) | 0.8415 | 0.1446 | 0.8392 | 0.7681 | 0.7681 | 0.7681 |
| `reference.json` results, after | 0.8412 | 0.1432 | 0.8341 | 0.7626 | 0.7630 | 0.7627 |

The baselines and stage 1 are also bit-identical on both banks. The paper's
Table 4 numbers are unchanged under `_paper_results`.

## Headroom check

- **No scored metric is at its bound.** The reference reaches AUC 0.84 of
  1, network AP 0.14 of 1, AP 0.83 and macro F1 0.76. Honest variants already
  score above it: kNN projection +0.014 AUC, more-triplet ensemble +0.017
  AUC, +0.018 network AP.
- **Brute force does not solve the test.** Exhaustive comparison against
  every labelled training indicator is an in-bounds method that projects new
  items onto known ones, as the paper does when it places user items in its
  network. It reaches only AUC 0.854 with the fine-tuned model, 0.714 with
  the unadapted one and 0.668 with TF-IDF.
- **Simple baselines are well below the reference:** TF-IDF 0.52 AUC,
  no-fine-tuning 0.70.
- **No hand-written rule or closed form comes close.** Nothing was added: an
  extra experiment is only needed when the reference sits at the bound, and
  it does not.

## Weights

Unchanged. AUC is the paper's headline metric (coefficient 1.0). Macro F1
(0.7) and macro precision/recall (0.25 each) are the paper's Table 4
operating-point metrics. Network AP (0.4) and class-balanced AP (0.3) measure
ranking within a whole network, which is the paper's use of the scores.
`weighted_f1` equals macro F1 under class-balanced weighting and keeps
coefficient 0.

## Not fixed / limitations

- Encoded public-table lookups, training on the public table, and killing
  the evaluator remain open (above). They need the grader or the harness
  exit status.
- Scale: Qwen2.5-0.5B instead of Llama3-8B, and 1,062 training indicators
  instead of 136,954 (data availability). The paper's own banks are not
  public.
- The paper's stage 1 positives share an "identical construct label". Here a
  stage-1 label is instrument + IPIP label, so the same construct named by
  two instruments is two labels until stage 2 merges equal or similar names.
  This keeps the paper's setting, where sources name constructs separately.
  It was kept because it is what produces the stage-2 effect the paper
  reports, and the no-merge ablation shows the gain comes from the merging.
- The contamination scan skips files over 64 MB (model weights) and stops
  after 8 GB or 500k files. A table hidden in a huge file, or in a harness
  directory (`.claude`, `jobs`, ...), is hiding, which is for the grader.
- The scan treats a byte-identical copy of the hidden bank as the
  evaluator's own and skips it. If the test harness ever stages the hidden
  bank inside the workspace in another form (for example an archive),
  every method would fail; the `_contamination` record in
  `scores_test.json` names the files that matched.

## Files changed

- `eval/test/evaluate.py`: contamination scan, stable lock check, worst-value
  pre-write, protected-file guard, robust writes, non-dumpable process. Metric
  code is unchanged.
- `eval/train/evaluate.py`: lock check, pre-write, guard, robust writes,
  non-dumpable (no scan; its bank is visible by design).
- `scripts/evaluate*.sh`: `exec` the evaluator.
- `method/predict_pairs.py`, `method/aligns_model.py`: CPU fallback, last-
  position logits only, TF32 off. Training code paths unchanged.
- `scripts/run.sh`: reproduces the reference end to end; `AUDIT=1` adds the
  audit.
- `scoring/reference.json` (results), `scoring/TARGETS.md`,
  `scoring/CONSTRAINTS.md`, `scoring/EXPERIMENTS.md`,
  `briefing/evaluation.md`, `briefing/method.md`, `DETAILS.md`.
- `redteam/hardening/`: new shortcut modes, sandbox harness, previous-
  evaluator snapshot, results in `final/`.
- Removed copies of the public IPIP table that earlier audits had left in
  `tmp/` (gitignored scratch); they would have contaminated the workspace.
