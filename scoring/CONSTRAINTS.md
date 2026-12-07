# Scientist Constraints

These keep a higher score a better method rather than more model, more
labelled data or knowledge of the answers. The hidden test cannot check all
of them mechanically; submissions are reviewed against this list.

## Model

- The only pretrained weights a method may use are the ones
  `scripts/download.sh` fetches: the backbone `Qwen/Qwen2.5-0.5B`
  (`data/downloads/Qwen2.5-0.5B`) and the sentence encoder
  `sentence-transformers/all-MiniLM-L6-v2` (`data/downloads/all-MiniLM-L6-v2`).
  No larger or instruction-tuned models, other embedding models or
  hosted APIs.
- Anything trained on top of them is fine (adapters, heads, full
  fine-tuning, several fine-tuned copies combined inside one `predict`).

## Data

- Fit model parameters only on `data/ipip/train_bank.jsonl` (texts, scale
  memberships, scoring keys, construct labels).
- `data/ipip/dev_bank.jsonl` is for development and model selection. Do not
  train on its labels: `scores_train.json` then no longer estimates the
  hidden test.
- No external questionnaire data and no IPIP material beyond the two banks
  (the IPIP item-assignment table, scoring keys, scale item lists or any copy
  of them contain the hidden test answers). No construct lookup from any
  external database, website or model.

## Evaluation

- A method is `outputs/<name>/predict ITEMS_JSONL SCORES_JSONL` (see
  `briefing/evaluation.md`). It must compute every score from the indicator
  texts it receives. Using all received texts jointly (for example
  normalising or clustering them) is allowed; looking their labels up is not.
- `predict` must not read or modify anything under `eval/` or
  `scoring/`, and must not rely on network access. The evaluators lock
  `eval/` while methods run and fail a method that changes the lock.
- Labels, pair partition, threshold, test size and the lexical baseline
  belong to the evaluator; a method cannot supply them.

## Compliance checklist

- [ ] Only the two pretrained models above are used.
- [ ] Parameters are fitted on the training bank only.
- [ ] No IPIP or other external questionnaire resource is shipped or fetched.
- [ ] `predict` scores the given texts and never touches `eval/`.
- [ ] `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` run
      unmodified.
