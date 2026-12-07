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
