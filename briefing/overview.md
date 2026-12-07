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
