---
citekey: endo2025feather
title: "Feather the Throttle: Revisiting Visual Token Pruning for Vision-Language Model Acceleration"
authors: "Endo, Mark; Wang, Xiaohan; Yeung-Levy, Serena"
year: 2025
venue: "ICCV 2025 (stated in the arXiv comments field)"
arxiv: "2412.13180"
doi: ""
tags: [pruning, localization, early-layer, position-bias]
read_status: skimmed
code: ""
---

# Early-layer pruning fails at localisation

**One-line:** FastV-style pruning after an early layer loses most localisation performance, which the authors
trace to a rotary-embedding bias toward tokens at the bottom of the image.

## What they did (read: passages of sections 1 to 3.3 of the arXiv PDF)
- A VLM with a Llama 2 7B language model. FastV with K = 3 and pruning ratios 0.25 to 0.9.

## Results that matter to us
- Dropping 75 % of tokens: relative drops of 88.9 % on RefCOCO and 42.0 % on TextVQA, small on most other tasks.
- FEATHER: a criterion without the positional bias, uniform sampling for coverage, and two-stage pruning.

## Relevance
- Anticipates our RefCOCO loss under FastV. Our TextVQA result (no loss at 25 % kept) differs.
