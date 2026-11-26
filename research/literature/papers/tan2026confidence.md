---
citekey: tan2026confidence
title: "Confidence under Visual Token Pruning: Removed Evidence and Risk-Controlled Token Budgets for MLLMs"
authors: "Tan, Kaizhen; Feng, Yang; Du, Heqing; Hong, Hanzhe; Tao, Siru; Xu, Xin"
year: 2026
venue: "arXiv preprint (cs.CV; v1 13 Apr 2026, v4 4 Oct 2026; no venue stated)"
arxiv: "2604.12035"
doi: ""
tags: [visual-token-pruning, calibration, removed-evidence, motivation]
read_status: skimmed
code: ""
---

# Confidence under visual-token pruning

**One-line:** pruned MLLMs stay confident when the evidence for the question has been pruned away;
the paper proposes risk-controlled token budgets.

## What it supports (checked 2026-11-26 against the arXiv HTML, v4)
- Confidence under removed evidence (abstract; Sec. 4.2; Table 6). LLaVA-1.5-7B on POPE: when the
  queried object loses all its tokens, accuracy drops from 59 % to 17 % "while confidence stays at the
  unpruned level". Across seven selectors, mean confidence is 0.82 vs 0.80 unpruned; FastV's is 0.910.
  Coverage-based selection lowers confidence more (0.87 → 0.78 in the intervention).
- Qwen2.5-VL shows the same removed-evidence pattern (Sec. 4.3): mean confidence 0.93 (7B) and 0.84
  (32B) on removed-object questions.
- No-image result (Sec. 4.3): LLaVA-1.5-7B answers 58.9 % of ScienceQA-IMG without the image vs 63.8 %
  with it. This is one model on one benchmark. The paper does not frame it as answering from priors in
  general.

## Relevance
Motivates G11 (does the benchmark need the image?) and G12 (accuracy can hide lost evidence);
decisions/0008. Not a thinking model, and no decoding-time analysis.
