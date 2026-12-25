---
citekey: ramazzina2025fewereyes
title: "Reasoning with Fewer Eyes: Efficient Visual Token Withdrawal for Multimodal Reasoning"
authors: "Ramazzina, Andrea; Haab, Tobias; Fitzek, David; Gasperini, Stefano; Uhrig, Jonas; Bijelic, Mario"
year: 2025
venue: "NeurIPS 2025 Workshop: The First Workshop on Efficient Reasoning (poster)"
arxiv: ""
doi: ""
tags: [visual-reliance, generation-time, token-dropping, thinking-model, closest-work]
read_status: skimmed
code: ""
---

# Removing all vision tokens after M generated tokens

**One-line:** withdrawing every vision token after the first few hundred generated tokens costs a few points.

## What they did (read: abstract page and the method and results passages of the PDF)
- Kimi-VL-A3B-Thinking (and LLaVA-CoT) on MathVerse and WeMath. All vision tokens removed after M tokens or
  after the end-of-reasoning token, whichever comes first (Eq. 2, read 2026-12-23).

## Results that matter to us
- Kimi-VL, MathVerse: full 70.27, M = 500 67.61, M = 750 67.66.

## Relevance
- Same kind of intervention as our "hide from t", answer-level only, on a thinking model.
- URL: https://neurips.cc/virtual/2025/loc/san-diego/126744
