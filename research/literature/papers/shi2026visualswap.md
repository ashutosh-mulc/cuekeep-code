---
citekey: shi2026visualswap
title: "Are VLMs Seeing or Just Saying? Uncovering the Illusion of Visual Re-examination"
authors: "Shi, Chufan; Yang, Cheng; Wu, Yaokang; Jin, Linghao; Shui, Bo; Berg-Kirkpatrick, Taylor; Ma, Xuezhe"
year: 2026
venue: "ICML 2026 (arXiv comment: 'ICML 2026 Oral'); arXiv v2, 26 May 2026"
arxiv: "2605.15864"
doi: ""
tags: [visual-reliance, thinking-models, faithfulness, counterfactual-image, closest-work]
read_status: skimmed
code: "project page https://visualswap.github.io/ (not checked)"
---

# VisualSwap: thinking VLMs say they re-check the image but don't

**One-line:** mid-reasoning, the image is swapped for a similar one with a different answer, and a
reflection cue is added ("Wait, let me check the image again"). Models mostly keep following their own
text, and thinking models do so about 3× more than instruct models.

## What they did (read from arXiv v2: first part verbatim; later sections from a summary)
- Models: Qwen3-VL-8B, 32B, 30B-A3B and 235B-A22B; ERNIE-4.5-VL-28B-A3B; Kimi-VL-A3B (Instruct and
  Thinking); plus 7B models. 15 models in all.
- Benchmark: VS-Bench, 800 image pairs drawn equally (200 each) from MathVista, MathVerse
  (Vision-Dominant), MathVision and MMMU-Pro.
- The swap re-prefills the context; no KV edits.
- Chain truncation keeps 0/25/50/75/100 % of the first reasoning (summary).

## Results that matter to us
- Qwen3-VL-235B-Thinking: 88.8 % → 34.1 % after the swap.
- Averages: Qwen3-VL-32B drops 17.9 points (Instruct) vs 48.3 (Thinking).
- Keeping more of the earlier chain makes it worse (summary).
- "User instructions substantially elevate attention to visual tokens, whereas self-reflection does
  not." A new user turn asking the model to look again mostly restores accuracy.
- Doubling image attention during reflection helps (8B-Thinking 36.6 → 54.8; summary).

## Relevance
- **Strong outside evidence for QB:** late "looking back" in a thinking trace is mostly not real use of
  the image. This fits E013 (late masks are lost in noise).
- **Design idea:** a counterfactual swap gives a directional measure (does the answer follow the new
  image?), which beats "answer changed" against our 13 % rerun floor (Q25). VS-Bench has 200 MathVerse
  Vision-Dominant pairs, if released.
- **Not covered:** layers, decoding-time pruning (DSTP is not cited), and the "cache" of visual
  information in text.
