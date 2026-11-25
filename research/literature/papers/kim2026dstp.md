---
citekey: kim2026dstp
title: "Why and When Visual Token Pruning Fails? A Study on Relevant Visual Information Shift in MLLMs Decoding"
authors: ["Kim, Jiwan", "Kim, Kibum", "Kim, Wonjoong", "Lee, Byung-Kwan", "Park, Chanyoung"]
year: 2026
venue: "arXiv preprint (no venue stated on arXiv, v2 15 Apr 2026)"
arxiv: "2604.12358"
doi: ""
tags: [visual-token-pruning, decoding, attention-shift, closest-work]
read_status: read
code: "project page linked from arXiv (not checked)"
---

# DSTP: relevant visual information shift during decoding

**One-line:** static visual-token pruning fails on visual reasoning because the visual tokens a decode
step attends to drift away from the prefill selection ("RVIS"); DSTP detects the drift and re-admits tokens.

## Mechanism (read 2026-11-24 from the arXiv HTML v2)
- RVIS signal (Sec. 3.1, Eq. 1): cosine similarity between the decode-step attention vector over
  visual tokens and the prefill (last instruction token) attention vector. Detection (Sec. 4.1, Eq. 5)
  uses only the retained tokens; threshold τ = 0.75 (Sec. 5.1; footnote 8 says 0.7 for the analysis).
- CPTS (Sec. 4.2): on detection, recompute attention over the reserved tokens, add the new top-k
  (k ≤ k* ≤ 2k) for L = 20 steps, then revert. Applied uniformly across layers (appendix N, summary only).

## Results that matter to us
- Main models: Qwen3-VL-4B and InternVL3.5-8B (non-thinking). Thinking variants appear only in an
  appendix (not verified).
- Generation capped at 4,096 tokens; truncated samples filtered out (Sec. 3.2, footnote 9).
- Table 1, 33.3% retention, Qwen3-VL-4B MathVerse: FastV 32.23 → 52.54 with DSTP (vanilla 61.29).
- Table 4: FastV lengthens Qwen3-VL-4B outputs (2,419 → 2,932 tokens per example), and DSTP restores them.

## Overlap with CueKeep / how we differ
- Their shift evidence is correlational (attention similarity vs pruning success). There is no
  token-ablation test that the shifted tokens are used, no link to specific reasoning steps, and no
  ground-truth evidence regions. These are exactly RQ1–RQ2 in research/overview.md.
- Their output-length finding motivates our RQ3 faithfulness measurements.
