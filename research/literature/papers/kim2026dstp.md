---
citekey: kim2026dstp
title: "Why and When Visual Token Pruning Fails? A Study on Relevant Visual Information Shift in MLLMs Decoding"
authors: "Kim, Jiwan; Kim, Kibum; Kim, Wonjoong; Lee, Byung-Kwan; Park, Chanyoung"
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

## Algorithm details for the reimplementation (read 2026-11-26, arXiv HTML v2)
Verbatim in the text: Eq. 1, 2, 4, 5, 7; τ = 0.75 (Sec. 5.1, footnote 12); L = 20 (Sec. 5.1); "After this
duration, the initial prefill-stage set X_v^Pruned is reused" (Sec. 4.2). Read from a summary, not
verbatim: Algorithm II and appendices H, L and N.
- Eq. 1: a = Softmax(q K_vᵀ / √d) over the visual keys only. The prefill reference is the last
  instruction token, and the prefill keep set is the top-k of it (Eq. 2).
- Eq. 4–5: s_l = cos(a^Pruned_t0, a^Pruned_tl), with both softmaxes over the k retained keys. The trigger
  fires when s_l < τ.
- CPTS:
  - Score the reserved tokens with the step's query "using Eq. (4)" and concatenate with the retained scores
    (Eq. 6): a separate softmax for each set, not one over all visual tokens (re-read 2026-12-22, Sec. 4.2 and
    Algorithm II line 17). Take the top-k of that and form the union with the prefill set (Eq. 7, k ≤ k* ≤ 2k).
  - Keep the union for L steps, then revert to the prefill set. Fig. 6(b): the set chosen at step l is first used at
    step l+1 (checked against the figure and Algorithm II on 2026-12-23).
  - Detection only runs when the window is closed (Algorithm II, from the summary).
- The same tokens are used in all layers (Appendix N). FastV prunes "at the second layer" (Appendix H).
  Decoding is greedy with max_new_tokens 4,096 (Appendix H). The hardware is an L40S.
- Not stated: which layer produces the attention vectors, head aggregation, and whether pruned KV is
  kept or deleted. Our choices are in decisions/0008.
- Table 3 ablation (Qwen3-VL, MathVerse / MMMU-Pro): random trigger 37.69 / 22.36; running-average
  trigger 51.51 / 27.68; CPTS 52.54 / 30.52. Appendix F: without reversion, 44.04 / 22.03.
