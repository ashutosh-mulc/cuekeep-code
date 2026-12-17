---
citekey: alvar2025divprune
title: "DivPrune: Diversity-based Visual Token Pruning for Large Multimodal Models"
authors: "Alvar, Saeed Ranjbar; Singh, Gursimran; Akbari, Mohammad; Zhang, Yong"
year: 2025
venue: "CVPR 2025 (arXiv comments: \"Accepted to CVPR 2025\")"
arxiv: "2503.02175"
doi: ""
tags: [token-pruning, diversity, baseline, where-vs-what]
read_status: skimmed
code: "https://github.com/vbdi/divprune (license not checked; no code copied)"
---

# DivPrune: keep the most diverse visual tokens

**One-line:** visual-token pruning as a max-min diversity problem. It keeps the subset whose closest pair is as
far apart as possible (cosine distance), so the kept tokens spread over the image instead of clustering where
attention is high.

## What they did (read from arXiv v2 HTML and the abstract page, 2026-12-17)
- Distance: d = 1 − cosine similarity between visual tokens, computed once as a matrix. ℓ1 and ℓ2 are
  comparable in their ablation; cosine is the default.
- Algorithm 1, greedy:
  - The first token is the one whose distance to its nearest other token is largest.
  - Then, repeatedly, add the remaining token farthest from the kept set (its distance to its nearest kept
    token).
  - Stop at the target count.
- Features: the projected visual tokens (the LLM-space vectors; inferred, since the paper does not name the
  exact point).
- Where: before the first decoder layer ("Layer 0"). Pruning at layers 1–3 scored lower.

## Use here
- The diversity selection in G20 (E019, `divprune`), written from the paper (`cuekeep.conditions.masking.divprune_keep`).
- To compare selection at equal depth and budget, it is masked from layer 2, as FastV is, not removed before
  the LLM. `k_layer: 0` gives the published placement.
- A test checks it against a plain-Python greedy max-min.
