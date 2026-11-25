---
citekey: cao2026laplacian
title: "When Looking Is Not Enough: Visual Attention Structure Reveals Hallucination in MLLMs"
authors: ["Cao, Fanpu", "Zou, Xin", "Hu, Xuming", "Xiong, Hui"]
year: 2026
venue: "arXiv preprint (12 May 2026), no venue stated"
arxiv: "2605.11559"
doi: ""
tags: [hallucination, attention-structure, decoding]
read_status: skimmed
code: ""
---

# LaSCD: visual attention structure and hallucination

**One-line:** per decoding step, the layer-wise Laplacian energy of the last query's visual attention
signals hallucination; used for training-free contrastive decoding.

## Relevance
- Per decoding step, but attention structure only; no region masking found (Fig. 1 caption; the rest
  of the paper only from a summary). Support for "attention mass ≠ correct grounding", and a
  candidate baseline signal for RQ1.
- Models: InstructBLIP, LLaVA-1.5-7B, Qwen-VL-Chat, GLM-4V-9B. No thinking models.
