---
citekey: wu2024dyvte
title: "Accelerating Multimodal Large Language Models via Dynamic Visual-Token Exit and the Empirical Findings"
authors: ["Wu, Qiong", "Lin, Wenhao", "Zhou, Yiyi", "Ye, Weihao", "Zeng, Zhanpeng", "Sun, Xiaoshuai", "Ji, Rongrong"]
year: 2024
venue: "arXiv preprint (v1 29 Nov 2024, v2 25 Jul 2025); NeurIPS 2025 claimed elsewhere, not confirmed"
arxiv: "2411.19628"
doi: ""
tags: [visual-token-exit, layer-wise]
read_status: skimmed
code: ""
---

# DyVTE: dynamic visual-token exit

**One-line:** a hyper-network decides after which layer all visual tokens can be removed (layer-wise,
within a forward pass), trained with output-agreement labels.

## Relevance
- The axis is layers, not decoding steps (abstract; Sec. 4.1). Their removal experiments are causal
  in kind (accuracy when visual tokens are removed after a layer), which is a design precedent for
  intervention-based analysis.
- Models: EAGLE-X5 7B, VILA 7B, InternVL 7B, LLaVA-1.5 7B/13B (Sec. 5.2). No thinking models.
