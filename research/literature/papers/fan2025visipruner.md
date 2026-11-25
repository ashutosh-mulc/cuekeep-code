---
citekey: fan2025visipruner
title: "VisiPruner: Decoding Discontinuous Cross-Modal Dynamics for Efficient Multimodal LLMs"
authors: ["Fan, Yingqi", "Zhao, Anhao", "Fu, Jinlan", "Tong, Junlong", "Su, Hui", "Pan, Yijie", "Zhang, Wei", "Shen, Xiaoyu"]
year: 2025
venue: "EMNLP 2025 (Proceedings, pages 18885-18902)"
arxiv: ""
doi: "10.18653/v1/2025.emnlp-main.955"
tags: [visual-token-pruning, layer-wise, information-flow]
read_status: queued
code: "github.com/EIT-NLP/VisiPruner (per the human's list; not checked)"
---

# VisiPruner: layer-wise cross-modal dynamics

**One-line (abstract):** shallow layers recognise the task, cross-modal fusion happens abruptly in
the middle layers through a few critical visual tokens, and deep layers discard vision tokens.

## Status
- Only the abstract was read (the PDF body was unreadable on 2026-11-26). The sentence "attention
  magnitude does not indicate information utility", attributed to this paper in a list we were given,
  was **not found** in what could be read. Do not cite that claim until it is checked in the PDF.
- Axis: layers within a forward pass, which complements our decoding-time axis.
