---
citekey: sammani2026retention
title: "Rethinking Visual Token Retention in Multimodal Reasoning"
authors: "Sammani, Fawaz; Deligiannis, Nikos"
year: 2026
venue: "arXiv preprint (v1, 21 Nov 2026), no venue stated"
arxiv: "2611.28684"
doi: ""
tags: [visual-reliance, layer-wise, generation-time, token-dropping, closest-work]
read_status: skimmed
code: ""
---

# When and where long multimodal reasoning uses the image

**One-line:** on long reasoning outputs, visual attention peaks in the first few tens of generated
tokens and then falls, and visual influence sits mainly in the intermediate layers. Dropping the image
from step t on, or from a layer on, costs little up to a point.

## What they did (read from arXiv v1: abstract and first part verbatim; later sections from a summary)
- Models: Qwen3-VL-2B/4B/8B/32B, InternVL-3.5-4B/8B/38B, Molmo2-8B, with a reasoning instruction in the
  prompt. Thinking variants are not stated.
- Benchmarks: WeMath, HallusionBench, MMStar, LogicVista; video: MMVU, MVBench.
- Attention: image attention per generated token (mean over layers and heads; also the maximum), and per
  layer (maximum over heads).
- Causal drops:
  - **time:** visual KV removed from every layer at step t_drop ∈ {50, 100, 200, 300};
  - **depth:** visual tokens removed before layer L − offset.

## Results that matter to us
- WeMath, Qwen3-VL-2B (baseline 57.13):
  - time drop at t = 200 gives 56.09;
  - depth drop: the last 5 layers give 55.46, but the last 10 layers give 39.25.
- Abstract: "up to 59 %" of prompt tokens removed over generation time, and 11 % across layers, with a
  very small drop.
- They state that these drops are not an efficient inference method (no latency gain).

## Relevance
- This is the closest work to our QA/QB question, and it was published three weeks ago.
  - **Agrees with E013:** the image is needed early in generation, then much less.
  - **Answers part of QA for Qwen3-VL:** only the top few layers can give the image up cheaply.
- **Not covered:**
  - thinking models with ~3k-token traces;
  - the time × layer interaction (they drop by time and by depth separately);
  - run-to-run noise (Q25/Q26);
  - decoding-time re-selection methods (DSTP is not cited).
