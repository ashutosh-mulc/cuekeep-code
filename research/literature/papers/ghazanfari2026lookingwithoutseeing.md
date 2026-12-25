---
citekey: ghazanfari2026lookingwithoutseeing
title: "Looking Without Seeing: Visual Grounding Is Frozen at the Prompt in Vision-Language Models"
authors: "Ghazanfari, Mahyar; Heidari Sorkhehdizaj, Milad; Wei, Peng"
year: 2026
venue: "arXiv preprint (v2; first posted 11 Dec 2026). The arXiv comment says accepted at AAAI 2027"
arxiv: "2612.18988"
doi: ""
tags: [visual-reliance, generation-time, attention-knockout, closest-work]
read_status: skimmed
code: "https://github.com/Mahyar-GH79/looking-without-seeing (linked from arXiv, not checked)"
---

# Is the image needed after the prompt?

**One-line:** in ten non-thinking VLMs, hiding the image from generated tokens costs little on multiple-choice benchmarks.

## Results that matter to us (searched in the PDF text, not read end to end)
- The mask is our `img-0`. Pooled cost over eight small models: MMStar 2.9 points, MathVista (multiple choice) 3.3, MMMU 0.3.
- 87 % of the image's gain is secured when only the prompt sees the image.
- Chain-of-thought changes accuracy by -2.9 points on average. Output cap 768 tokens.
- The remaining cost sits in the categories that need multi-step reasoning. Longer chains cost less, not more.
- Limitations: reinforcement-tuned reasoning models "may behave differently". Pruning methods are not evaluated.

## Relevance
- Our thinking models lose 35 (8B, E026) and 46 points (4B, E013) under the same mask on MathVerse.
- Model and benchmark both differ. E028 separates them.
