---
citekey: xu2026visionpulse
title: "VisionPulse: Dynamic Visual Sparsity for Efficient Multimodal Reasoning"
authors: "Xu, Hengbo; Jin, Shengjie; Ma, Yanbiao; Lu, Zhiwu"
year: 2026
venue: "ICML 2026 (PMLR 306)"
arxiv: "2605.31457"
doi: ""
tags: [visual-token-pruning, decoding, thinking-model, qwen3-vl, closest-work]
read_status: read
code: "none linked from the paper or the proceedings page (checked 2026-12-26)"
---

# VisionPulse: dynamic visual sparsity during reasoning

**One-line:** the image tokens that a thinking model uses change from step to step, so VisionPulse chooses them again at
every decoding step, with a budget set by the share of attention that falls on the image.

Read 2026-12-26 from the PMLR camera ready (Sections 3 to 5, the tables and Appendices A and B). The arXiv version has
the same text.

## Mechanism
- **Score** (Sec. 4.2, Eq. 2): the attention probability from the current token's query to each image token at an anchor
  layer, averaged over heads. "we follow FastV (Chen et al., 2024b) for importance estimation but recompute it at every
  decoding step t."
- **Where** (Sec. 4.2 and 5.1): "we compute the importance scores at layer la and start pruning from la." FastV uses
  la = 17 and VisionPulse prunes "at the same layer".
- **Budget** (Sec. 4.3, Eqs. 5 to 7): the softmax of the logits divided by a temperature below 1 gives the share of
  attention on the image for each head. The budget is the largest share over heads times the number of image tokens.
  "For budgeting, we adopt the head-max variant".
- **Settings** (Sec. 5.2, App. B.1): the count is clamped to 5 to 10 % of the image tokens with temperature 0.4, or to
  1 to 5 % with temperature 0.1. Decoding uses temperature 0.7 and at most 16,384 tokens.
- **Prompt** (App. A.3): pruning is "during decoding rather than at the prefill stage".
- Not stated: the handling of the KV cache, top-p and top-k, the rounding of the budget, and whether layer 17 counts
  from 0.

## Results that matter to us
- Table 1, Qwen3-VL-4B-Thinking, average over seven benchmarks (accuracy, generated tokens): full 72.68 and 1,687.
  At most 10 %: FastV 38.09 and 2,753, VisionPulse 72.69 and 1,480. At most 5 %: FastV 35.69 and 2,187, VisionPulse 71.35
  and 1,499.
- Table 1, ChartQA: full 77.12 and 510.0. At most 10 %: FastV 16.28 and 1,485.5, VisionPulse 76.72 and 422.9. At most
  5 %: FastV 12.88 and 1,207.3, VisionPulse 75.16 and 510.0 (the length is printed equal to the full model's).
- The seven benchmarks are CharXiv RQ, InfoVQA, ChartQA, MMStar, RealWorldQA, MMVet and MIA-Bench. **MathVerse is not
  among them.** Four of the seven use GPT-4o or GPT-4o-mini as a judge (App. B.2).
- Table 2 (ablation at 5 % or less, three benchmarks): choosing again at every step with a fixed 5 % budget scores 75.16,
  against 75.54 with the changing budget (1.9 % of tokens on average) and 51.14 for FastV. So most of the reported gain over FastV does not come from the
  changing budget.
- Table 3: Qwen3-VL-Thinking 8B and InternVL-3.5-Thinking 4B, on RealWorldQA and MIA-Bench.
- Sec. 5.7: up to 1.30 times speedup with a sparse attention.

## Overlap with CueKeep / how we differ
- **It says static pruning hurts thinking models.** Our FastV results agree in direction. It reports that choosing
  again at every step removes the loss.
- **Two changes at once against FastV.** VisionPulse chooses again at every step and it leaves the prompt unpruned. No
  experiment in the paper separates the two. E030 does.
- **No test on MathVerse, and no condition that hides the image.** Its long traces are on CharXiv RQ (chart reasoning,
  4,068 tokens on average for the full model), where VisionPulse scores 47.30 at 10 % and 45.20 at 5 % against 47.60
  (Table 1). Its ChartQA traces average about 500 tokens.
- **No test of when the image is needed.** The motivation rests on attention, not on hiding the image.

## Baseline implications
- We reimplement it ([decisions/0019](../../decisions/0019-reimplement-visionpulse.md)) and check it on ChartQA first
  (E029).
