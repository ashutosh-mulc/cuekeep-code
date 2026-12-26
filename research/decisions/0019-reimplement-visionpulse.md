# 0019: compare with VisionPulse, reimplemented from the paper

- **Date:** 2026-12-26
- **Status:** proposed. The human asked for the comparison and for the papers to be followed as closely as possible.
  The choices below have not been reviewed by the human yet.

## Context

The draft tests one pruning method from 2024, FastV. The human judged that this makes the paper look out of date.
A newer method has to meet three conditions here. It must run on a thinking model, it must be reproducible without
training, and it must change something during decoding, which FastV does not.

VisionPulse (Xu, Jin, Ma and Lu, ICML 2026, arXiv 2605.31457) meets all three. It chooses the image tokens again at
every decoding step and it reports its main results on Qwen3-VL-4B-Thinking. Neither the paper nor its proceedings
page links any code (checked 2026-12-26), so we reimplement it.

## Options considered

1. **VisionPulse.** Training free and built on FastV's importance score. The paper leaves some choices open.
2. **ViMoD** (arXiv 2610.12060). It trains a router and a grouping module, has no released code and reports on the
   Instruct model ([note](../literature/papers/xue2026vimod.md)). A faithful reimplementation is not possible.
3. **DSTP only.** It is already in E025. It brings tokens back now and then, and does not choose the set again at
   each step.

## Decision

Reimplement the FastV form of VisionPulse (the paper calls it FastV-VP). Check it on one of the paper's own
benchmarks first (E029, ChartQA, gate G29). Only then use it on long traces (E030, MathVerse, gate G30).

G29 asks that VisionPulse stay close to the full model, and that hiding the image from the same layers cost a lot. FastV
is run there for comparison with the paper but does not decide, because our FastV masks attention and may not fall as far
as the paper's.

What the paper states, and what this repo does. Layers are counted from 0 here.

| Item | The paper | This repo |
|---|---|---|
| Token score | The attention probability from the current token's query to each image token at the anchor layer, averaged over heads (Eq. 2, Section 4.2) | The same. One softmax over all keys, without a temperature |
| Selection | Keep the top K_t tokens by that score (Eq. 3) | The same |
| Anchor layer | FastV uses layer 17, and VisionPulse is built on FastV's score and prunes at the same layer (Section 5.1) | 17, read as an index from 0. GLM-4.1V-9B has 40 layers and uses 19, the same relative depth |
| First pruned layer | "compute the importance scores at layer la and start pruning from la" (Section 4.2) | The mask starts at the anchor layer itself |
| Budget softmax | The logits divided by tau before the softmax over all keys (Eq. 6) | The same |
| Visual mass | The share of that softmax on the image tokens, taking the maximum over heads (Eq. 5 and the text after Eq. 6) | The same |
| Budget | K_t is the mass times the number of image tokens (Eq. 7) | The product is rounded to the nearest whole number. The paper does not state the rounding |
| Clamp | Between 5 % and 10 % of the image tokens for the 10 % setting, between 1 % and 5 % for the 5 % setting (Section 5.2) | The same. Each bound is rounded, and the lower one is at least 1 |
| Temperature | 0.4 for the 10 % setting and 0.1 for the 5 % setting (Appendix B.1) | The same |
| Prompt | Pruning happens during decoding and not at prefill (Appendix A.3) | The prompt sees the whole image. The first token is predicted by the last prompt position, so the first selection is made for the second token |
| KV cache | Not stated. Section 5.7 reports speedups with a sparse attention | The cache is kept and dropped tokens are masked for the current query. We make no speed or memory claim |
| FastV baseline | Prunes at layer 17 during prefill (Section 5.1) | Ranks and prunes at layer 17. Our other FastV runs rank at layer 1 and prune from layer 2 |
| Decoding | Temperature 0.7, at most 16,384 new tokens (Appendix B.1). top-p and top-k are not stated | E029 uses the same, with each model's own top-p and top-k (0.95 and 20 for Qwen, 0.6 and 2 for GLM, whose sampling is therefore close to greedy) and one seed per item shared by all conditions. E030 is greedy, as our other long trace studies are |
| Prompts and scoring | The defaults of VLMEvalKit (Appendix B.2) | E029 uses the same ChartQA prompt and decides on the kit's relaxed accuracy (commit `fb1923f`). Our usual scorer is reported beside it. For GLM only, the content of its answer box is matched |
| Data | Seven benchmarks, each evaluated with the kit (Appendix B.2) | E029 uses 100 seeded questions of ChartQA's 2,500 test questions. MathVerse is not one of the paper's benchmarks |

Choices that could matter and are not settled by the paper:

- **Layer index.** If the paper's 17 counts from 1, the anchor is our layer 16. The one rescue fixed for a failed G29
  moves the first pruned layer to 18, not the anchor, so it prunes less. Neither run tests the 1 based reading.
- **Sampling.** VLMEvalKit's entry for the Instruct model uses temperature 0.7, top-p 0.8 and top-k 20, and its entry for
  the Thinking model uses temperature 1.0, top-p 0.95 and top-k 20. The paper states 0.7 and 16,384. The Instruct entry
  also sets a presence penalty of 1.5, which the paper does not mention. We use none.
- **The figure.** Figure 2 labels the ranked scores as temperature scaled attention. Eq. 2 has no temperature. We follow
  Eq. 2.

## Consequences

- Every mention of the method must say that it is our reimplementation.
- A failed G29 means we cannot say how VisionPulse behaves on long traces. It does not show that the paper is wrong.
- Token budgets at layer 17 and at layer 2 are not comparable (Q35 in [open_questions.md](../open_questions.md)).
- Released code from the authors would replace this reimplementation.
