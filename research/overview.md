# Overview: do thinking VLMs re-read the image?

_Last updated: 2026-11-26 · Direction set by [decisions/0007](decisions/0007-pivot-to-analysis-paper.md) ·
The earlier paging direction is archived at [archive/overview_v1_paging.md](archive/overview_v1_paging.md)._

> **2026-11-26 (later), the human's go/no-go plan:** first decide cheaply whether *pruning breaks the visual
> evidence a reasoning step depends on, and nothing detects it* is real and measurable: gates G11–G13
> ([experiment_design_gates_v3.md](experiment_design_gates_v3.md), [decisions/0008](decisions/0008-pruning-faithfulness-gates.md)).
> This tests the premise of RQ3 below before RQ1/RQ2's probes are built.

**Target:** an analysis and faithfulness paper (ACL / EMNLP style; confirm the submission cycle).
**Model:** Qwen3-VL-4B-Thinking. **Status:** plan written, awaiting approval; no results yet.

## Problem

Thinking VLMs reason over an image for hundreds to thousands of tokens. Visual-token pruning work
increasingly assumes that what matters during decoding can be read off attention. DSTP (Kim et al.,
arXiv 2604.12358), for example, detects a "relevant visual information shift" as a drop in cosine
similarity between each decode step's attention over visual tokens and the prefill attention, and
re-admits tokens accordingly. That evidence is correlational. No paper we have read (checked
2026-11-26; see [literature/surveys/2026-11-26-literature-check.md](literature/surveys/2026-11-26-literature-check.md))
asks the causal question at each decoding step: **when the model's attention moves to an image
region, does its next prediction actually start to depend on that region?** And when a needed
region is no longer available, what does the model do?

## Research questions

- **RQ1 (attention vs reliance).** At each decode step, how well does attention to an image area
  predict the causal effect of hiding that area on the next-token distribution?
- **RQ2 (re-reading vs absorption).** Once the model has used an evidence region, is that evidence
  carried forward in the text stream, or must it be re-read? Measured as the accuracy of the final
  answer when the ground-truth evidence region is hidden from decode step t onwards, as a function of t.
- **RQ3 (causes vs exposes).** When pruning makes a thinking VLM fail, does it destroy evidence the
  model was relying on, or expose an existing weakness (low reliance on the evidence even without
  pruning)? And when the evidence is gone, does the model hedge, re-look, or answer confidently
  wrong (faithfulness)?

## Hypotheses (directional, pre-registered in the experiments)

- **H0 (premise):** decoding steps materially depend on vision: hiding all visual tokens from a single
  step's query changes the next-token distribution (KL ≥ 0.1 nats) at a non-trivial fraction of
  steps, including late in the trace.
- **H1:** attention is a weak guide to reliance: across image areas, the per-step rank correlation
  between attention share and causal effect is moderate at best, and the top-attended area is often
  not the area the step relies on most.
- **H2:** hiding the evidence region early hurts much more than hiding it late; after the model has
  first relied on it, much of the evidence is carried in the text stream (absorption), so late
  removal costs little.
- **H3:** under pruning, wrong answers are mostly confident wrong answers (few hedges or re-look
  attempts), and pruning failures concentrate on samples whose clean-run reliance on the evidence
  region was high.

Each can fail. A failed H1 (attention is a good proxy) is itself publishable as support for
attention-based dynamic pruning; the plan treats it as a fork, not a dead end.

## Why this is defensible against close work

- DSTP and attention-structure hallucination detectors (e.g. Cao et al., arXiv 2605.11559) measure
  attention, not effect. We intervene: we hide one area from one query and measure the change.
- Layer-wise analyses (VisiPruner, DyVTE) study where in the network visual information flows, inside
  a forward pass. Our axis is decoding time, across a long reasoning trace.
- Ground-truth evidence boxes (ScreenSpot-Pro) let us ask whether reliance lands on the *right* region,
  which no paper we read does.

## Tools (from the earlier direction, reused)

Teacher-forced capture (`analysis/capture.py`; reproduces greedy decoding exactly), the masked-attention
hook pattern (`sim/paged_sim.py`), loaders with a fixed dev / test split, the run tracker and the gate
ledger. New: a per-step intervention probe on the KV cache, and evidence-region masking during
free-running generation (to be built once the plan is approved).
