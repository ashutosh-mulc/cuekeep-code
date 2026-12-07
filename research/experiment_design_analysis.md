# Experiment design: the analysis paper (gates G8–G10)

> **2026-11-26 (later): the active plan is the go/no-go gates G11–G13**
> ([experiment_design_gates_v3.md](experiment_design_gates_v3.md), [decisions/0008](decisions/0008-pruning-faithfulness-gates.md)).
> G8 and G9 are deferred; G10 is superseded by G13. Nothing below has run.
> **2026-12-03:** G6 is dropped ([decisions/0009](decisions/0009-drop-paging-focus-attention-and-dstp.md)). G8 and G9 (E007) are
> the candidate next step after G13, for the attention-vs-reliance analysis.

_Last updated: 2026-11-26 · Decision: [decisions/0007](decisions/0007-pivot-to-analysis-paper.md) ·
Framing: [overview.md](overview.md) · Ledger: [experiments/gates.yaml](../experiments/gates.yaml)_

Same principles as [experiment_design.md](experiment_design.md): the cheapest test that could kill the
idea runs first, gates are small pre-registered go / no-go checks on the fixed dev split, verdicts are
computed by code, and failed gates are results. The paging gates in that document (G2–G5, G7) are
**paused**; G6 (reference accuracy) is still needed here.

## Claim chain and kill order

The result we want: *a per-step causal map of where a thinking VLM gets visual information during
reasoning, showing how far attention misleads about it (RQ1), when evidence must be re-read (RQ2),
and what pruning does to faithfulness (RQ3).*

| # | Assumption | P(fails) | Damage if false | Cost to test | Gate |
|---|---|---|---|---|---|
| A0 | Decode steps depend on vision at a non-trivial rate, also late in the trace | medium | fatal: no decode-time story | ~30 min | G8 |
| A1 | Per-step reliance is measurable (exact intervention, clean signal) | low | fatal | same run as G8 | G8 |
| A2 | Attention and reliance diverge (H1) | medium | changes the headline, not fatal (fork) | same run | G9 |
| A3 | Hiding the ground-truth evidence region has a measurable, time-dependent effect (H2) | medium | loses RQ2 | ~1.5 h | G10 |
| A4 | Reference accuracy is near the official scores (harness sound) | low | every accuracy number is suspect | 2–4 h | G6 (existing) |

**Kill order:** G8 → G9 (same run) and G10 → main tiers → E009 (RQ3, pruning). G6 runs alongside.

## Measurement: the per-step intervention probe

For decode step t (the query at absolute position P−1+t, which predicts trace token t):
1. Feed the clean prompt and trace up to that position into the KV cache (exactly as decoding does).
2. Run the step's query once clean, and once per *area* with that area's visual tokens hidden from
   this query only, in every layer. Earlier positions keep their clean KV, so the measured change is
   the step's direct reliance on the area, not an accumulated drift.
3. Reliance = KL(clean ‖ hidden) of the next-token distribution. Attention share = the clean query's
   attention mass on the area's tokens, summed over heads, averaged over layers (also reported per
   layer band: early, middle, late).

Areas: the merged-token grid split into 4 × 4 = 16 rectangles (equal shares of rows and columns).
"All visual" (every visual token hidden) gives the upper bound for the step.

## Gates

Thresholds are first proposals set before any data. Changing one after its gate has run needs the
human and a note in decisions/0007.

| Gate | Tests | Experiment and sample | Pass | On fail | Unlocks |
|---|---|---|---|---|---|
| **G8** Decode-time reliance exists | A0, A1 | [E007](../experiments/E007-attention-vs-reliance/) gate: 8 ScreenSpot-Pro (GUI-click prompt) + 8 MathVista, dev; 32 steps spread over each trace | (1) on ≥ 1 dataset, the median over samples of the fraction of steps with all-visual KL ≥ 0.1 is ≥ 0.10; (2) on that dataset, at least a third of those steps are in the second half of the trace; (3) the probe's clean pass reproduces the trace's own next-token distribution (max KL ≤ 1e-3) | (3) fails: the probe is wrong; fix. (1) or (2) fails: (human). Decode-time vision is rare, so the story moves to prefill absorption | G9, G10, E007 main |
| **G9** Attention vs reliance | A2 | same run | On ≥ 1 dataset, over steps with all-visual KL ≥ 0.1: median per-step Spearman ρ (attention share vs reliance, 16 areas) ≤ 0.6, **or** top-area agreement ≤ 0.5 | Not a dead end: attention tracks reliance well. Record it, and (human) decides whether the headline becomes RQ2/RQ3 | E007 main |
| **G10** Evidence timing | A3 | [E008](../experiments/E008-evidence-timing/) gate: ScreenSpot-Pro dev; the first 20 samples the clean model answers correctly (from up to 60 dev samples). Hide the ground-truth box (plus one cell of margin) from: the whole response (*never seen after the image*), decode step 0, and 25 / 50 / 75 % of the clean trace; control: a same-size random area | (1) hiding the evidence for the whole response drops click accuracy by ≥ 30 points more than the control; (2) every condition finishes for ≥ 18 of 20 samples | (1) fails: check the box-to-token mapping on 3 samples by drawing it; if the mapping is right, (human): the model does not need the target region, so RQ2 needs a different benchmark | E008 main |

Why these measures: G8/G9 use KL under exact interventions, which has no sampling noise. G10 uses
accuracy on 20 samples. That is noisy (SE ≈ 10 points), so its threshold is large and only checks
that the intervention matters; the timing curve itself is measured on the main tier.

## Main tiers (held)

| Experiment | Requires | Sample | Paper output |
|---|---|---|---|
| E007 main | G8, G9 | 30 + 30 test samples, 64 steps, layer bands | RQ1 figure: attention vs reliance over decoding; divergence statistics |
| E008 main | G10 | ScreenSpot-Pro test, 100 clean-correct samples; + trace annotations (hedge / re-look / confident wrong) | RQ2 figure: accuracy vs removal time; faithfulness breakdown |
| E009 (RQ3) | G8, G10, G6 | MathVista + ScreenSpot-Pro, 150 + 150; pruning methods: prune-once (FastV-style), DSTP-style attention re-admission, reliance-oracle | Paired analysis: which failures pruning causes vs exposes; answer-type breakdown |

## Cost (estimates; recompute from G8's timings)

| Run | GPU-hours |
|---|---|
| E007 gate (G8 + G9) | ~0.75 (16 traces of ~1–2k tokens, plus ~550 single-step probes each) |
| E008 gate (G10) | ~1.5 (≤ 60 clean generations, then 20 × 6 partial continuations) |
| E002 gate (G6, existing) | 2–4 |
| E007 main + E008 main | ~6–10 |

## Engineering (built after this plan is approved)

1. `HideTokens` attention hook: hides a set of key positions from the queries at chosen positions,
   in prefill-with-cache and single-token decode (generalises the capture / simulation wrappers).
2. Per-step probe on the KV cache (`DynamicCache` crop after each hidden variant), checked on the tiny
   model against a full teacher-forced pass.
3. Evidence-box → token mapping for ScreenSpot-Pro, from `img_size` and the merged grid; drawn on 3
   samples as a check.
4. Free-running continuation from a clean prefix with evidence hidden.
