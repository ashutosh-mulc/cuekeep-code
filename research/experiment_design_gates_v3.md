# Experiment design: go/no-go gates on pruning and visual evidence (G11–G13)

_Last updated: 2026-11-26 · Decision: [decisions/0008](decisions/0008-pruning-faithfulness-gates.md) ·
Ledger: [experiments/gates.yaml](../experiments/gates.yaml) · Active plan (supersedes the order in
[experiment_design_analysis.md](experiment_design_analysis.md))_

> **Status 2026-12-03.** G11 passed exactly on its threshold, with truncation flagged
> ([results.md](results.md), E010). G12 is next, then G13.
> Paging and inference optimisation are dropped ([decisions/0009](decisions/0009-drop-paging-focus-attention-and-dstp.md)).

**Goal.** Decide cheaply whether "pruning breaks the visual evidence a reasoning step depends on, and nothing
detects it" is real and measurable, before building any method. Model: Qwen3-VL-4B-Thinking only.

## Gates

Thresholds are the human's (the plan of 2026-11-26). Each experiment README holds the full pre-registration.

| Gate | Tests | Experiment and sample | Decision | Unlocks |
|---|---|---|---|---|
| **G11** (plan gate 1) | Does MathVerse need the image for this model? | [E010](../experiments/E010-no-image-control/): 100 dev problems; arms Vision Dominant (deciding) and Vision Only; full, FastV 33 %, DSTP, gray image | FastV − blank ≤ 5 points → priors: stop using MathVerse as the main testbed. ≥ 15 → the image matters. In between → report it. Any condition hitting the cap on > 15 % of items → flag it | Further MathVerse experiments |
| **G12** (plan gate 2) | Does pruning lose the specific evidence when accuracy looks fine? | [E011](../experiments/E011-counterfactual-chart-pairs/): 100 chart pairs (200 images); full, FastV 33 %, DSTP, FastV at DSTP's budget | Some pruned condition with single-image accuracy within 5 points of full and pair accuracy −10 or collapse +10 → problem confirmed. A gap with no c1 → uniform damage. No gap → revisit the framing (human) | G13 (on any gap) |
| **G13** (plan gate 3) | When in the trace does the model depend on the evidence? | [E012](../experiments/E012-evidence-mask-timing/): 30 pairs right on both images (edited image); key or random region masked from 0, 25, 50 or 75 % of the trace | Key ≤ random at 0 → fix the mapping or the task. Key at 0 > 20 % and at 0.5 < 5 % → front-loaded. At 0.5 > 10 % → spread (supports decoding-time detection) | The direction (human) |

## Order and stop points

```
G11 (MathVerse arms)        G12 (chart pairs) ──► gap? ──► G13 (mask timing)
   │                           │                      └─ no gap: revisit the framing (human)
   └─ priors: no further MathVerse experiments
```

G12 runs whatever G11 shows. G13 runs only if G12 shows a pair-accuracy or collapse gap.

## Harness (shared by the three gates)

- **Conditions.** One `--condition`, from a registry (`src/cuekeep/conditions/`): full, fastv
  (`keep_ratio`), dstp (τ 0.75, L 20), blank_image, blank_image_mean and region_mask. All are masking
  hooks on the SDPA attention function, and when they hide nothing they are bit-exact with the model
  (tested).
- **Paired design.** Every condition runs the same items in the same order, with greedy decoding,
  seed 0, the default image processing, and a token cap of 8,192.
- **Output schema.** One line per example in `results.jsonl`, plus `run_config.json` per run (see
  `conditions/runner.py`).
- **Parallel launch.** `./ck run E0xx` (`jobs` in the config; since 2026-12-08; it was `scripts/run_conditions.py`).
- **Analysis.** `./ck analyze E0xx` (or `scripts/analyze_gates.py <config>`) gives:
  - accuracy with Wilson CIs, and paired differences with bootstrap CIs;
  - discordant counts and exact McNemar p;
  - truncation and `</think>` rates, and output length;
  - each gate's verdict as `gate/*`.

## Cost (estimates; recompute from the first runs)

| Run | Wall-clock with 4 jobs |
|---|---|
| G11, one arm (4 conditions × 100, about 4.5k tokens each) | ≈ 6 h |
| G12 (3 conditions × 200 in parallel, then the matched FastV) | ≈ 6 h |
| G13 (9 conditions × 30) | ≈ 1 h |
