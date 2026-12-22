# Experiment design: go/no-go gates on pruning and visual evidence (G11–G21)

_Last updated: 2026-11-26 · Decision: [decisions/0008](decisions/0008-pruning-faithfulness-gates.md) ·
Ledger: [experiments/gates.yaml](../experiments/gates.yaml) · Active plan (supersedes the order in
[experiment_design_analysis.md](experiment_design_analysis.md))_

> **Status 2026-12-08.** G11 passed exactly on its threshold, with truncation flagged (E010). G12 failed
> (`no_gap`, E011: full at ceiling with ~120-token traces). The human moved the timing question to
> MathVerse as **G14 (E013)**, next on the server; G13 is held
> ([decisions/0011](decisions/0011-after-g12-timing-on-mathverse.md); [results.md](results.md)).
> Paging and inference optimisation are dropped ([decisions/0009](decisions/0009-drop-paging-focus-attention-and-dstp.md)).
>
> **2026-12-17.** The human narrowed the project to "where vs what" under visual-token pruning: G17–G21
> (E016–E020), [where_vs_what_design.md](where_vs_what_design.md), [decisions/0012](decisions/0012-where-vs-what.md).
> G15 and G16 stay pre-registered; whether they still run is the human's call.
>
> **2026-12-22.** G15, G16 and G19 failed. G20 now runs on W1 and R1 only, G21 is not run
> ([decisions/0015](decisions/0015-queue-decided-2026-12-22.md)). The table below is the original design.

**Goal.** Decide cheaply whether "pruning breaks the visual evidence a reasoning step depends on, and nothing
detects it" is real and measurable, before building any method. Model: Qwen3-VL-4B-Thinking only.

## Gates

Thresholds are the human's (the plan of 2026-11-26). Each experiment README holds the full pre-registration.

| Gate | Tests | Experiment and sample | Decision | Unlocks |
|---|---|---|---|---|
| **G11** (plan gate 1) | Does MathVerse need the image for this model? | [E010](../experiments/E010-no-image-control/): 100 dev problems; arms Vision Dominant (deciding) and Vision Only; full, FastV 33 %, DSTP, gray image | FastV − blank ≤ 5 points → priors: stop using MathVerse as the main testbed. ≥ 15 → the image matters. In between → report it. Any condition hitting the cap on > 15 % of items → flag it | Further MathVerse experiments |
| **G12** (plan gate 2) | Does pruning lose the specific evidence when accuracy looks fine? | [E011](../experiments/E011-counterfactual-chart-pairs/): 100 chart pairs (200 images); full, FastV 33 %, DSTP, FastV at DSTP's budget | Some pruned condition with single-image accuracy within 5 points of full and pair accuracy −10 or collapse +10 → problem confirmed. A gap with no c1 → uniform damage. No gap → revisit the framing (human) | G13 (on any gap) |
| **G13** (plan gate 3) | When in the trace does the model depend on the evidence? | [E012](../experiments/E012-evidence-mask-timing/): 30 pairs right on both images (edited image); key or random region masked from 0, 25, 50 or 75 % of the trace | Key ≤ random at 0 → fix the mapping or the task. Key at 0 > 20 % and at 0.5 < 5 % → front-loaded. At 0.5 > 10 % → spread (supports decoding-time detection) | The direction (human) |
| **G14** (added 2026-12-08) | When does the reasoning need the image? | [E013](../experiments/E013-mathverse-image-cutoff-timing/): the 83 MathVerse Vision Dominant problems G11's full run finished; whole image hidden from 0, 25, 50 or 75 % of G11's trace (prefill untouched); full and FastV reruns; Vision Only from 0 | From 0 > 20 % and from 0.5 < 5 % → front-loaded. From 0.5 > 10 % → spread. Otherwise intermediate. From 0 < 20 % → read Vision Only first | The direction (human); C and D analyses from its logs |
| **G15** (added 2026-12-15) | Does DSTP's detection score react when the image is hidden, within a trace? | [E014](../experiments/E014-dstp-detector-under-image-removal/): E013's step logs, no generation; 83 Vision Dominant problems × masks from 0.25/0.5/0.75; the score's change from the 128 steps before t to the 128 after, masked vs E013's unmasked rerun at the same t | On `rvis_cos/1`: AUROC ≥ 0.70 with the paired CI above 0 → reacts (pass). ≤ 0.30 with the CI below 0 → reacts_opposite. Within 0.10 of 0.5 → no_reaction. Otherwise weak | A need-specific test or roadmap D; a DSTP-detector main tier (human) |
| **G16** (added 2026-12-17) | When (decode step) and where (layers) does the model need the image, given its own text? Where does DSTP's repair of FastV come from? | [E015](../experiments/E015-image-need-by-step-and-layer/): teacher-forced passes over E013's 83 unmasked Vision Dominant traces; image hidden from t ∈ {0…1,024, answer} in 6 layer sets; FastV, DSTP replayed, DSTP early/late/random-timing, FastV at DSTP's budget, whole-image-for-N-steps schedules | Answer-KL ratio vs hiding from 0: first t ≤ 0.10 → early (≤ 256) / gradual (≤ 1,024) / late. Repair of FastV: timing, budget, early/late, schedule (margin 0.05). Pass: ≥ 60 answered, floor ≤ 0.02, A1 early or gradual, schedule within 0.05 of DSTP | Free-generation schedule vs DSTP vs FastV (main tier, human) |
| **G17** (added 2026-12-17; plan G0) | Does each task need the image, and how long are the traces? | [E016](../experiments/E016-where-what-floor/): RefCOCO, TextVQA, CountBenchQA, ChartQA × 100; Thinking and Instruct; Full, No image | Keep a dataset if Thinking's Full − No image ≥ 20 points. Pass: W1 and R1 kept | G18 |
| **G18** (plan G1, H1) | Does FastV 25 % keep what but lose where in the thinking model? | [E017](../experiments/E017-where-what-h1-split/): W1, R1; Random, FastV (Full from E016) | Holds if FastV − Full ≤ −15 on W1 and ≥ −3 on R1; W1 loss < 10: negative, stop (human); else borderline | G19 |
| **G19** (plan G2, H2) | Does the split survive reasoning; does thinking rescue it? | [E018](../experiments/E018-where-what-h2-reasoning/): Thinking W2, R2 × Random, FastV; Instruct all 4 × Random, FastV | Survives if (ΔW2 − ΔR2) ≤ −10 (Thinking); rescue if Thinking's W2 loss ≥ 10 smaller than Instruct's | G20, G21 |
| **G20** (plan G3, H3) | Selection or budget? | [E019](../experiments/E019-where-what-h3-selection/): Thinking, all 4 × DivPrune, Downsample (25 %) | Selection if one method recovers ≥ ½ of FastV's loss on both W cells and stays ≥ FastV − 3 on both R cells | method direction (human) |
| **G21** (plan G4, H4) | Does DSTP restoration fix where? | [E020](../experiments/E020-where-what-h4-restoration/): Thinking, W2, R2 × DSTP, FastV at DSTP's measured budget | Fixes if DSTP's gain on W2 ≥ 3 points | when restoration fires (if it fixes) |

## Order and stop points

```
G11 (MathVerse arms)        G12 (chart pairs) ──► gap? ──► G13 (mask timing)
   │                           │                      └─ no gap: revisit the framing (human)
   └─ priors: no further MathVerse experiments
G12: no gap (2026-12-08) ──► G14 (MathVerse image cutoff; replaces G13 for the timing question)
G14 (step logs) ──► G15 (DSTP's score under image removal; no generation)
G14 (E013's traces) ──► G16 (teacher-forced map and DSTP decomposition; GPU)
where vs what (2026-12-17): G17 (floor) ──► G18 (H1) ──► G19 (H2) ──► G20 (H3)
                                                          └──► G21 (H4)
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
| G14 (6 conditions × 83 + 1 × 85, about 3k tokens each) | ≈ 7–9 h |
